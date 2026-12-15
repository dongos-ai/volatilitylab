"""Tests for src/models/ml.py.

Fixtures are built here from simulated returns (GARCH-style volatility clustering) with
causal pandas rolling windows; src/features/engineering.py is deliberately not imported.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from src.features.volatility import ewma_volatility
from src.models.ml import (
    HAR_FEATURES,
    MODEL_DESCRIPTIONS,
    MODEL_LABELS,
    PARAM_GRIDS,
    VOL_FLOOR,
    VolatilityModel,
    feature_columns_for,
    make_model,
)

MODELS = ["gbm_qlike", "gbm_logvol", "har_ridge", "har_qlike"]
H = 5


def _simulate(n: int, seed: int) -> pd.Series:
    """GARCH(1,1) returns; the second half has a higher unconditional variance (regime shift)."""
    rng = np.random.default_rng(seed)
    r = np.empty(n)
    s2 = 1e-4
    for t in range(n):
        omega = 2e-6 if t < n // 2 else 8e-6
        r[t] = np.sqrt(s2) * rng.standard_normal()
        s2 = omega + 0.08 * r[t] ** 2 + 0.9 * s2
    r[0] = np.nan
    return pd.Series(r, index=pd.bdate_range("2012-01-02", periods=n, name="date"))


def _frame(n: int = 700, seed: int = 0) -> tuple[pd.DataFrame, pd.Series]:
    ret = _simulate(n, seed)
    sq = ret**2
    X = pd.DataFrame({f"rv_{w}": np.sqrt(252 / w * sq.rolling(w, min_periods=w).sum()) for w in (5, 10, 20, 60)})
    X["ewma_vol"] = ewma_volatility(ret)
    X["mom_20"] = ret.rolling(20, min_periods=20).sum()
    X["downside_vol_20"] = np.sqrt(252 / 20 * ret.clip(upper=0).pow(2).rolling(20).sum())
    X["ret_1d"] = ret
    y = np.sqrt(252 / H * sq.rolling(H, min_periods=H).sum().shift(-H))   # forward target (test-side)
    keep = slice(60, n - H)
    return X.iloc[keep], y.iloc[keep].rename("y")


@pytest.fixture(scope="module")
def frame() -> tuple[pd.DataFrame, pd.Series]:
    return _frame()


# ---------------------------------------------------------------------------------------
# registry / metadata
# ---------------------------------------------------------------------------------------
def test_registry_and_metadata() -> None:
    assert set(MODEL_LABELS) == set(MODEL_DESCRIPTIONS) == set(PARAM_GRIDS) == set(MODELS)
    assert MODEL_LABELS["gbm_qlike"] == "Gradient boosting (QLIKE / gamma loss)"
    for name in MODELS:
        grid = PARAM_GRIDS[name]
        assert 1 <= len(grid) <= 3
        for params in grid:
            make_model(name, params)            # every candidate is valid
        assert make_model(name).get_params()["model"] == name
        assert {k: make_model(name).get_params()[k] for k in grid[0]} == grid[0]   # default = first
    d = {k: v.lower() for k, v in MODEL_DESCRIPTIONS.items()}
    assert "variance" in d["gbm_qlike"] and "square root" in d["gbm_qlike"] and "qlike" in d["gbm_qlike"]
    assert "median" in d["gbm_logvol"] and "biased low" in d["gbm_logvol"] and "exp" in d["gbm_logvol"]
    assert "log" in d["har_ridge"] and "exp" in d["har_ridge"]
    for text in d.values():
        assert "early stopping" in text or "training rows only" in text


def test_make_model_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        make_model("random_forest")
    with pytest.raises(ValueError):
        make_model("gbm_qlike", {"n_estimators": 10})
    with pytest.raises(ValueError):
        make_model("har_ridge", {"max_iter": 10})


def test_feature_columns_for() -> None:
    avail = ["mom_20", "rv_60", "rv_5", "ewma_vol", "rv_20", "ret_1d"]
    assert feature_columns_for("gbm_qlike", avail) == avail
    assert feature_columns_for("gbm_logvol", avail) == avail
    assert feature_columns_for("har_ridge", avail) == HAR_FEATURES == ["rv_5", "rv_20", "rv_60", "ewma_vol"]
    with pytest.raises(ValueError):
        feature_columns_for("har_ridge", ["rv_5", "rv_20"])


# ---------------------------------------------------------------------------------------
# fitting / prediction
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", MODELS)
def test_predictions_positive_finite_and_deterministic(name: str, frame) -> None:
    X, y = frame
    cols = feature_columns_for(name, list(X.columns))
    tr, te = X.iloc[:400][cols], X.iloc[400:][cols]
    m1 = make_model(name, random_seed=7).fit(tr, y.iloc[:400])
    m2 = make_model(name, random_seed=7).fit(tr, y.iloc[:400])
    p1, p2 = m1.predict(te), m2.predict(te)
    assert isinstance(m1, VolatilityModel)
    assert p1.shape == (len(te),)
    assert np.all(np.isfinite(p1)) and np.all(p1 > 0)
    np.testing.assert_array_equal(p1, p2)
    # predictions select features by name: reordered / extra columns give identical output
    shuffled = te[cols[::-1]].assign(extra=1.0)
    np.testing.assert_array_equal(m1.predict(shuffled), p1)


@pytest.mark.parametrize("name", ["gbm_qlike", "gbm_logvol"])
def test_gbm_early_stopping_disabled(name: str, frame) -> None:
    X, y = frame
    m = make_model(name).fit(X.iloc[:400], y.iloc[:400])
    est = m.estimator_
    assert est.early_stopping is False
    assert est.n_iter_ == PARAM_GRIDS[name][0]["max_iter"]    # all iterations used
    assert est.loss == ("gamma" if name == "gbm_qlike" else "squared_error")


def test_gbm_qlike_fits_variance_and_returns_sqrt(frame) -> None:
    X, y = frame
    params = PARAM_GRIDS["gbm_qlike"][0]
    m = make_model("gbm_qlike", params, random_seed=3).fit(X.iloc[:400], y.iloc[:400])
    ref = HistGradientBoostingRegressor(loss="gamma", early_stopping=False, random_state=3, **params)
    ref.fit(X.iloc[:400].to_numpy(), y.iloc[:400].to_numpy() ** 2)       # target = variance
    np.testing.assert_array_equal(m.predict(X.iloc[400:]), np.sqrt(ref.predict(X.iloc[400:].to_numpy())))


def test_gbm_logvol_fits_log_and_returns_exp(frame) -> None:
    X, y = frame
    params = PARAM_GRIDS["gbm_logvol"][0]
    m = make_model("gbm_logvol", params, random_seed=3).fit(X.iloc[:400], y.iloc[:400])
    ref = HistGradientBoostingRegressor(loss="squared_error", early_stopping=False, random_state=3, **params)
    ref.fit(X.iloc[:400].to_numpy(), np.log(y.iloc[:400].to_numpy()))
    np.testing.assert_array_equal(m.predict(X.iloc[400:]), np.exp(ref.predict(X.iloc[400:].to_numpy())))


def test_har_ridge_is_log_linear_in_har_features(frame) -> None:
    X, y = frame
    Xh = X[HAR_FEATURES]
    m = make_model("har_ridge", {"alpha": 3.0}).fit(Xh.iloc[:400], y.iloc[:400])
    Z = np.log(np.clip(Xh.to_numpy(), 1e-6, None))
    imp = SimpleImputer(strategy="median").fit(Z[:400])
    sc = StandardScaler().fit(imp.transform(Z[:400]))
    ridge = Ridge(alpha=3.0).fit(sc.transform(imp.transform(Z[:400])), np.log(y.iloc[:400].to_numpy()))
    expected = np.exp(ridge.predict(sc.transform(imp.transform(Z[400:]))))
    np.testing.assert_allclose(m.predict(Xh.iloc[400:]), expected, rtol=1e-12)


def test_har_ridge_preprocessing_fitted_on_training_rows_only(frame) -> None:
    X, y = frame
    Xh = X[HAR_FEATURES].copy()
    Xh.iloc[10:20, Xh.columns.get_loc("rv_60")] = np.nan       # exercise the imputer
    n_tr = 300                                                   # low-vol half only
    m = make_model("har_ridge").fit(Xh.iloc[:n_tr], y.iloc[:n_tr])
    imputer = m.pipeline_.named_steps["imputer"]
    scaler = m.pipeline_.named_steps["scaler"]
    Z_tr = np.log(np.clip(Xh.iloc[:n_tr].to_numpy(), 1e-6, None))
    med_tr = np.nanmedian(Z_tr, axis=0)
    Z_imp = np.where(np.isnan(Z_tr), med_tr, Z_tr)
    np.testing.assert_allclose(imputer.statistics_, med_tr, rtol=1e-12)
    np.testing.assert_allclose(scaler.mean_, Z_imp.mean(axis=0), rtol=1e-12)
    np.testing.assert_allclose(scaler.scale_, Z_imp.std(axis=0), rtol=1e-12)
    # the full frame (with the high-vol second half) has clearly different statistics
    Z_all = np.log(np.clip(Xh.to_numpy(), 1e-6, None))
    assert np.all(np.abs(np.nanmedian(Z_all, axis=0) - imputer.statistics_) > 0.05)
    assert np.all(np.abs(np.nanmean(Z_all, axis=0) - scaler.mean_) > 0.05)


# ---------------------------------------------------------------------------------------
# guards
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", MODELS)
def test_target_validation_and_numerical_floor(name: str, frame) -> None:
    X, y = frame
    cols = feature_columns_for(name, list(X.columns))
    bad = y.iloc[:300].copy()
    bad.iloc[5] = np.nan
    with pytest.raises(ValueError):
        make_model(name).fit(X.iloc[:300][cols], bad)
    with pytest.raises(ValueError):
        make_model(name).fit(X.iloc[:300][cols], -y.iloc[:300])
    zeros = y.iloc[:300].copy()
    zeros.iloc[:50] = 0.0                                       # zero realised vol (stale prices)
    m = make_model(name).fit(X.iloc[:300][cols], zeros)
    p = m.predict(X.iloc[300:][cols])
    assert np.all(np.isfinite(p)) and np.all(p >= VOL_FLOOR)


@pytest.mark.parametrize("name", MODELS)
def test_infinite_features_treated_as_missing(name: str, frame) -> None:
    X, y = frame
    cols = feature_columns_for(name, list(X.columns))
    Xi = X[cols].copy()
    Xi.iloc[3, 0] = np.inf
    Xi.iloc[7, 1] = -np.inf
    m = make_model(name).fit(Xi.iloc[:300], y.iloc[:300])
    Xn = Xi.iloc[:300].replace([np.inf, -np.inf], np.nan)
    m2 = make_model(name).fit(Xn, y.iloc[:300])
    np.testing.assert_array_equal(m.predict(Xi.iloc[300:]), m2.predict(Xi.iloc[300:]))


def test_predict_before_fit_raises(frame) -> None:
    X, _ = frame
    with pytest.raises(RuntimeError):
        make_model("gbm_qlike").predict(X)
