"""Tests for the purged walk-forward (src/models/walkforward.py, contract §0 and §4).

All inputs are built here: GARCH-style simulated returns, causal features from pandas
trailing rolling windows, the forward target ``sqrt(252/h * sum_{i=1..h} r_{t+i}^2)`` and the
baselines. ``src/features/engineering.py`` / ``targets.py`` are deliberately not imported.
"""

from __future__ import annotations

import json
import math
import time
from contextlib import contextmanager

import numpy as np
import pandas as pd
import pytest

import src.models.ml as ml
import src.models.walkforward as wf
from src.config import ModelConfig
from src.data.errors import InsufficientHistoryError
from src.evaluation.losses import qlike
from src.features.volatility import ewma_volatility
from src.models.baselines import baseline_forecasts
from src.models.intervals import apply_interval, calibrate_log_residual_interval
from src.models.walkforward import (
    PREDICTION_COLUMNS,
    REFIT_COLUMNS,
    WalkForwardResult,
    required_evaluation_rows,
    resolve_execution,
    run_walkforward,
)

WARMUP = 60
N_TOTAL = 900          # -> 840 modelling rows
H = 5
SMALL_GRID = [
    {"learning_rate": 0.1, "max_iter": 30, "max_leaf_nodes": 7, "min_samples_leaf": 20, "l2_regularization": 1.0},
    {"learning_rate": 0.1, "max_iter": 30, "max_leaf_nodes": 3, "min_samples_leaf": 40, "l2_regularization": 1.0},
    {"learning_rate": 0.2, "max_iter": 30, "max_leaf_nodes": 15, "min_samples_leaf": 10, "l2_regularization": 0.0},
]
COMPARE_COLS = ["y_true", "pred_ml", "pred_hist", "pred_ewma", "lower", "upper", "refit_date", "label_date",
                "segment", "fold", "in_interval"]


# ---------------------------------------------------------------------------------------
# Fixture builders
# ---------------------------------------------------------------------------------------
def simulate_returns(n: int = N_TOTAL, seed: int = 0) -> np.ndarray:
    """GARCH(1,1) log returns with Student-t shocks and a slow 2-state variance regime."""
    rng = np.random.default_rng(seed)
    z = rng.standard_t(5, size=n) / math.sqrt(5 / 3)
    r = np.empty(n)
    s2 = 1e-4
    for t in range(n):
        omega = 3e-6 if (t // 300) % 2 == 0 else 1e-5
        r[t] = math.sqrt(s2) * z[t]
        s2 = omega + 0.08 * r[t] ** 2 + 0.88 * s2
    r[0] = np.nan
    return r


def build_inputs(r: np.ndarray, h: int, cfg: ModelConfig, n_noise: int = 0
                 ) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Causal features, forward target and baselines; the first WARMUP rows are dropped."""
    idx = pd.bdate_range("2010-01-04", periods=len(r), name="date")
    ret = pd.Series(r, index=idx)
    sq = ret**2
    f = {f"rv_{w}": np.sqrt(252 / w * sq.rolling(w, min_periods=w).sum()) for w in (5, 10, 20, 60)}
    f["ewma_vol"] = ewma_volatility(ret, 0.94, 20)
    f["mom_5"] = ret.rolling(5, min_periods=5).sum()
    f["mom_20"] = ret.rolling(20, min_periods=20).sum()
    f["ret_1d"] = ret
    f["abs_ret_lag1"] = ret.abs().shift(1)            # backward-looking lag
    f["downside_vol_20"] = np.sqrt(252 / 20 * (np.minimum(ret, 0.0) ** 2).rolling(20, min_periods=20).sum())
    X = pd.DataFrame(f)
    gaps = np.random.default_rng(99).random(len(r)) < 0.05       # fixed NaN pattern (independent of r)
    X["rv_10_gappy"] = X["rv_10"].mask(gaps)
    noise_rng = np.random.default_rng(123)
    for k in range(n_noise):
        X[f"noise_{k}"] = noise_rng.normal(size=len(r))
    target = np.sqrt(252 / h * sq.rolling(h, min_periods=h).sum().shift(-h))   # forward target
    base = baseline_forecasts(ret, cfg)
    return X.iloc[WARMUP:], target.iloc[WARMUP:].rename("target"), base.iloc[WARMUP:]


def small_cfg(**kw) -> ModelConfig:
    """Small config in the STRICT split layout (point model == calibration model).

    The hand-derived layout checks in this file pin that layout exactly. The default
    ``all_observable`` layout (separate point model) is tested in
    tests/test_walkforward_point_model.py with the same fixtures.
    """
    params = dict(model="gbm_qlike", min_train_size=200, calibration_size=100, min_calibration_size=50,
                  refit_every=20, tuning_refit_every=60, holdout_fraction=0.3, min_holdout_size=60,
                  n_dev_folds=3, recent_error_window=40, tune=False, random_seed=11,
                  point_model_training="before_calibration")
    params.update(kw)
    return ModelConfig(**params)


@contextmanager
def small_grids():
    with pytest.MonkeyPatch.context() as mp:
        for name in ("gbm_qlike", "gbm_logvol"):
            mp.setitem(ml.PARAM_GRIDS, name, [dict(p) for p in SMALL_GRID])
        yield mp


def run(r: np.ndarray, cfg: ModelConfig, h: int = H, **kw) -> WalkForwardResult:
    X, y, base = build_inputs(r, h, cfg)
    return run_walkforward(X, y, base, h, cfg, **kw)


# Hand-derived layout for N = 840 modelling rows, h = 5, min_train 200, cal 100, every 20:
#   T0 = 200 + 100 + 2*5 - 2 = 308; last labelled row = 840 - 1 - 5 = 834 -> 527 labelled OOS rows
#   holdout = max(ceil(0.3 * 527) = 159, 60) = 159 -> rows 676..834; gap 671..675; dev 308..670 (363)
#   refits at 308, 328, ..., 828 (27 refits); latest at T = 839 (839 - 308 = 531 is not a multiple of 20)
N_ROWS, T0, HOLD0, DEV_END, N_REFITS = 840, 308, 676, 670, 27


@pytest.fixture(scope="module")
def returns() -> np.ndarray:
    return simulate_returns()


@pytest.fixture(scope="module")
def inputs(returns):
    return build_inputs(returns, H, small_cfg())


@pytest.fixture(scope="module")
def base_run(returns) -> WalkForwardResult:
    with small_grids():
        return run(returns, small_cfg())


@pytest.fixture(scope="module")
def tuned_run(returns) -> WalkForwardResult:
    with small_grids():
        return run(returns, small_cfg(tune=True))


def positions(dates: pd.DatetimeIndex, values) -> np.ndarray:
    out = dates.get_indexer(pd.DatetimeIndex(values))
    assert np.all(out >= 0)
    return out


# ---------------------------------------------------------------------------------------
# (1)/(2) Layout and timing conventions of the full walk-forward
# ---------------------------------------------------------------------------------------
def test_layout_matches_contract(base_run, inputs) -> None:
    X, y, base = inputs
    dates = X.index
    res = base_run
    p, rf = res.predictions, res.refits
    assert list(p.columns) == PREDICTION_COLUMNS and list(rf.columns) == REFIT_COLUMNS
    assert p.index.equals(dates[T0:])
    assert res.oos_start == dates[T0] and res.holdout_start == dates[HOLD0] and res.dev_end == dates[DEV_END]
    assert p["segment"].value_counts().to_dict() == {"dev": 363, "holdout": 159, "gap": 5, "unlabeled": 5}
    assert set(p.loc[p.segment == "dev", "fold"]) == {"D1", "D2", "D3"}
    assert len(rf) == N_REFITS and res.calibration_size == 100

    T = positions(dates, rf["refit_date"])
    np.testing.assert_array_equal(T, np.arange(T0, N_ROWS, 20))
    np.testing.assert_array_equal(positions(dates, rf["cal_end"]), T - H)
    np.testing.assert_array_equal(positions(dates, rf["cal_start"]), T - H - 100 + 1)
    np.testing.assert_array_equal(positions(dates, rf["train_end"]), T - H - 100 + 1 - H)   # c0 - h
    assert (rf["train_start"] == dates[0]).all()                                               # expanding
    np.testing.assert_array_equal(rf["n_train"], T - 2 * H - 100 + 2)
    assert (rf["n_cal"] == 100).all()
    # prediction blocks tile [T0, N) without gaps or overlaps
    ps, pe = positions(dates, rf["predict_start"]), positions(dates, rf["predict_end"])
    np.testing.assert_array_equal(ps, T)
    np.testing.assert_array_equal(ps[1:], pe[:-1] + 1)
    assert pe[-1] == N_ROWS - 1
    # every prediction row belongs to the latest refit at or before it
    row_pos = np.arange(T0, N_ROWS)
    np.testing.assert_array_equal(positions(dates, p["refit_date"]), T0 + ((row_pos - T0) // 20) * 20)


def test_targets_labels_and_baselines_columns(base_run, inputs) -> None:
    X, y, base = inputs
    dates = X.index
    p = base_run.predictions
    last_lab = N_ROWS - 1 - H
    lab = np.arange(T0, N_ROWS) <= last_lab
    np.testing.assert_array_equal(p["y_true"].to_numpy()[lab], y.to_numpy()[T0:last_lab + 1])
    assert p["y_true"].iloc[-H:].isna().all() and (p["segment"].iloc[-H:] == "unlabeled").all()
    # label of row p becomes observable at the close of p + h
    np.testing.assert_array_equal(p["label_date"].to_numpy()[lab], dates.values[T0 + H:])
    assert p["label_date"].iloc[-H:].isna().all()
    np.testing.assert_array_equal(p["pred_hist"].to_numpy(), base["hist"].to_numpy()[T0:])
    np.testing.assert_array_equal(p["pred_ewma"].to_numpy(), base["ewma"].to_numpy()[T0:])
    hit = (p["lower"] <= p["y_true"]) & (p["y_true"] <= p["upper"])
    np.testing.assert_array_equal(p["in_interval"].to_numpy()[lab], hit.to_numpy()[lab].astype(float))
    assert p["in_interval"].iloc[-H:].isna().all()
    assert (p["lower"] >= 0).all() and (p["lower"] <= p["upper"]).all()


def test_intervals_come_from_each_windows_calibration_rows(base_run, inputs) -> None:
    X, y, _ = inputs
    dates = X.index
    res = base_run
    cfg = small_cfg()
    for k in (0, 7, N_REFITS - 1):
        row = res.refits.iloc[k]
        model = res.models[row["refit_date"]]
        cal = X.loc[row["cal_start"]:row["cal_end"]]
        assert len(cal) == 100
        q_lo, q_hi = calibrate_log_residual_interval(y.loc[cal.index].to_numpy(), model.predict(cal),
                                                     cfg.interval_coverage)
        assert (q_lo, q_hi) == (row["q_lo"], row["q_hi"])
        block = res.predictions.loc[row["predict_start"]:row["predict_end"]]
        pred = model.predict(X.loc[block.index])
        np.testing.assert_array_equal(block["pred_ml"].to_numpy(), pred)
        lo, hi = apply_interval(pred, q_lo, q_hi)
        np.testing.assert_array_equal(block["lower"].to_numpy(), lo)
        np.testing.assert_array_equal(block["upper"].to_numpy(), hi)
    assert set(res.models) == set(res.refits["refit_date"])


# ---------------------------------------------------------------------------------------
# (2) labels unavailable before the horizon: record every fit the walk-forward makes
# ---------------------------------------------------------------------------------------
class _Recorder:
    """Wraps a real model and records the rows it is fitted on and asked to predict."""

    registry: list["_Recorder"] = []

    def __init__(self, inner) -> None:
        self.inner, self.name = inner, inner.name
        self.fit_index: pd.DatetimeIndex | None = None
        self.fit_y: np.ndarray | None = None
        self.predict_indexes: list[pd.DatetimeIndex] = []

    def fit(self, X, y_vol):
        self.fit_index, self.fit_y = X.index, np.asarray(y_vol, dtype=float)
        self.inner.fit(X, y_vol)
        _Recorder.registry.append(self)
        return self

    def predict(self, X):
        self.predict_indexes.append(X.index)
        return self.inner.predict(X)

    def get_params(self) -> dict:
        return self.inner.get_params()


def test_rows_after_T_minus_h_never_used(returns, inputs, monkeypatch) -> None:
    X, y, _ = inputs
    dates = X.index
    real = wf.make_model
    _Recorder.registry = []
    monkeypatch.setattr(wf, "make_model", lambda name, params=None, random_seed=42: _Recorder(
        real(name, params, random_seed)))
    monkeypatch.setenv("AQRT_N_JOBS", "1")          # in-process so the patched factory is used
    with small_grids():
        res = run(returns, small_cfg(tune=True))
    tuning_fits = [m for m in _Recorder.registry if len(m.predict_indexes) == 1]
    wf_fits = [m for m in _Recorder.registry if len(m.predict_indexes) == 2]
    # tuning: dev rows 308..670 with refits every 60 -> 7 windows x 3 candidates
    assert len(tuning_fits) == 21 and len(wf_fits) == N_REFITS + 1
    hold0 = dates.get_loc(res.holdout_start)
    for m in _Recorder.registry:
        train = positions(dates, m.fit_index)
        pred = positions(dates, m.predict_indexes[-1])
        T = int(pred.min())
        # the model saw the true labels of exactly those rows (no shifted targets)
        np.testing.assert_array_equal(m.fit_y, y.to_numpy()[train])
        assert train.max() <= T - H                              # labels observable at the refit
        if len(m.predict_indexes) == 2:
            cal = positions(dates, m.predict_indexes[0])
            assert train.max() + H <= cal.min()                  # purge between train and cal
            assert cal.max() + H <= T                            # cal labels observable at T
            assert cal.max() == T - H and cal.size == 100        # the LAST observable rows
        else:
            assert pred.max() <= DEV_END                         # tuning scores dev rows only
            assert train.max() + H <= T <= DEV_END < hold0       # every label seen precedes the holdout
            assert DEV_END + H < hold0


# ---------------------------------------------------------------------------------------
# (3) training-only preprocessing
# ---------------------------------------------------------------------------------------
def test_har_ridge_preprocessing_statistics_from_training_rows_only(returns) -> None:
    cfg = small_cfg(model="har_ridge")
    X, y, base = build_inputs(returns, H, cfg)
    X = X.copy()
    gaps = np.random.default_rng(7).random(len(X)) < 0.08
    X.loc[gaps, "rv_60"] = np.nan
    res = run_walkforward(X, y, base, H, cfg)
    assert res.feature_names == ml.HAR_FEATURES
    Z_all = np.log(np.clip(X[ml.HAR_FEATURES].to_numpy(), 1e-6, None))
    for k in (0, 10, N_REFITS - 1):
        row = res.refits.iloc[k]
        pipe = res.models[row["refit_date"]].pipeline_
        Z = np.log(np.clip(X.loc[row["train_start"]:row["train_end"], ml.HAR_FEATURES].to_numpy(), 1e-6, None))
        assert len(Z) == row["n_train"]
        med = np.nanmedian(Z, axis=0)
        Z_imp = np.where(np.isnan(Z), med, Z)
        np.testing.assert_allclose(pipe.named_steps["imputer"].statistics_, med, rtol=1e-12)
        np.testing.assert_allclose(pipe.named_steps["scaler"].mean_, Z_imp.mean(axis=0), rtol=1e-12)
        np.testing.assert_allclose(pipe.named_steps["scaler"].scale_, Z_imp.std(axis=0), rtol=1e-12)
    # the full frame's statistics differ (the preprocessing did not see later rows)
    first = res.models[res.refits["refit_date"].iloc[0]].pipeline_.named_steps["scaler"].mean_
    assert np.max(np.abs(np.nanmean(Z_all, axis=0) - first)) > 0.05


def test_later_feature_changes_do_not_change_earlier_refit_models(returns, base_run) -> None:
    cfg = small_cfg()
    X, y, base = build_inputs(returns, H, cfg)
    k = 5
    row = base_run.refits.iloc[k]
    train_end_pos = X.index.get_loc(row["train_end"])
    X_alt = X.copy()
    X_alt.iloc[train_end_pos + 1:] = X_alt.iloc[train_end_pos + 1:] * 1.7 + 0.01
    with small_grids():
        alt = run_walkforward(X_alt, y, base, H, cfg)
    probe = X.iloc[::7]
    for j in range(k + 1):
        d = base_run.refits["refit_date"].iloc[j]
        np.testing.assert_array_equal(alt.models[d].predict(probe), base_run.models[d].predict(probe))
    # refit k+6 trains on altered rows -> its model must differ (sanity check that the test bites)
    d_late = base_run.refits["refit_date"].iloc[k + 6]
    assert not np.array_equal(alt.models[d_late].predict(probe), base_run.models[d_late].predict(probe))


# ---------------------------------------------------------------------------------------
# (4) NO FUTURE INFORMATION: perturb returns after a cut and recompute everything
# ---------------------------------------------------------------------------------------
def _perturbed(returns: np.ndarray, cut_abs: int) -> np.ndarray:
    # A large perturbation: an outcome that leaked into a calibration block becomes extreme and
    # moves the conformal order statistics (a mild change to one residual is often absorbed).
    r2 = returns.copy()
    r2[cut_abs:] = r2[cut_abs:] * 10.0 + 0.02
    return r2


@pytest.mark.parametrize("cut", [449, 589, 829])   # each = refit T + 1 (T = 448, 588, 828)
def test_forecasts_identical_when_later_data_does_not_exist(returns, base_run, cut: int) -> None:
    # Deterministic complement to the perturbation test: a forecast made at the close of session
    # t must not depend on whether sessions after t exist at all. With the data truncated at the
    # cut, any label that would cover a return >= cut is NaN, so a fit that (wrongly) used one
    # would have a different n_train / n_cal, model or interval. cut >= 441 keeps the full
    # 100-row calibration (see test_short_calibration_warning_and_insufficient_history), so the
    # refit schedule 308, 328, ... is identical.
    cfg = small_cfg()
    with small_grids():
        short = run(returns[:WARMUP + cut], cfg)
    ref_p = base_run.predictions.iloc[:cut - T0]
    assert short.predictions.index.equals(ref_p.index)
    cols = ["pred_ml", "lower", "upper", "pred_hist", "pred_ewma", "refit_date"]
    pd.testing.assert_frame_equal(short.predictions[cols], ref_p[cols], check_exact=True)
    n_ref = len(short.refits)
    assert n_ref == (cut - 1 - T0) // 20 + 1
    same_cols = [c for c in REFIT_COLUMNS if c != "predict_end"]   # the last block is cut short
    pd.testing.assert_frame_equal(short.refits[same_cols], base_run.refits[same_cols].iloc[:n_ref],
                                  check_exact=True)
    # the truncated run's latest forecast (T = cut - 1) IS the full run's refit at that session
    last = base_run.refits.iloc[n_ref - 1]
    assert short.latest.date == last["refit_date"] == ref_p.index[-1]
    assert (short.latest.q_lo, short.latest.q_hi, short.latest.n_train, short.latest.n_cal) == (
        last["q_lo"], last["q_hi"], last["n_train"], last["n_cal"])
    assert (short.latest.point, short.latest.lower, short.latest.upper) == tuple(
        ref_p[["pred_ml", "lower", "upper"]].iloc[-1])


@pytest.mark.parametrize("tune,cut", [
    # cut = T + 1 for a refit T is the tightest possible cut: the fit at T (and its forecast for
    # row T) may use returns through session T only, so perturbing r_{T+1}, r_{T+2}, ... must not
    # change it. A fit that used even one label observable only at T + 1 would fail here.
    (False, T0 + 1),         # the first refit, T = 308
    (False, 589),            # the refit at T = 588 = 308 + 14 * 20
    # tuning may use only labels observable before the holdout begins, i.e. returns up to
    # session HOLD0 - 1: perturbing every return from the first holdout session on must leave
    # the tuning table, the selected parameters and every pre-holdout forecast unchanged.
    (True, HOLD0),
])
def test_no_future_information(returns, base_run, tuned_run, tune: bool, cut: int) -> None:
    ref = tuned_run if tune else base_run
    cfg = small_cfg(tune=tune)
    # recompute EVERYTHING (features, forward target, baselines) from the perturbed returns
    X_ref, y_ref, _ = build_inputs(returns, H, cfg)
    X_alt, y_alt, base_alt = build_inputs(_perturbed(returns, WARMUP + cut), H, cfg)
    with small_grids():
        alt = run_walkforward(X_alt, y_alt, base_alt, H, cfg)
    dates = ref.predictions.index
    cut_date = X_ref.index[cut]
    before, after = dates < cut_date, dates >= cut_date
    assert before.sum() == cut - T0
    cols = ["pred_ml", "lower", "upper", "pred_hist", "pred_ewma", "refit_date", "segment", "fold"]
    pd.testing.assert_frame_equal(ref.predictions.loc[before, cols], alt.predictions.loc[before, cols],
                                  check_exact=True)
    # outcomes of rows p < cut - h do not involve perturbed returns either
    settled = dates < X_ref.index[cut - H]
    pd.testing.assert_frame_equal(ref.predictions.loc[settled, ["y_true", "in_interval", "label_date"]],
                                  alt.predictions.loc[settled, ["y_true", "in_interval", "label_date"]],
                                  check_exact=True)
    rf_before = ref.refits["refit_date"] < cut_date
    assert rf_before.sum() >= 1
    pd.testing.assert_frame_equal(ref.refits[rf_before], alt.refits[alt.refits["refit_date"] < cut_date],
                                  check_exact=True)
    # the perturbation is real: every feature row from the cut on and exactly the h targets whose
    # windows reach past the cut change; forecasts after the cut change
    pd.testing.assert_frame_equal(X_ref.iloc[:cut], X_alt.iloc[:cut], check_exact=True)
    assert (X_ref["ret_1d"].to_numpy()[cut:] != X_alt["ret_1d"].to_numpy()[cut:]).all()
    np.testing.assert_array_equal(y_ref.to_numpy()[:cut - H], y_alt.to_numpy()[:cut - H])
    assert (y_ref.to_numpy()[cut - H:cut] != y_alt.to_numpy()[cut - H:cut]).all()
    assert (ref.predictions.loc[after, "pred_ml"] != alt.predictions.loc[after, "pred_ml"]).mean() > 0.9
    if tune:
        pd.testing.assert_frame_equal(ref.tuning, alt.tuning, check_exact=True)
        assert ref.params == alt.params


# ---------------------------------------------------------------------------------------
# (5) all three models on identical labelled OOS rows
# ---------------------------------------------------------------------------------------
def test_all_models_finite_on_identical_rows(returns) -> None:
    labelled = {}
    with small_grids():
        for name in ("gbm_qlike", "gbm_logvol", "har_ridge"):
            res = run(returns, small_cfg(model=name))
            p = res.predictions
            lab = p[p["y_true"].notna()]
            assert len(lab) == N_ROWS - H - T0
            assert np.isfinite(lab[["pred_ml", "pred_hist", "pred_ewma", "lower", "upper"]].to_numpy()).all()
            assert (lab["pred_ml"] > 0).all()
            labelled[name] = lab.index
            assert res.model_name == name and math.isfinite(res.latest.point)
    assert labelled["gbm_qlike"].equals(labelled["gbm_logvol"]) and labelled["gbm_qlike"].equals(labelled["har_ridge"])


# ---------------------------------------------------------------------------------------
# (6) latest forecast
# ---------------------------------------------------------------------------------------
def test_latest_forecast(base_run, inputs) -> None:
    X, y, base = inputs
    dates = X.index
    lt = base_run.latest
    cal = 100
    # T = N-1 = 839: cal rows c0 = 839 - 5 - 100 + 1 = 735 .. 834; train rows 0 .. c0 - h = 730
    assert lt.date == dates[-1] and lt.horizon == H and lt.model_name == "gbm_qlike"
    assert lt.cal_end == dates[N_ROWS - 1 - H] and lt.cal_start == dates[735]
    assert lt.train_end == dates[730] and lt.train_start == dates[0]
    assert lt.train_end_label_date == dates[735] == lt.cal_start      # label of 730 observable at 735
    assert lt.n_train == 731 and lt.n_cal == cal
    assert 0 <= lt.lower <= lt.point <= lt.upper
    assert lt.coverage == 0.8
    model = base_run.latest_model
    assert lt.point == model.predict(X.iloc[[-1]])[0]
    q = calibrate_log_residual_interval(y.iloc[735:835].to_numpy(), model.predict(X.iloc[735:835]), 0.8)
    assert (lt.q_lo, lt.q_hi) == q
    assert lt.lower == lt.point * math.exp(lt.q_lo) and lt.upper == lt.point * math.exp(lt.q_hi)
    assert lt.hist_vol == base["hist"].iloc[-1] and lt.ewma_vol == base["ewma"].iloc[-1]
    # stored separately: not appended to the historical predictions
    p = base_run.predictions
    assert len(p) == N_ROWS - T0 and p.index[-1] == dates[-1]
    assert p["refit_date"].iloc[-1] == dates[828] < lt.date
    assert lt.date not in base_run.models


def test_latest_interval_uses_every_calibration_row(inputs) -> None:
    X, y, base = inputs
    # Row 735 is the FIRST calibration row of the latest window (T = 839: c0 = 839 - 5 - 100 + 1).
    # Dividing its outcome by 1000 makes its log residual the smallest by ~6.9, so with n = 100
    # (k_lo = floor(101 * 0.1) = 10, k_hi = ceil(101 * 0.9) = 91) q_lo must be the 10th smallest
    # residual INCLUDING that row, i.e. the 9th smallest of the other 99 rows.
    y2 = y.copy()
    y2.iloc[735] /= 1000.0
    with small_grids():
        res = run_walkforward(X, y2, base, H, small_cfg())
    lt = res.latest
    assert lt.cal_start == X.index[735] and lt.n_cal == 100
    e = np.log(y2.iloc[735:835].to_numpy()) - np.log(res.latest_model.predict(X.iloc[735:835]))
    assert int(np.argmin(e)) == 0
    es = np.sort(e)
    assert lt.q_lo == es[9] and lt.q_hi == es[90]
    assert lt.q_lo == np.sort(e[1:])[8]


def test_rolling_training_window(returns) -> None:
    with small_grids():
        res = run(returns, small_cfg(max_train_size=250))
    dates = res.predictions.index.union(build_inputs(returns, H, small_cfg())[0].index)
    assert (res.refits["n_train"] <= 250).all() and res.refits["n_train"].iloc[-1] == 250
    assert res.latest.n_train == 250
    assert res.latest.train_start == dates[730 - 250 + 1]


# ---------------------------------------------------------------------------------------
# tuning
# ---------------------------------------------------------------------------------------
def test_tuning_selects_min_dev_qlike_and_matches_independent_runs(returns, tuned_run) -> None:
    res = tuned_run
    t = res.tuning
    assert list(t.columns) == ["candidate", "params", "dev_qlike", "dev_n", "selected"]
    assert list(t["candidate"]) == [0, 1, 2] and t["selected"].sum() == 1
    best = int(t.loc[t["selected"], "candidate"].iloc[0])
    assert best == int(np.argmin(t["dev_qlike"].to_numpy()))
    assert res.params == SMALL_GRID[best] == json.loads(t["params"].iloc[best])
    assert (t["dev_n"] == DEV_END - T0 + 1).all()
    # independent recomputation: a walk-forward with refit_every = tuning_refit_every and a single
    # candidate reproduces the tuning predictions on dev rows
    for ci, cand in enumerate(SMALL_GRID):
        with pytest.MonkeyPatch.context() as mp:
            mp.setitem(ml.PARAM_GRIDS, "gbm_qlike", [cand])
            alt = run(returns, small_cfg(refit_every=60))
        dev = alt.predictions[alt.predictions["segment"] == "dev"]
        assert qlike(dev["y_true"], dev["pred_ml"]) == pytest.approx(t["dev_qlike"].iloc[ci], rel=1e-12)
    # the final walk-forward uses the selected parameters with the regular refit schedule
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(ml.PARAM_GRIDS, "gbm_qlike", [SMALL_GRID[best]])
        fixed = run(returns, small_cfg())
    pd.testing.assert_frame_equal(fixed.predictions, res.predictions, check_exact=True)


def test_no_tuning_uses_first_grid_entry(base_run, returns) -> None:
    assert base_run.tuning is None and base_run.params == SMALL_GRID[0]
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(ml.PARAM_GRIDS, "gbm_qlike", [SMALL_GRID[2]])
        single = run(returns, small_cfg(tune=True))
    assert single.tuning is None and single.params == SMALL_GRID[2]


# ---------------------------------------------------------------------------------------
# (8) determinism and parallel == serial
# ---------------------------------------------------------------------------------------
def _assert_identical(a: WalkForwardResult, b: WalkForwardResult) -> None:
    pd.testing.assert_frame_equal(a.predictions, b.predictions, check_exact=True)
    pd.testing.assert_frame_equal(a.refits, b.refits, check_exact=True)
    if a.tuning is None:
        assert b.tuning is None
    else:
        pd.testing.assert_frame_equal(a.tuning, b.tuning, check_exact=True)
    assert a.latest == b.latest and a.params == b.params


def test_deterministic_and_parallel_equals_serial(returns, tuned_run, monkeypatch) -> None:
    for env in ({}, {"AQRT_N_JOBS": "1"}, {"AQRT_N_JOBS": "3"},
                {"AQRT_N_JOBS": "4", "AQRT_PARALLEL_BACKEND": "threading"}):
        with pytest.MonkeyPatch.context() as mp:
            for k, v in env.items():
                mp.setenv(k, v)
            with small_grids():
                again = run(returns, small_cfg(tune=True))
        _assert_identical(tuned_run, again)


@pytest.mark.parametrize("name", ["gbm_logvol", "har_ridge"])
def test_parallel_equals_serial_other_models(returns, name: str) -> None:
    # har_ridge goes through BLAS (Ridge / StandardScaler), gbm_logvol through a different loss
    results = []
    for env in ({"AQRT_N_JOBS": "1"}, {"AQRT_N_JOBS": "3"},
                {"AQRT_N_JOBS": "4", "AQRT_PARALLEL_BACKEND": "threading"}):
        with pytest.MonkeyPatch.context() as mp:
            for k, v in env.items():
                mp.setenv(k, v)
            with small_grids():
                results.append(run(returns, small_cfg(model=name, tune=True)))
    assert results[0].tuning is not None
    for other in results[1:]:
        _assert_identical(results[0], other)


def test_resolve_execution_env(monkeypatch) -> None:
    monkeypatch.delenv("AQRT_N_JOBS", raising=False)
    monkeypatch.delenv("AQRT_PARALLEL_BACKEND", raising=False)
    default = resolve_execution(10_000)
    monkeypatch.setenv("AQRT_N_JOBS", "0")          # invalid in joblib semantics -> ignored
    assert resolve_execution(10_000) == default
    monkeypatch.setenv("AQRT_N_JOBS", "1")
    assert resolve_execution(50).backend == "serial"
    monkeypatch.setenv("AQRT_N_JOBS", "3")
    assert resolve_execution(50) == wf._ExecPlan(3, "loky")
    assert resolve_execution(2).n_jobs == 2                       # never more jobs than tasks
    monkeypatch.setenv("AQRT_PARALLEL_BACKEND", "threading")
    assert resolve_execution(50).backend == "threading"
    monkeypatch.setenv("AQRT_N_JOBS", "-1")
    import os
    assert resolve_execution(10_000).n_jobs == (os.cpu_count() or 1)
    monkeypatch.setenv("AQRT_N_JOBS", "lots")
    assert resolve_execution(10_000).n_jobs >= 1


# ---------------------------------------------------------------------------------------
# warnings and history requirements
# ---------------------------------------------------------------------------------------
def test_required_evaluation_rows_hand_checked() -> None:
    # defaults, h=20: min_dev = 4*21 = 84; n = 126 + 20 + 84 = 230 -> holdout max(ceil(69), 126) = 126
    # -> 230 - 126 - 20 = 84 dev rows: OK
    assert required_evaluation_rows(20, ModelConfig()) == 230
    # frac 0.5, min_holdout 10, one fold (21 dev rows), h=5: need n - ceil(n/2) - 5 >= 21
    # n=51: 51 - 26 - 5 = 20 (no); n=52: 52 - 26 - 5 = 21 (yes)
    cfg = ModelConfig(holdout_fraction=0.5, min_holdout_size=10, n_dev_folds=1)
    assert required_evaluation_rows(5, cfg) == 52
    # minimum history with the minimum calibration size: 504 + 19 + 126 + 19 + 230 + 20 = 918
    assert wf.minimum_history_rows(20, ModelConfig()) == 918


def test_short_calibration_warning_and_insufficient_history() -> None:
    cfg = small_cfg()
    # full requirement: 200 + 4 + 100 + 4 + required_eval (60 + 5 + 63 = 128) + 5 = 441 rows
    assert required_evaluation_rows(H, cfg) == 128
    r = simulate_returns(WARMUP + 441 - 30, seed=4)          # 411 modelling rows -> cal = 70
    with small_grids():
        res = run(r, cfg)
    assert res.calibration_size == 70 and (res.refits["n_cal"] == 70).all() and res.latest.n_cal == 70
    assert any("calibrat" in w.lower() and "70" in w for w in res.warnings)
    assert any("70" in w for w in res.latest.warnings)
    assert res.latest.cal_start == res.latest.train_end_label_date
    r_short = simulate_returns(WARMUP + 441 - 51, seed=4)     # cal would be 49 < 50
    with pytest.raises(InsufficientHistoryError) as exc:
        run(r_short, cfg)
    msg = str(exc.value)
    # need with the minimum calibration size: 200 + 4 + 50 + 4 + 128 + 5 = 391 > 390 available
    assert "390 modelling rows" in msg and "391 are needed" in msg and "Remedies" in msg
    assert "128 evaluation rows" in msg and "63 development rows" in msg


def _independent_ratio(res: WalkForwardResult, y: pd.Series, X: pd.DataFrame, w: int) -> float:
    p = res.predictions.dropna(subset=["y_true"])
    recent = p.iloc[-w:]
    rec = np.mean(np.abs(np.log(recent["y_true"] / recent["pred_ml"])))
    cal = X.loc[res.latest.cal_start:res.latest.cal_end]
    e = np.log(y.loc[cal.index].to_numpy()) - np.log(res.latest_model.predict(cal))
    return float(rec / np.mean(np.abs(e)))


def test_recent_error_deterioration_warning(returns, base_run, inputs) -> None:
    X, y, base = inputs
    cfg = small_cfg()
    ratio = _independent_ratio(base_run, y, X, cfg.recent_error_window)
    assert base_run.latest.recent_error_ratio == pytest.approx(ratio, rel=1e-12)
    has_warning = any("materially worse" in w for w in base_run.latest.warnings)
    assert has_warning == (ratio > cfg.recent_error_ratio_warning)
    # make the last 20 labelled outcomes 5x larger than anything the models expect
    cfg2 = small_cfg(recent_error_window=20)
    y2 = y.copy()
    last_lab = N_ROWS - 1 - H
    y2.iloc[last_lab - 19:last_lab + 1] *= 5.0
    with small_grids():
        res = run_walkforward(X, y2, base, H, cfg2)
    ratio2 = _independent_ratio(res, y2, X, 20)
    assert res.latest.recent_error_ratio == pytest.approx(ratio2, rel=1e-12)
    assert ratio2 > 1.5
    msg = [w for w in res.latest.warnings if "materially worse" in w]
    assert len(msg) == 1
    # overlapping targets: 20 rows at h = 5 hold 20 // 5 = 4 non-overlapping outcomes
    assert "about 4 non-overlapping 5-session outcomes" in msg[0] and "noisy" in msg[0]


def test_target_values_on_unobservable_rows_are_ignored(base_run, inputs) -> None:
    X, y, base = inputs
    y_bad = y.copy()
    y_bad.iloc[-H:] = 0.2
    with small_grids():
        res = run_walkforward(X, y_bad, base, H, small_cfg())
    assert any("last 5 rows" in w for w in res.warnings)
    pd.testing.assert_frame_equal(res.predictions, base_run.predictions, check_exact=True)


def test_input_validation_and_superset_alignment(base_run, returns) -> None:
    cfg = small_cfg()
    X, y, base = build_inputs(returns, H, cfg)
    with pytest.raises(ValueError):
        run_walkforward(X, y.iloc[1:], base, H, cfg)
    with pytest.raises(ValueError):
        run_walkforward(X, y, base[["hist"]], H, cfg)
    with pytest.raises(ValueError):
        run_walkforward(X, y, base, 0, cfg)
    # baselines on the FULL return history (superset index) are sub-selected without filling
    idx = pd.bdate_range("2010-01-04", periods=len(returns), name="date")
    full_base = baseline_forecasts(pd.Series(returns, index=idx), cfg)
    with small_grids():
        res = run_walkforward(X, y, full_base, H, cfg)
    pd.testing.assert_frame_equal(res.predictions, base_run.predictions, check_exact=True)


def test_progress_callback(returns) -> None:
    calls: list[tuple[float, str]] = []
    with small_grids():
        run(returns, small_cfg(tune=True), progress=lambda f, m: calls.append((f, m)))
    fracs = [f for f, _ in calls]
    assert fracs and fracs == sorted(fracs) and fracs[-1] == 1.0 and all(0 <= f <= 1 for f in fracs)


# ---------------------------------------------------------------------------------------
# moderate-size timing smoke test (default model grid and configuration)
# ---------------------------------------------------------------------------------------
@pytest.mark.slow
def test_timing_smoke_default_config(record_property) -> None:
    cfg = ModelConfig()                    # gbm_qlike, tuning on, min_train 504, cal 252, refit 21
    r = simulate_returns(1_800, seed=21)   # 1,740 modelling rows
    X, y, base = build_inputs(r, 20, cfg, n_noise=19)
    assert X.shape[1] == 30
    t = time.perf_counter()
    res = run_walkforward(X, y, base, 20, cfg)
    elapsed = time.perf_counter() - t
    record_property("walkforward_seconds", round(elapsed, 2))
    assert res.tuning is not None and len(res.tuning) == len(ml.PARAM_GRIDS["gbm_qlike"])
    assert np.isfinite(res.predictions.dropna(subset=["y_true"])["pred_ml"]).all()
    # documented target: < 15 s per horizon for gbm_qlike including tuning (typically ~1-3 s here,
    # including the parallel workers' cold start)
    assert elapsed < 15.0, f"walk-forward took {elapsed:.1f}s"
