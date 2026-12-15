"""Independent numerical checks for penalised log-link variance regression."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import GammaRegressor

from src.models.ml import feature_columns_for, make_model
from src.models.variance import VarianceFit, asymmetric_inputs


def test_constant_inputs_learn_mean_variance_without_penalising_intercept() -> None:
    X = np.ones((4, 3))
    y = np.array([0.01, 0.04, 0.09, 0.16])
    fit = VarianceFit.train(X, y, alpha=4.0)
    np.testing.assert_allclose(fit.variance(X), y.mean(), rtol=1e-12)
    np.testing.assert_array_equal(fit.slopes, np.zeros(3))


@pytest.mark.parametrize("alpha", [0.001, 0.01, 0.1])
def test_optimiser_matches_independent_gamma_glm(alpha: float) -> None:
    rng = np.random.default_rng(634)
    X = rng.normal(size=(1500, 6))
    X[:, 1] = 0.7 * X[:, 0] + 0.3 * X[:, 1]
    y = np.exp(-4 + X[:, 0] * 0.6 + 0.2 * X[:, 3]) * rng.gamma(3, 1 / 3, len(X))
    train = X[:1300]
    fit = VarianceFit.train(train, y[:1300], alpha)
    z = (X - train.mean(axis=0)) / train.std(axis=0)
    reference = GammaRegressor(alpha=alpha, solver="newton-cholesky", max_iter=200, tol=1e-10)
    reference.fit(z[:1300], y[:1300])
    np.testing.assert_allclose(fit.variance(X[1300:]), reference.predict(z[1300:]), rtol=2e-7)
    assert abs(np.mean(y[:1300] / fit.variance(train)) - 1) < 1e-8
    assert fit.gradient_norm < 1e-8


def test_rescaling_units_and_missing_features() -> None:
    X = np.array([[0.0, np.nan], [1.0, 2.0], [np.inf, 4.0], [2.0, 3.0]])
    y = np.array([0.002, 0.009, 0.016, 0.007])
    fit = VarianceFit.train(X, y, alpha=0.01)
    clean = np.array([[0.0, 3.0], [1.0, 2.0], [1.0, 4.0], [2.0, 3.0]])
    rescaled = VarianceFit.train(clean, y * 10000, alpha=0.01)
    np.testing.assert_allclose(fit.variance(X) * 10000, rescaled.variance(clean), rtol=1e-8)
    np.testing.assert_array_equal(fit.variance(X[:1]), fit.variance(X)[:1])


def test_signed_inputs_have_defined_units_and_safe_flat_case() -> None:
    # The four scale features are already annualised decimal volatilities.
    X = np.array([[0.1, 0.2, 0.3, 0.4, 0.1, -0.2 / np.sqrt(252)], [0.0] * 6])
    transformed = asymmetric_inputs(X)
    np.testing.assert_allclose(transformed[0], [*np.log(X[0, :4]), 0.25, -1.0])
    np.testing.assert_allclose(transformed[1], [*np.log([1e-6] * 4), 0, 0])
    assert np.isfinite(transformed).all()


@pytest.mark.parametrize("bad", [0, -0.1, np.nan, np.inf])
def test_invalid_inputs_are_not_silently_repaired(bad: float) -> None:
    X = np.ones((2, 2))
    with pytest.raises(ValueError, match="variance"):
        VarianceFit.train(X, np.array([1.0, bad]), alpha=0.1)
    with pytest.raises(ValueError, match="alpha"):
        VarianceFit.train(X, np.ones(2), alpha=bad)


def test_degenerate_shapes_and_fit_failures_are_explicit() -> None:
    with pytest.raises(ValueError, match="shape"):
        VarianceFit.train(np.ones((2, 3)), np.ones(3), alpha=1)
    with pytest.raises(ValueError, match="missing"):
        VarianceFit.train(np.full((2, 3), np.nan), np.ones(2), alpha=1)
    with pytest.raises(RuntimeError, match="converge"):
        VarianceFit.train(np.arange(4.0)[:, None], np.arange(1.0, 5), alpha=1, max_iter=1)
    with pytest.raises(ValueError, match="features"):
        asymmetric_inputs(np.ones((2, 3)))
    with pytest.raises(ValueError, match="shape"):
        VarianceFit.train(np.ones((3, 2)), np.ones(3), 1).variance(np.ones((2, 3)))


def test_dashboard_model_uses_the_same_six_features_as_the_own_control() -> None:
    cols = ["rv_5", "rv_20", "rv_60", "ewma_vol", "downside_vol_20", "ret_1d"]
    assert feature_columns_for("har_qlike", ["unrelated", *reversed(cols)]) == cols
    with pytest.raises(ValueError, match="ret_1d"):
        feature_columns_for("har_qlike", cols[:-1])
    rng = np.random.default_rng(5)
    X = pd.DataFrame(rng.uniform(0.05, 0.25, size=(400, 6)), columns=cols)
    X["ret_1d"] = rng.normal(0, 0.01, size=len(X))
    X["downside_vol_20"] = X.rv_20 * rng.uniform(0, 1, size=len(X))
    y = pd.Series(rng.uniform(0.04, 0.26, size=len(X)))
    model = make_model("har_qlike").fit(X.iloc[:300], y.iloc[:300])
    direct = VarianceFit.train(asymmetric_inputs(X.to_numpy()[:300]), y.to_numpy()[:300] ** 2, 0.01)
    np.testing.assert_allclose(
        model.predict(X.iloc[300:]) ** 2, direct.variance(asymmetric_inputs(X.to_numpy()[300:]))
    )
    assert model.get_params()["target"] == "variance"


def test_new_model_flows_through_cli_walkforward_and_export(tmp_path) -> None:
    import json

    from tests.test_cli import _run

    proc = _run(
        [
            "--synthetic",
            "--ticker",
            "SPY",
            "--model",
            "har_qlike",
            "--no-tune",
            "--start",
            "2016-01-04",
            "--end",
            "2025-12-31",
            "--out",
            str(tmp_path / "runs"),
        ],
        tmp_path,
    )
    assert proc.returncode == 0, proc.stderr
    (run,) = (tmp_path / "runs").iterdir()
    assert json.loads((run / "manifest.json").read_text())["config"]["model"]["model"] == "har_qlike"
    forecasts = pd.read_parquet(run / "predictions_h20.parquet")
    assert (forecasts.pred_ml > 0).all()
    assert "Asymmetric HAR" in (run / "report.md").read_text(encoding="utf-8")
