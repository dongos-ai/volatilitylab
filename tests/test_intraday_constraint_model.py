"""Single-inequality optimization, stationarity and mature training labels."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.intraday.constraint_model import METHODS, J, check, forecast, residual, solve
from src.intraday.features import COLUMNS, CONTROLS, HOUR
from src.intraday.walk import ANCHOR, predict


def synthetic(sign):
    x = np.random.default_rng(108).standard_normal((1200, len(CONTROLS)))
    x[:, J] = 0.8 * x[:, 0] + 0.6 * x[:, J]
    y = np.exp(0.8 * sign * x[:, J] - 0.2 * x[:, 1])
    return x, y


def test_feasible_unrestricted_optimum_is_retained():
    x, y = synthetic(1)
    models, cert = solve(x, y)
    assert models["restricted"] is models["controls"]
    assert cert["controls"] > 0
    assert residual(cert) < 1e-8
    broken = {**cert, "weekly_gradient": 1.0}
    with pytest.raises(ValueError, match="KKT"):
        check(broken)


def test_negative_unrestricted_slope_requires_reoptimizing_the_other_coefficients():
    x, y = synthetic(-1)
    models, cert = solve(x, y)
    original = models["controls"]
    optimum = models["restricted"]
    assert cert["controls"] < 0 and cert["restricted"] == 0
    assert cert["weekly_gradient"] > 0
    assert residual(cert) < 1e-8
    assert cert["profile_error"] < 1e-6
    b = original.slopes.copy()
    b[J] = 0
    clipped = replace(original, slopes=b)

    def objective(fit):
        var = fit.variance(x)
        return (y / var + np.log(var)).mean() + 0.005 * fit.slopes @ fit.slopes

    assert objective(original) < objective(optimum) < objective(clipped)
    small = optimum.slopes.copy()
    small[J] += 1e-6
    directional = (objective(replace(optimum, slopes=small)) - objective(optimum)) * 1e6
    assert directional == pytest.approx(cert["weekly_gradient"], abs=2e-6)
    perturbed = x.copy()
    perturbed[:, J] += 1
    np.testing.assert_array_equal(optimum.variance(x), optimum.variance(perturbed))
    for field, value in (
        ("restricted", -1e-13),
        ("free_max", 1e-7),
        ("weekly_gradient", -1e-5),
        ("intercept_gradient", -1e-7),
        ("n", False),
        ("profile_error", np.nan),
    ):
        with pytest.raises(ValueError):
            check({**cert, field: value})


def table():
    t = pd.date_range(ANCHOR - 4650 * HOUR, ANCHOR + 200 * HOUR, freq="h")
    data = pd.DataFrame(
        np.random.default_rng(283).uniform(0.1, 0.9, size=(len(t), len(COLUMNS))), index=t, columns=COLUMNS
    )
    data[["rv", "rv5", "bipower"]] /= 8760
    return data


def test_baselines_equal_the_frozen_forecaster_at_the_same_cutoffs():
    hourly = table()
    first = ANCHOR - HOUR
    last = ANCHOR + 180 * HOUR
    observed, fits = forecast(hourly, first, last)
    reference, _ = predict(hourly, 6, first)
    assert list(fits) == ["2022-12-25", "2023-01-01", "2023-01-08"]
    for k in ("controls", "har", "y"):
        np.testing.assert_allclose(observed[k], reference.loc[observed.index, k], rtol=1e-11, atol=1e-12)


def test_first_unseen_return_cannot_change_the_fit_or_first_forecast():
    hourly = table()
    initial, fits = forecast(hourly, ANCHOR, ANCHOR + 30 * HOUR)
    hourly.loc[ANCHOR + 2 * HOUR, "rv"] *= 1e6
    changed, new = forecast(hourly, ANCHOR, ANCHOR + 30 * HOUR)
    assert fits == new
    assert initial.y.iloc[0] != changed.y.iloc[0]
    pd.testing.assert_frame_equal(initial[list(METHODS)].iloc[:2], changed[list(METHODS)].iloc[:2])
    # A label ending exactly at the refit is eligible.
    hourly.loc[ANCHOR, "rv"] *= 50
    _, effective = forecast(hourly, ANCHOR, ANCHOR + 30 * HOUR)
    assert effective != fits


def test_missing_label_retains_an_available_forecast_and_broken_clocks_fail():
    hourly = table()
    hourly.loc[ANCHOR + 2 * HOUR, "rv"] = np.nan
    observed, _ = forecast(hourly, ANCHOR, ANCHOR + 20 * HOUR)
    assert np.isnan(observed.y.iloc[0]) and observed[list(METHODS)].iloc[0].notna().all()
    assert observed[list(METHODS)].iloc[2].isna().all()
    with pytest.raises(ValueError, match="clock"):
        forecast(hourly.drop(index=hourly.index[55]), ANCHOR, ANCHOR + 20 * HOUR)
    with pytest.raises(ValueError, match="mature history"):
        forecast(hourly.iloc[2000:], ANCHOR, ANCHOR + 20 * HOUR)
