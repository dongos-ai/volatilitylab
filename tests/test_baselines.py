"""Tests for src/models/baselines.py (hand-checked values derived in comments)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.config import ModelConfig
from src.models.baselines import baseline_forecasts, ewma_vol_forecast, historical_vol_forecast


def _series(values: list[float]) -> pd.Series:
    idx = pd.bdate_range("2020-01-01", periods=len(values), name="date")
    return pd.Series(values, index=idx, dtype=float)


def test_historical_vol_hand_checked() -> None:
    r = _series([np.nan, 0.01, -0.02, 0.03, 0.00, 0.01])
    hist = historical_vol_forecast(r, window=3)
    # Row 3 uses r1, r2, r3 (including the same-day return r3):
    #   squares 1e-4 + 4e-4 + 9e-4 = 1.4e-3; 252/3 = 84; 84 * 1.4e-3 = 0.1176
    # Row 4 uses r2..r4: 4e-4 + 9e-4 + 0 = 1.3e-3 -> 84 * 1.3e-3 = 0.1092
    # Row 5 uses r3..r5: 9e-4 + 0 + 1e-4 = 1.0e-3 -> 0.084
    assert hist.iloc[3] == pytest.approx(math.sqrt(0.1176), rel=1e-12)
    assert hist.iloc[4] == pytest.approx(math.sqrt(0.1092), rel=1e-12)
    assert hist.iloc[5] == pytest.approx(math.sqrt(0.084), rel=1e-12)
    # rows 0..2 have fewer than 3 returns in the window (row 0 return is NaN)
    assert hist.iloc[:3].isna().all()
    assert hist.name == "hist"
    assert hist.index.equals(r.index)


def test_historical_vol_trading_days_parameter() -> None:
    r = _series([np.nan, 0.01, -0.02, 0.03])
    # sqrt(1/3 * 1.4e-3) with a 1-session "year"
    assert historical_vol_forecast(r, window=3, trading_days=1).iloc[3] == pytest.approx(
        math.sqrt(1.4e-3 / 3), rel=1e-12)


def test_ewma_hand_checked() -> None:
    r = _series([np.nan, 0.01, 0.02, 0.03, -0.01])
    ewma = ewma_vol_forecast(r, lam=0.5, init_window=2)
    # init on the row of the 2nd valid return (row 2): s2 = (1e-4 + 4e-4) / 2 = 2.5e-4
    #   annualised sqrt(252 * 2.5e-4) = sqrt(0.063)
    # row 3: s2 = 0.5 * 2.5e-4 + 0.5 * 9e-4 = 5.75e-4 -> sqrt(252 * 5.75e-4) = sqrt(0.1449)
    # row 4: s2 = 0.5 * 5.75e-4 + 0.5 * 1e-4 = 3.375e-4 -> sqrt(252 * 3.375e-4) = sqrt(0.08505)
    assert ewma.iloc[:2].isna().all()
    assert ewma.iloc[2] == pytest.approx(math.sqrt(0.063), rel=1e-12)
    assert ewma.iloc[3] == pytest.approx(math.sqrt(0.1449), rel=1e-12)
    assert ewma.iloc[4] == pytest.approx(math.sqrt(0.08505), rel=1e-12)
    assert ewma.name == "ewma"


@pytest.mark.parametrize("fn", [lambda r: historical_vol_forecast(r, 10),
                                lambda r: ewma_vol_forecast(r, 0.94, 10)])
def test_baselines_are_causal(fn) -> None:
    rng = np.random.default_rng(1)
    values = rng.normal(0, 0.01, 200)
    values[0] = np.nan
    r = _series(list(values))
    base = fn(r)
    cut = 120
    perturbed = values.copy()
    perturbed[cut:] = perturbed[cut:] * 5 + 0.02
    base_p = fn(_series(list(perturbed)))
    # rows before the cut use only returns before the cut -> bit-identical
    pd.testing.assert_series_equal(base.iloc[:cut], base_p.iloc[:cut], check_exact=True)
    # the forecast on the cut row includes that row's own return, so it must change
    assert base.iloc[cut] != base_p.iloc[cut]


def test_baseline_forecasts_uses_config_and_full_index() -> None:
    rng = np.random.default_rng(2)
    values = rng.normal(0, 0.012, 300)
    values[0] = np.nan
    r = _series(list(values))
    cfg = ModelConfig(hist_vol_window=15, ewma_lambda=0.9, ewma_init_window=12)
    out = baseline_forecasts(r, cfg)
    assert list(out.columns) == ["hist", "ewma"]
    assert out.index.equals(r.index)
    pd.testing.assert_series_equal(out["hist"], historical_vol_forecast(r, 15), check_names=False)
    pd.testing.assert_series_equal(out["ewma"], ewma_vol_forecast(r, 0.9, 12), check_names=False)
    # first valid rows follow from the windows: hist needs returns 1..15 -> row 15;
    # ewma initialises on the 12th valid return -> row 12
    assert out["hist"].first_valid_index() == r.index[15]
    assert out["ewma"].first_valid_index() == r.index[12]
