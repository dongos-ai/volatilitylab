"""Tests for the split-conformal log-residual intervals (src/models/intervals.py)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.models.intervals import (
    apply_interval,
    calibrate_log_residual_interval,
    conformal_ranks,
    log_residuals,
)


@pytest.mark.parametrize("n,coverage,expected", [
    # alpha = 0.2: k_lo = floor((n+1)*0.1), k_hi = ceil((n+1)*0.9)
    (9, 0.8, (1, 9)),        # floor(1.0) = 1, ceil(9.0) = 9
    (19, 0.8, (2, 18)),      # floor(2.0) = 2, ceil(18.0) = 18
    (99, 0.8, (10, 90)),     # floor(10) = 10, ceil(90) = 90 (naive float math gives 9 and 91)
    (100, 0.8, (10, 91)),    # floor(10.1) = 10, ceil(90.9) = 91
    (4, 0.8, (0, 5)),        # floor(0.5) = 0 -> -inf; ceil(4.5) = 5 > 4 -> +inf
    (0, 0.8, (0, 1)),
    (99, 0.9, (5, 95)),      # alpha = 0.1: floor(100*0.05) = 5, ceil(100*0.95) = 95
    (251, 0.8, (25, 227)),   # floor(25.2) = 25, ceil(226.8) = 227
])
def test_conformal_ranks_exact(n: int, coverage: float, expected: tuple[int, int]) -> None:
    assert conformal_ranks(n, coverage) == expected


def _make(e: np.ndarray, pred_level: float = 0.2, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Calibration pairs with known log residuals e (predictions vary, residuals shuffled)."""
    rng = np.random.default_rng(seed)
    pred = pred_level * np.exp(rng.normal(0, 0.3, e.size))
    y = pred * np.exp(e)
    return y, pred


@pytest.mark.parametrize("n,k_lo,k_hi", [(9, 1, 9), (19, 2, 18), (99, 10, 90), (100, 10, 91)])
def test_quantile_rule_on_known_residuals(n: int, k_lo: int, k_hi: int) -> None:
    # well-separated residuals (spacing 0.01) in shuffled order: the k-th smallest is known
    e_sorted = np.round(np.linspace(-0.5, -0.5 + 0.01 * (n - 1), n), 10)
    e = np.random.default_rng(n).permutation(e_sorted)
    y, pred = _make(e)
    q_lo, q_hi = calibrate_log_residual_interval(y, pred, coverage=0.8)
    assert q_lo == pytest.approx(e_sorted[k_lo - 1], abs=1e-12)
    assert q_hi == pytest.approx(e_sorted[k_hi - 1], abs=1e-12)


def test_small_calibration_gives_infinite_bounds() -> None:
    y, pred = _make(np.array([0.1, -0.2, 0.05, 0.3]))
    q_lo, q_hi = calibrate_log_residual_interval(y, pred, coverage=0.8)
    assert q_lo == -math.inf and q_hi == math.inf
    lower, upper = apply_interval(np.array([0.15, 0.3]), q_lo, q_hi)
    np.testing.assert_array_equal(lower, [0.0, 0.0])
    assert np.all(np.isinf(upper)) and np.all(upper > 0)
    # empty calibration set -> (-inf, +inf)
    assert calibrate_log_residual_interval(np.array([]), np.array([]), 0.8) == (-math.inf, math.inf)


def test_invalid_pairs_are_dropped_before_ranking() -> None:
    # 9 valid residuals -> (k_lo, k_hi) = (1, 9) -> min and max of the VALID residuals
    e = np.linspace(-0.4, 0.4, 9)
    y, pred = _make(e)
    y_bad = np.concatenate([y, [np.nan, 0.2, 0.0, 0.3]])
    p_bad = np.concatenate([pred, [0.2, np.nan, 0.2, 0.0]])
    q_lo, q_hi = calibrate_log_residual_interval(y_bad, p_bad, 0.8)
    assert q_lo == pytest.approx(-0.4, abs=1e-12) and q_hi == pytest.approx(0.4, abs=1e-12)
    assert log_residuals(y_bad, p_bad).size == 9


def test_apply_interval_formula_and_edge_cases() -> None:
    pred = np.array([0.1, 0.2, np.nan, 0.0, -0.1])
    lower, upper = apply_interval(pred, -0.5, 0.25)
    # lower = pred * exp(q_lo), upper = pred * exp(q_hi); invalid predictions -> NaN
    np.testing.assert_allclose(lower[:2], [0.1 * math.exp(-0.5), 0.2 * math.exp(-0.5)], rtol=1e-15)
    np.testing.assert_allclose(upper[:2], [0.1 * math.exp(0.25), 0.2 * math.exp(0.25)], rtol=1e-15)
    assert np.isnan(lower[2:]).all() and np.isnan(upper[2:]).all()
    # one-sided infinite quantiles
    lo, hi = apply_interval(np.array([0.2]), -math.inf, 0.1)
    assert lo[0] == 0.0 and hi[0] == pytest.approx(0.2 * math.exp(0.1))
    lo, hi = apply_interval(np.array([0.2]), -0.1, math.inf)
    assert lo[0] == pytest.approx(0.2 * math.exp(-0.1)) and hi[0] == math.inf
    # positive q_lo (systematically biased model): the point lies below the interval, bounds still >= 0
    lo, hi = apply_interval(np.array([0.2]), 0.1, 0.3)
    assert 0 <= lo[0] and lo[0] > 0.2
    with pytest.raises(ValueError):
        apply_interval(np.array([0.2]), 0.3, 0.1)


def test_lower_bound_never_negative() -> None:
    rng = np.random.default_rng(3)
    pred = np.exp(rng.normal(-1.5, 1.0, 1000))
    for q_lo in (-50.0, -2.0, 0.0, 1.0, -math.inf):
        lower, _ = apply_interval(pred, q_lo, q_lo + 1 if math.isfinite(q_lo) else 1.0)
        assert np.all(lower >= 0)


def test_coverage_close_to_nominal_on_iid_lognormal_errors() -> None:
    # Exchangeable residuals: P(q_lo <= e_new <= q_hi) = (k_hi - k_lo) / (n + 1).
    # n = 100, coverage 0.8 -> (91 - 10) / 101 = 0.80198 (>= nominal by construction).
    rng = np.random.default_rng(12345)
    n, trials = 100, 20_000
    hits = 0
    for _ in range(trials):
        pred = np.exp(rng.normal(-1.6, 0.3, n + 1))
        y = pred * np.exp(rng.normal(0.1, 0.4, n + 1))     # lognormal multiplicative error
        q_lo, q_hi = calibrate_log_residual_interval(y[:n], pred[:n], 0.8)
        lo, hi = apply_interval(pred[n:], q_lo, q_hi)
        hits += int(lo[0] <= y[n] <= hi[0])
    expected = 81 / 101
    se = math.sqrt(expected * (1 - expected) / trials)       # ~0.0028
    assert abs(hits / trials - expected) < 4 * se


def test_coverage_argument_validation() -> None:
    with pytest.raises(ValueError):
        conformal_ranks(10, 1.0)
    with pytest.raises(ValueError):
        calibrate_log_residual_interval(np.ones(3), np.ones(2), 0.8)
