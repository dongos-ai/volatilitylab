"""Tests for the forward realised-volatility target and label timing (src/features/targets.py).

Expected numbers are derived by hand in the comments from the definition

    y_t = sqrt((252 / h) * sum_{i=1..h} r_{t+i}^2),   r_t = ln(C_t / C_{t-1}),

never copied from the implementation's output.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.features.targets import (
    forward_realized_vol,
    label_available_dates,
    log_returns,
    realized_vol_target,
)
from src.features.volatility import trailing_realized_vol

# Daily log returns r_1 .. r_7 of the tiny 8-close series (r_0 does not exist).
TINY_R = [0.01, -0.02, 0.03, 0.0, -0.01, 0.02, -0.03]
# Squares:  r1^2=0.0001 r2^2=0.0004 r3^2=0.0009 r4^2=0 r5^2=0.0001 r6^2=0.0004 r7^2=0.0009


def _tiny_close() -> pd.Series:
    """8 closes C_0..C_7 with C_0 = 100 and ln(C_i / C_{i-1}) = TINY_R[i-1]."""
    idx = pd.bdate_range("2024-01-01", periods=8, name="date")
    close = 100.0 * np.exp(np.concatenate([[0.0], np.cumsum(TINY_R)]))
    return pd.Series(close, index=idx, name="close")


def _returns_series(values: list[float], start: str = "2024-01-01") -> pd.Series:
    """Return series whose row 0 is NaN (no previous close) followed by ``values``."""
    idx = pd.bdate_range(start, periods=len(values) + 1, name="date")
    return pd.Series([np.nan, *values], index=idx, dtype="float64")


# --------------------------------------------------------------------------------------
# log returns
# --------------------------------------------------------------------------------------

def test_log_returns_first_nan_then_exact_log_ratios() -> None:
    close = _tiny_close()
    r = log_returns(close)
    assert r.index.equals(close.index)
    assert np.isnan(r.iloc[0])
    np.testing.assert_allclose(r.iloc[1:].to_numpy(), TINY_R, rtol=0, atol=1e-13)
    # explicit single value: ln(C_1 / C_0) with C_0 = 100, C_1 = 100 * e^0.01
    assert r.iloc[1] == pytest.approx(math.log(close.iloc[1] / 100.0), abs=1e-15)


def test_log_returns_nonpositive_close_gives_nan_not_inf() -> None:
    idx = pd.bdate_range("2024-01-01", periods=4, name="date")
    close = pd.Series([100.0, 0.0, 101.0, 102.0], index=idx)
    r = log_returns(close)
    assert not np.isinf(r.to_numpy()).any()
    assert r.isna().tolist() == [True, True, True, False]  # ln(0/100), ln(101/0) -> NaN
    assert r.iloc[3] == pytest.approx(math.log(102.0 / 101.0))


# --------------------------------------------------------------------------------------
# (1) hand-computed target on a tiny series
# --------------------------------------------------------------------------------------

def test_forward_vol_hand_computed_h2() -> None:
    y = realized_vol_target(_tiny_close(), horizon=2)
    # factor 252/2 = 126
    expected = [
        math.sqrt(126 * (0.0001 + 0.0004)),  # t=0: r1, r2 -> sqrt(0.0630) = 0.25099801
        math.sqrt(126 * (0.0004 + 0.0009)),  # t=1: r2, r3 -> sqrt(0.1638) = 0.40472213
        math.sqrt(126 * (0.0009 + 0.0)),     # t=2: r3, r4 -> sqrt(0.1134) = 0.33674916
        math.sqrt(126 * (0.0 + 0.0001)),     # t=3: r4, r5 -> sqrt(0.0126) = 0.11224972
        math.sqrt(126 * (0.0001 + 0.0004)),  # t=4: r5, r6 -> sqrt(0.0630)
        math.sqrt(126 * (0.0004 + 0.0009)),  # t=5: r6, r7 -> sqrt(0.1638)
    ]
    np.testing.assert_allclose(y.iloc[:6].to_numpy(), expected, rtol=1e-10)
    assert y.iloc[0] == pytest.approx(0.25099801, abs=1e-8)
    # last h = 2 rows have no complete future window
    assert y.iloc[6:].isna().all()
    assert y.notna().sum() == 6


def test_forward_vol_hand_computed_h3() -> None:
    y = realized_vol_target(_tiny_close(), horizon=3)
    # factor 252/3 = 84
    expected = [
        math.sqrt(84 * (0.0001 + 0.0004 + 0.0009)),  # t=0: r1..r3 -> sqrt(0.1176) = 0.34292856
        math.sqrt(84 * (0.0004 + 0.0009 + 0.0)),     # t=1: r2..r4 -> sqrt(0.1092) = 0.33045423
        math.sqrt(84 * (0.0009 + 0.0 + 0.0001)),     # t=2: r3..r5 -> sqrt(0.0840) = 0.28982753
        math.sqrt(84 * (0.0 + 0.0001 + 0.0004)),     # t=3: r4..r6 -> sqrt(0.0420) = 0.20493902
        math.sqrt(84 * (0.0001 + 0.0004 + 0.0009)),  # t=4: r5..r7 -> sqrt(0.1176)
    ]
    np.testing.assert_allclose(y.iloc[:5].to_numpy(), expected, rtol=1e-10)
    assert y.iloc[2] == pytest.approx(0.28982753, abs=1e-8)
    assert y.iloc[5:].isna().all()
    assert y.notna().sum() == 5


def test_forward_vol_from_returns_matches_same_hand_values() -> None:
    r = _returns_series(TINY_R)
    y = forward_realized_vol(r, 2)
    assert y.index.equals(r.index)
    assert y.iloc[3] == pytest.approx(math.sqrt(126 * 0.0001), rel=1e-12)  # r4=0, r5=0.01
    assert y.iloc[6:].isna().all()


def test_label_available_dates_tiny() -> None:
    idx = _tiny_close().index
    for h in (2, 3):
        lab = label_available_dates(idx, h)
        assert lab.index.equals(idx)
        assert lab.dtype == idx.dtype  # resolution preserved (s/us/ns never assumed)
        for p in range(len(idx) - h):
            assert lab.iloc[p] == idx[p + h]
        assert lab.iloc[len(idx) - h:].isna().all()
        assert lab.notna().sum() == len(idx) - h


def test_label_available_dates_counts_sessions_not_calendar_days() -> None:
    # Friday row with h=1 becomes observable on Monday (next session), not Saturday.
    idx = pd.DatetimeIndex(["2024-01-04", "2024-01-05", "2024-01-08", "2024-01-09"], name="date")
    lab = label_available_dates(idx, 1)
    assert lab.iloc[1] == pd.Timestamp("2024-01-08")
    assert pd.isna(lab.iloc[3])


def test_label_available_dates_horizon_longer_than_index() -> None:
    idx = pd.bdate_range("2024-01-01", periods=3, name="date")
    lab = label_available_dates(idx, 5)
    assert len(lab) == 3 and lab.isna().all()


# --------------------------------------------------------------------------------------
# (2) annualisation sqrt(252/h * sum r^2), RMS (no mean subtraction)
# --------------------------------------------------------------------------------------

@pytest.mark.parametrize("h", [1, 5, 20])
def test_annualisation_constant_positive_returns(h: int) -> None:
    # Every r = +0.01: sum of h squares = h * 1e-4, so y = sqrt(252/h * h * 1e-4) = 0.01*sqrt(252)
    # = 0.15874508. A sample standard deviation would give 0 (constant returns) and a
    # non-annualised RMS would give 0.01; both are rejected here.
    r = _returns_series([0.01] * 40)
    y = forward_realized_vol(r, h)
    valid = y.dropna()
    assert len(valid) == len(r) - h
    np.testing.assert_allclose(valid.to_numpy(), 0.01 * math.sqrt(252), rtol=1e-12)
    assert valid.iloc[0] == pytest.approx(0.15874508, abs=1e-8)


def test_annualisation_uses_252_over_h_not_252_times_h() -> None:
    # h=5 window with squares 0.0004, 0, 0, 0, 0 -> y = sqrt(252/5 * 0.0004) = sqrt(0.02016) = 0.14198591
    r = _returns_series([0.02, 0.0, 0.0, 0.0, 0.0, 0.0])
    y = forward_realized_vol(r, 5)
    assert y.iloc[0] == pytest.approx(math.sqrt(252 / 5 * 0.0004), rel=1e-12)
    assert y.iloc[0] == pytest.approx(0.14198591, abs=1e-8)


def test_trading_days_argument() -> None:
    r = _returns_series([0.01] * 10)
    y = forward_realized_vol(r, 5, trading_days=365)
    assert y.iloc[0] == pytest.approx(0.01 * math.sqrt(365), rel=1e-12)


def test_target_window_is_t_plus_1_to_t_plus_h_exactly() -> None:
    # A single return spike r_k = 0.1 (k = 20) among zero returns. For h = 5 the target of
    # row t is non-zero iff k lies in {t+1, ..., t+5}, i.e. t in {15, ..., 19}. In particular
    # the spike's own row (t = 20) must NOT see it, and neither may row 14.
    k, h = 20, 5
    values = [0.0] * 40
    values[k - 1] = 0.1  # values[j] is r_{j+1}
    r = _returns_series(values)
    assert r.iloc[k] == 0.1
    y = forward_realized_vol(r, h)
    spike_vol = math.sqrt(252 / 5 * 0.01)  # sqrt(0.504) = 0.70992957
    for t in range(0, len(r) - h):
        expected = spike_vol if k - h <= t <= k - 1 else 0.0
        assert y.iloc[t] == pytest.approx(expected, abs=1e-12), t
    assert y.iloc[k - h] == pytest.approx(0.70992957, abs=1e-8)


def test_target_equals_trailing_rms_measured_h_sessions_later() -> None:
    rng = np.random.default_rng(3)
    r = _returns_series(list(rng.normal(0, 0.015, 120)))
    for h in (5, 20):
        y = forward_realized_vol(r, h)
        trailing = trailing_realized_vol(r, h)
        np.testing.assert_allclose(y.iloc[: len(r) - h].to_numpy(), trailing.iloc[h:].to_numpy(),
                                   rtol=1e-12, equal_nan=True)


@pytest.mark.parametrize("h", [5, 20])
def test_target_row_t_equals_feature_rv_h_on_row_t_plus_h(h: int) -> None:
    # Timestamp alignment between the feature table and the label: the target on row t is the
    # trailing rv_h *feature* observed h sessions later, and never the rv_h of row t itself.
    from src.features.engineering import build_features
    from tests.conftest import make_price_frame

    prices = make_price_frame(300, seed=8)
    feats = build_features(prices)
    y = realized_vol_target(prices["close"], h)
    n = len(prices)
    np.testing.assert_array_equal(y.iloc[: n - h].to_numpy(), feats[f"rv_{h}"].iloc[h:].to_numpy())
    assert y.iloc[n - h:].isna().all()
    # label dates: the feature row that "reveals" y_t is exactly label_available_dates(t)
    lab = label_available_dates(prices.index, h)
    t = 100
    assert lab.iloc[t] == prices.index[t + h]
    assert y.iloc[t] == feats[f"rv_{h}"].loc[lab.iloc[t]]
    # and the contemporaneous feature is a different quantity (guards against a zero shift)
    assert not np.allclose(y.iloc[h: n - h].to_numpy(), feats[f"rv_{h}"].iloc[h: n - h].to_numpy())


def test_missing_future_return_makes_target_nan() -> None:
    values = [0.01] * 15
    values[7] = np.nan  # r_8 missing
    r = _returns_series(values)
    y = forward_realized_vol(r, 3)
    # r_8 is in the window of rows t with t+1 <= 8 <= t+3, i.e. t = 5, 6, 7
    assert y.iloc[5:8].isna().all()
    assert y.iloc[4] == pytest.approx(0.01 * math.sqrt(252))
    assert y.iloc[8] == pytest.approx(0.01 * math.sqrt(252))


@pytest.mark.parametrize("bad", [0, -1, 2.5, True])
def test_invalid_horizon_rejected(bad: object) -> None:
    r = _returns_series([0.01] * 5)
    with pytest.raises(ValueError):
        forward_realized_vol(r, bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        label_available_dates(r.index, bad)  # type: ignore[arg-type]


# --------------------------------------------------------------------------------------
# Label availability: a label is known exactly when its window has finished
# --------------------------------------------------------------------------------------

@pytest.mark.parametrize("h", [2, 5, 20])
def test_labels_observable_only_after_horizon_completes(h: int) -> None:
    rng = np.random.default_rng(11)
    n = 60
    idx = pd.bdate_range("2023-01-02", periods=n, name="date")
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.02, n))), index=idx)
    y_full = realized_vol_target(close, h)
    label_dates = label_available_dates(idx, h)
    for T in range(n):
        # Everything a researcher standing at the close of session T could compute:
        y_T = realized_vol_target(close.iloc[: T + 1], h)
        observable = label_dates.iloc[: T + 1] <= idx[T]  # NaT compares False
        for p in range(T + 1):
            if p <= T - h:
                assert observable.iloc[p]
                assert y_T.iloc[p] == y_full.iloc[p]  # identical, not merely close
            else:
                assert not observable.iloc[p]
                assert np.isnan(y_T.iloc[p])


def test_target_rows_unaffected_by_data_after_their_window() -> None:
    rng = np.random.default_rng(5)
    n, h = 80, 5
    idx = pd.bdate_range("2023-01-02", periods=n, name="date")
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.02, n))), index=idx)
    y = realized_vol_target(close, h)
    for t in (10, 40, 70):
        shocked = close.copy()
        cut = t + h  # data after session t+h is outside the label window of every row <= t
        shocked.iloc[cut + 1:] = shocked.iloc[cut + 1:].to_numpy() * rng.uniform(0.3, 3.0, n - cut - 1)
        y_shocked = realized_vol_target(shocked, h)
        pd.testing.assert_series_equal(y.iloc[: t + 1], y_shocked.iloc[: t + 1], check_exact=True)
        # ...but the target IS forward-looking: row t+1 (labelled, since t+1 <= n-1-h for every
        # t used here) sees the shocked return r_{t+h+1} = ln(C_{t+h+1} / C_{t+h}).
        assert t + 1 <= n - 1 - h
        assert y_shocked.iloc[t + 1] != y.iloc[t + 1]
