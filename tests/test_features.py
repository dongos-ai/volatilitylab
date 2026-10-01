"""Tests for src/features/engineering.py.

Hand-checked values are derived in the comments from the formulas in docs/architecture.md §3,
never copied from the implementation. The leakage tests perturb every input strictly after a
cut point and require every feature on rows <= cut to be bit-for-bit unchanged.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.data.errors import InsufficientHistoryError
from src.features.engineering import (
    ALL_FEATURE_SPECS,
    BENCHMARK_FEATURES,
    FEATURE_GROUPS,
    FEATURE_SPECS,
    REGIME_FEATURES,
    REGIME_ONLY_SPECS,
    FeatureSpec,
    build_features,
    build_regime_features,
    feature_documentation_markdown,
    feature_names,
    get_feature_spec,
    modelling_start,
    rolling_drawdown,
)
from src.features.targets import log_returns
from src.features.volatility import ewma_volatility, trailing_realized_vol
from tests.conftest import make_price_frame

# Feature order and lookbacks copied by hand from the contract table (docs/architecture.md §3).
CONTRACT_LOOKBACKS: dict[str, int] = {
    "ret_1d": 1, "ret_1d_lag1": 2, "ret_1d_lag2": 3,
    "mom_5": 5, "mom_10": 10, "mom_20": 20, "mom_60": 60,
    "rv_5": 5, "rv_10": 10, "rv_20": 20, "rv_60": 60,
    "rv_ratio_5_60": 60, "ewma_vol": 20, "downside_vol_20": 20,
    "hl_range_1d": 1, "parkinson_vol_20": 20, "gap_abs_1d": 2,
    "dist_ma_20": 20, "dist_ma_50": 50, "dist_ma_200": 200,
    "ma_slope_20": 25, "ma_slope_50": 60, "efficiency_60": 60,
    "volume_ratio_5_60": 60, "volume_z_20": 20,
    "drawdown_60": 60, "drawdown_252": 252,
    "bench_mom_20": 20, "bench_rv_20": 20, "corr_bench_60": 60,
}
CONTRACT_ORDER = list(CONTRACT_LOOKBACKS)
CONTRACT_BENCHMARK = ["bench_mom_20", "bench_rv_20", "corr_bench_60"]
CONTRACT_GROUPS = {"returns", "momentum", "volatility", "range", "trend", "volume", "drawdown", "benchmark"}
PRICE_COLS = ["open", "high", "low", "close"]


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------

def _close_from_returns(returns: list[float], c0: float = 100.0) -> np.ndarray:
    """Closes C_0..C_n with ln(C_i / C_{i-1}) = returns[i-1]."""
    return c0 * np.exp(np.concatenate([[0.0], np.cumsum(returns)]))


def _frame(close, *, open_=None, high=None, low=None, volume=None, start: str = "2020-01-01") -> pd.DataFrame:
    """Standard price frame from explicit arrays; unspecified columns get harmless defaults."""
    close = np.asarray(close, dtype=float)
    n = close.size
    open_ = close.copy() if open_ is None else np.asarray(open_, dtype=float)
    high = np.maximum(open_, close) * 1.01 if high is None else np.asarray(high, dtype=float)
    low = np.minimum(open_, close) * 0.99 if low is None else np.asarray(low, dtype=float)
    volume = np.full(n, 1e6) if volume is None else np.asarray(volume, dtype=float)
    idx = pd.bdate_range(start, periods=n, name="date")
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume,
         "raw_close": close, "adj_factor": 1.0, "dividends": 0.0, "splits": 0.0},
        index=idx,
    )


def _first_valid_positions(features: pd.DataFrame) -> dict[str, int]:
    out = {}
    for col in features.columns:
        valid = np.flatnonzero(features[col].notna().to_numpy())
        out[col] = int(valid[0]) if valid.size else -1
    return out


def _perturb_after(prices: pd.DataFrame, t: int, seed: int) -> pd.DataFrame:
    """Copy of ``prices`` with every OHLCV value strictly after row ``t`` perturbed.

    Random multiplicative random-walk factors, a crash, a spike, per-column noise, zero-volume
    sessions and a couple of missing closes. Rows ``<= t`` are untouched.
    """
    rng = np.random.default_rng(seed)
    out = prices.copy()
    k = len(prices) - (t + 1)
    if k <= 0:
        return out
    level = np.exp(np.cumsum(rng.normal(0.0, 0.05, k)))
    level[: max(1, k // 5)] *= 1.8   # spike right after the cut
    level[k // 2:] *= 0.4             # crash later on
    for col in PRICE_COLS:
        new = prices[col].to_numpy()[t + 1:] * level * np.exp(rng.normal(0.0, 0.03, k))
        out.iloc[t + 1:, out.columns.get_loc(col)] = new
    vol = prices["volume"].to_numpy()[t + 1:] * rng.lognormal(0.0, 1.5, k)
    vol[::7] = 0.0
    out.iloc[t + 1:, out.columns.get_loc("volume")] = vol
    if k > 10:
        out.iloc[t + 1 + k // 3, out.columns.get_loc("close")] = np.nan
    return out


def _assert_rows_identical(a: pd.DataFrame, b: pd.DataFrame, t: int) -> None:
    pd.testing.assert_frame_equal(a.iloc[: t + 1], b.iloc[: t + 1], check_exact=True, check_freq=False)


def _assert_some_later_row_differs(a: pd.DataFrame, b: pd.DataFrame, t: int) -> None:
    later_a = a.iloc[t + 1:].to_numpy()
    later_b = b.iloc[t + 1:].to_numpy()
    same = (later_a == later_b) | (np.isnan(later_a) & np.isnan(later_b))
    assert not same.all(), "perturbation did not change anything: the leakage test would be vacuous"


def _unchanged_after(a: pd.DataFrame, b: pd.DataFrame, t: int) -> set[str]:
    """Columns whose values on rows > t are identical (NaN == NaN) in ``a`` and ``b``."""
    la, lb = a.iloc[t + 1:], b.iloc[t + 1:]
    same = ((la == lb) | (la.isna() & lb.isna())).all()
    return set(same[same].index)


def _stock_lags_untouched(t: int, n: int) -> set[str]:
    """Lag columns that cannot change when only rows > t are perturbed.

    ``ret_1d_lag{j}`` on row s is r_{s-j} = ln(C_{s-j} / C_{s-j-1}); it involves a perturbed close
    only if s - j > t for some row s <= n - 1, i.e. iff t <= n - 2 - j.
    """
    return {f"ret_1d_lag{j}" for j in (1, 2) if t > n - 2 - j}


# --------------------------------------------------------------------------------------
# (6) specs <-> columns, contract order and metadata
# --------------------------------------------------------------------------------------

def test_feature_specs_keys_equal_build_features_columns(price_frame: pd.DataFrame) -> None:
    bench = make_price_frame(len(price_frame), seed=9)
    with_bench = build_features(price_frame, bench)
    without_bench = build_features(price_frame)
    excluded = build_features(price_frame, bench, include_benchmark=False)
    assert list(with_bench.columns) == list(FEATURE_SPECS)
    expected_no_bench = [c for c in FEATURE_SPECS if c not in BENCHMARK_FEATURES]
    assert list(without_bench.columns) == expected_no_bench
    assert list(excluded.columns) == expected_no_bench
    assert feature_names(True) == list(FEATURE_SPECS)
    assert feature_names(False) == expected_no_bench
    pd.testing.assert_frame_equal(without_bench, excluded, check_exact=True)


def test_feature_order_and_lookbacks_follow_contract_table() -> None:
    assert list(FEATURE_SPECS) == CONTRACT_ORDER
    assert BENCHMARK_FEATURES == CONTRACT_BENCHMARK
    for name, spec in FEATURE_SPECS.items():
        assert isinstance(spec, FeatureSpec)
        assert spec.name == name
        assert spec.lookback == CONTRACT_LOOKBACKS[name], name
        assert spec.group in CONTRACT_GROUPS
        assert spec.formula.strip() and spec.description.strip().endswith(".")
    assert FEATURE_SPECS["corr_bench_60"].group == "benchmark"
    assert REGIME_ONLY_SPECS["log_rv_20"].lookback == 20


def test_feature_groups_partition_the_features() -> None:
    flat = [n for names in FEATURE_GROUPS.values() for n in names]
    assert sorted(flat) == sorted(FEATURE_SPECS)
    assert len(flat) == len(set(flat))
    for group, names in FEATURE_GROUPS.items():
        assert all(FEATURE_SPECS[n].group == group for n in names)
    assert FEATURE_GROUPS["benchmark"] == BENCHMARK_FEATURES


def test_regime_feature_specs_available() -> None:
    assert REGIME_FEATURES == ["log_rv_20", "mom_20", "mom_60", "efficiency_60", "drawdown_252"]
    for name in REGIME_FEATURES:
        assert get_feature_spec(name).name == name
    assert "log_rv_20" not in FEATURE_SPECS  # regime-only, not an ML feature
    assert set(ALL_FEATURE_SPECS) == set(FEATURE_SPECS) | {"log_rv_20"}


def test_feature_documentation_markdown_lists_every_spec() -> None:
    md = feature_documentation_markdown()
    assert md.startswith("# Feature reference")
    for name, spec in ALL_FEATURE_SPECS.items():
        rows = [ln for ln in md.splitlines() if ln.startswith(f"| `{name}` |")]
        assert len(rows) == 1, name
        row = rows[0]
        # 5 cells -> exactly 6 unescaped pipes (formulas/descriptions must not break the table)
        assert row.replace("\\|", "").count("|") == 6, row
        assert f"| {spec.lookback} |" in row
    assert "252" in md and "reindex" in md


def test_first_valid_positions_match_hand_derived_windows(price_frame: pd.DataFrame) -> None:
    # Row 0 has no return (r_0 needs C_{-1}), so a feature needing k returns first exists on
    # row k, and a feature needing k price rows first exists on row k-1.
    expected = {
        "ret_1d": 1, "ret_1d_lag1": 2, "ret_1d_lag2": 3,
        "mom_5": 5, "mom_10": 10, "mom_20": 20, "mom_60": 60,          # C_t and C_{t-k}
        "rv_5": 5, "rv_10": 10, "rv_20": 20, "rv_60": 60,              # returns t-k+1..t
        "rv_ratio_5_60": 60, "ewma_vol": 20, "downside_vol_20": 20,   # EWMA: 20th return
        "hl_range_1d": 0, "parkinson_vol_20": 19, "gap_abs_1d": 1,
        "dist_ma_20": 19, "dist_ma_50": 49, "dist_ma_200": 199,
        "ma_slope_20": 24,   # SMA_20 exists from row 19; needs SMA_20 at t-5 -> t = 24
        "ma_slope_50": 59,   # SMA_50 exists from row 49; needs SMA_50 at t-10 -> t = 59
        "efficiency_60": 60, "volume_ratio_5_60": 59, "volume_z_20": 19,
        "drawdown_60": 59, "drawdown_252": 251,
        "bench_mom_20": 20, "bench_rv_20": 20,
        "corr_bench_60": 48,  # min_periods = 48 complete pairs: returns on rows 1..48
    }
    bench = make_price_frame(len(price_frame), seed=9)
    first = _first_valid_positions(build_features(price_frame, bench))
    assert first == expected
    for name, pos in first.items():
        assert pos <= FEATURE_SPECS[name].lookback  # the documented lookback always suffices


# --------------------------------------------------------------------------------------
# (4) hand-checked values on small constructed data
# --------------------------------------------------------------------------------------

def test_returns_lags_rv5_mom5_hand_checked() -> None:
    r = [0.01, -0.02, 0.03, 0.0, -0.01, 0.02]  # r_1..r_6 ; squares 1e-4,4e-4,9e-4,0,1e-4,4e-4
    f = build_features(_frame(_close_from_returns(r)))
    assert f["ret_1d"].iloc[3] == pytest.approx(0.03, abs=1e-12)
    assert f["ret_1d_lag1"].iloc[3] == pytest.approx(-0.02, abs=1e-12)
    assert f["ret_1d_lag2"].iloc[3] == pytest.approx(0.01, abs=1e-12)
    assert np.isnan(f["ret_1d_lag1"].iloc[1])  # would be r_0
    # rv_5 at row 5: sqrt(252/5 * (1e-4 + 4e-4 + 9e-4 + 0 + 1e-4)) = sqrt(50.4 * 0.0015) = sqrt(0.0756)
    assert f["rv_5"].iloc[5] == pytest.approx(math.sqrt(0.0756), rel=1e-10)
    assert f["rv_5"].iloc[5] == pytest.approx(0.27495454, abs=1e-8)
    # rv_5 at row 6: returns r_2..r_6 -> 50.4 * (4e-4 + 9e-4 + 0 + 1e-4 + 4e-4) = 50.4 * 0.0018 = 0.09072
    assert f["rv_5"].iloc[6] == pytest.approx(math.sqrt(0.09072), rel=1e-10)
    assert np.isnan(f["rv_5"].iloc[4])  # only 4 returns available
    # mom_5 at row 5: 0.01 - 0.02 + 0.03 + 0 - 0.01 = 0.01 ; at row 6: -0.02+0.03+0-0.01+0.02 = 0.02
    assert f["mom_5"].iloc[5] == pytest.approx(0.01, abs=1e-12)
    assert f["mom_5"].iloc[6] == pytest.approx(0.02, abs=1e-12)


def test_mom20_dist_ma20_ma_slope20_hand_checked() -> None:
    close = 100.0 + np.arange(26)  # C_i = 100 + i, i = 0..25
    f = build_features(_frame(close))
    # mom_20 at row 20: ln(C_20 / C_0) = ln(120/100) = ln(1.2) = 0.18232156
    assert f["mom_20"].iloc[20] == pytest.approx(math.log(1.2), rel=1e-12)
    # mom_20 at row 25: ln(125/105) = 0.17435339
    assert f["mom_20"].iloc[25] == pytest.approx(math.log(125 / 105), rel=1e-12)
    assert np.isnan(f["mom_20"].iloc[19])
    # dist_ma_20 at row 19: SMA = mean(100..119) = 109.5 -> 119/109.5 - 1 = 9.5/109.5 = 0.08675799
    assert f["dist_ma_20"].iloc[19] == pytest.approx(9.5 / 109.5, rel=1e-12)
    # dist_ma_20 at row 25: SMA = mean(106..125) = 115.5 -> 9.5/115.5 = 0.08225108
    assert f["dist_ma_20"].iloc[25] == pytest.approx(9.5 / 115.5, rel=1e-12)
    assert np.isnan(f["dist_ma_20"].iloc[18])
    # ma_slope_20 at row 24: SMA_24 = mean(105..124) = 114.5, SMA_19 = 109.5 -> ln(114.5/109.5)
    assert f["ma_slope_20"].iloc[24] == pytest.approx(math.log(114.5 / 109.5), rel=1e-12)
    assert np.isnan(f["ma_slope_20"].iloc[23])


def test_long_window_trend_and_momentum_hand_checked() -> None:
    # Linear closes C_i = 100 + i (i = 0..209). For k consecutive closes ending at row t the
    # mean is C_t - (k-1)/2, so SMA_k(C)_t = 100 + t - (k-1)/2.
    close = 100.0 + np.arange(210)
    f = build_features(_frame(close))
    # mom_10 at row 10: ln(C_10 / C_0) = ln(110/100); mom_60 at row 60: ln(160/100)
    assert f["mom_10"].iloc[10] == pytest.approx(math.log(1.1), rel=1e-12)
    assert np.isnan(f["mom_10"].iloc[9])
    assert f["mom_60"].iloc[60] == pytest.approx(math.log(1.6), rel=1e-12)
    assert np.isnan(f["mom_60"].iloc[59])
    # dist_ma_50 at row 49: SMA = 149 - 24.5 = 124.5 -> 149/124.5 - 1 = 24.5/124.5 = 0.19678715
    assert f["dist_ma_50"].iloc[49] == pytest.approx(24.5 / 124.5, rel=1e-12)
    assert np.isnan(f["dist_ma_50"].iloc[48])
    # dist_ma_200 at row 199: SMA = 299 - 99.5 = 199.5 -> 99.5/199.5 = 0.49874687
    assert f["dist_ma_200"].iloc[199] == pytest.approx(99.5 / 199.5, rel=1e-12)
    # at row 209: SMA = 309 - 99.5 = 209.5 -> 99.5/209.5
    assert f["dist_ma_200"].iloc[209] == pytest.approx(99.5 / 209.5, rel=1e-12)
    assert np.isnan(f["dist_ma_200"].iloc[198])
    # ma_slope_50 at row 59: SMA_50 at 59 = 159 - 24.5 = 134.5, at 49 = 124.5 -> ln(134.5/124.5)
    assert f["ma_slope_50"].iloc[59] == pytest.approx(math.log(134.5 / 124.5), rel=1e-12)
    assert np.isnan(f["ma_slope_50"].iloc[58])
    # a steadily rising price never draws down
    assert (f["drawdown_60"].dropna() == 0.0).all()


def test_bench_mom_20_hand_checked() -> None:
    stock = _frame(np.full(30, 50.0))
    bench = _frame(200.0 + 2.0 * np.arange(30))  # B_i = 200 + 2i
    f = build_features(stock, bench)
    # row 20: ln(B_20 / B_0) = ln(240/200) = ln(1.2); row 29: ln(258/218)
    assert f["bench_mom_20"].iloc[20] == pytest.approx(math.log(1.2), rel=1e-12)
    assert f["bench_mom_20"].iloc[29] == pytest.approx(math.log(258 / 218), rel=1e-12)
    assert np.isnan(f["bench_mom_20"].iloc[19])


def test_drawdown_short_window_hand_checked() -> None:
    idx = pd.bdate_range("2020-01-01", periods=6, name="date")
    close = pd.Series([10.0, 12.0, 9.0, 11.0, 8.0, 13.0], index=idx)
    dd = rolling_drawdown(close, 3)
    assert dd.iloc[:2].isna().all()
    assert dd.iloc[2] == pytest.approx(9 / 12 - 1)    # window 10,12,9  -> -0.25
    assert dd.iloc[3] == pytest.approx(11 / 12 - 1)   # window 12,9,11  -> -1/12
    assert dd.iloc[4] == pytest.approx(8 / 11 - 1)    # window 9,11,8   -> -3/11 (12 has left)
    assert dd.iloc[5] == 0.0                          # new high 13


def test_drawdown_60_and_252_window_edges() -> None:
    close = np.full(300, 100.0)
    close[30] = 150.0   # peak on row 30
    close[69] = 120.0   # second, lower peak on row 69
    f = build_features(_frame(close))
    dd = f["drawdown_60"]
    assert np.isnan(dd.iloc[58])
    assert dd.iloc[59] == pytest.approx(100 / 150 - 1)   # window 0..59 contains 150
    assert dd.iloc[69] == pytest.approx(120 / 150 - 1)   # -0.2
    assert dd.iloc[89] == pytest.approx(100 / 150 - 1)   # window 30..89 still contains row 30
    assert dd.iloc[90] == pytest.approx(100 / 120 - 1)   # window 31..90: row 30 dropped, 120 remains
    assert dd.iloc[128] == pytest.approx(100 / 120 - 1)  # window 69..128 contains row 69
    assert dd.iloc[129] == 0.0                           # window 70..129 all 100
    dd252 = f["drawdown_252"]
    assert np.isnan(dd252.iloc[250])
    assert dd252.iloc[251] == pytest.approx(100 / 150 - 1)  # window 0..251
    assert dd252.iloc[281] == pytest.approx(100 / 150 - 1)  # window 30..281
    assert dd252.iloc[282] == pytest.approx(100 / 120 - 1)  # window 31..282
    assert (f["drawdown_60"].dropna() <= 0).all()


def test_efficiency_60_hand_checked() -> None:
    # r_1..r_40 = +0.01, r_41..r_60 = -0.01, r_61 = -0.01
    r = [0.01] * 40 + [-0.01] * 20 + [-0.01]
    f = build_features(_frame(_close_from_returns(r)))
    eff = f["efficiency_60"]
    assert np.isnan(eff.iloc[59])
    # row 60: |0.40 - 0.20| / 0.60 = 1/3
    assert eff.iloc[60] == pytest.approx(1 / 3, rel=1e-9)
    # row 61: window r_2..r_61 = 39 up, 21 down -> |0.39 - 0.21| / 0.60 = 0.3
    assert eff.iloc[61] == pytest.approx(0.3, rel=1e-9)


def test_volume_z_20_hand_checked_including_zero_volume() -> None:
    # Volumes chosen so that x = ln(1 + V) = 1, 2, ..., 20 on rows 0..19, and V = 0 (x = 0) on row 20.
    x = np.arange(1, 21, dtype=float)
    volume = np.concatenate([np.expm1(x), [0.0]])
    f = build_features(_frame(np.full(21, 100.0), volume=volume))
    z = f["volume_z_20"]
    assert np.isnan(z.iloc[18])
    # row 19: mean(1..20) = 10.5; sum of squared deviations = 20*(20^2-1)/12 = 665;
    # sample variance 665/19 = 35 -> z = (20 - 10.5)/sqrt(35) = 1.60579308
    assert z.iloc[19] == pytest.approx(9.5 / math.sqrt(35), rel=1e-9)
    # row 20: window x = 2..20 and 0. sum = 209, mean = 10.45; sum of squares = 2870 - 1 = 2869;
    # SS = 2869 - 20*10.45^2 = 2869 - 2184.05 = 684.95; var = 684.95/19 = 36.05
    # z = (0 - 10.45)/sqrt(36.05) = -1.74045843 (finite despite zero volume)
    assert z.iloc[20] == pytest.approx(-10.45 / math.sqrt(36.05), rel=1e-9)


def test_volume_ratio_5_60_hand_checked() -> None:
    volume = np.array([1000.0] * 55 + [2000.0] * 5)
    f = build_features(_frame(np.full(60, 100.0), volume=volume))
    # row 59: mean_5 = 2000, mean_60 = (55*1000 + 5*2000)/60 = 65000/60 -> ln(2000*60/65000) = ln(24/13)
    assert f["volume_ratio_5_60"].iloc[59] == pytest.approx(math.log(24 / 13), rel=1e-12)
    assert np.isnan(f["volume_ratio_5_60"].iloc[58])


def test_downside_vol_20_hand_checked() -> None:
    r = [0.02, -0.01] * 10  # r_1..r_20: ten gains (count as 0) and ten losses of -0.01
    f = build_features(_frame(_close_from_returns(r)))
    # sqrt(252/20 * 10 * 0.0001) = sqrt(12.6 * 0.001) = sqrt(0.0126) = 0.11224972
    assert f["downside_vol_20"].iloc[20] == pytest.approx(math.sqrt(0.0126), rel=1e-9)
    assert np.isnan(f["downside_vol_20"].iloc[19])
    # the full RMS vol is larger: sqrt(12.6 * (10*0.0004 + 10*0.0001)) = sqrt(0.063)
    assert f["rv_20"].iloc[20] == pytest.approx(math.sqrt(0.063), rel=1e-9)


def test_parkinson_hl_range_gap_hand_checked() -> None:
    n = 21
    close = np.full(n, 100.0)
    open_ = np.full(n, 100.0)
    open_[5] = 100.0 * math.exp(-0.03)   # gap down 3% (log) from C_4 = 100
    open_[6] = 100.0 * math.exp(0.02)    # gap up 2% (log) from C_5 = 100
    log_range = np.full(n, 0.02)
    log_range[20] = 0.05
    high = 100.0 * np.exp(log_range / 2)
    low = 100.0 * np.exp(-log_range / 2)
    f = build_features(_frame(close, open_=open_, high=high, low=low))
    assert f["hl_range_1d"].iloc[0] == pytest.approx(0.02, rel=1e-12)
    assert f["hl_range_1d"].iloc[20] == pytest.approx(0.05, rel=1e-12)
    assert np.isnan(f["gap_abs_1d"].iloc[0])
    assert f["gap_abs_1d"].iloc[5] == pytest.approx(0.03, rel=1e-12)
    assert f["gap_abs_1d"].iloc[6] == pytest.approx(0.02, rel=1e-12)
    assert f["gap_abs_1d"].iloc[7] == pytest.approx(0.0, abs=1e-15)
    # row 19: 20 ranges of 0.02 -> sum of squares 20 * 0.0004 = 0.008;
    # 252 / (4 ln2 * 20) * 0.008 = 0.1008 / (4 ln 2) = 0.03635591 -> sqrt = 0.19067227
    assert np.isnan(f["parkinson_vol_20"].iloc[18])
    assert f["parkinson_vol_20"].iloc[19] == pytest.approx(math.sqrt(0.1008 / (4 * math.log(2))), rel=1e-10)
    assert f["parkinson_vol_20"].iloc[19] == pytest.approx(0.19067227, abs=1e-8)
    # row 20: window rows 1..20 -> 19 * 0.0004 + 0.05^2 = 0.0076 + 0.0025 = 0.0101
    assert f["parkinson_vol_20"].iloc[20] == pytest.approx(
        math.sqrt(252 / (4 * math.log(2) * 20) * 0.0101), rel=1e-10)


def test_ewma_vol_hand_checked_and_identical_to_baseline_estimator() -> None:
    r = [0.01, -0.01] * 10 + [0.05]  # r_1..r_20 have |r| = 0.01, r_21 = 0.05
    close = _close_from_returns(r)
    f = build_features(_frame(close))
    ew = f["ewma_vol"]
    assert np.isnan(ew.iloc[19])
    # row 20: s2 = mean of the first 20 squared returns = 1e-4 -> sqrt(252e-4) = 0.15874508
    assert ew.iloc[20] == pytest.approx(math.sqrt(252 * 1e-4), rel=1e-9)
    # row 21: s2 = 0.94 * 1e-4 + 0.06 * 0.05^2 = 0.000094 + 0.00015 = 0.000244
    #         vol = sqrt(252 * 0.000244) = sqrt(0.061488) = 0.24796774
    assert ew.iloc[21] == pytest.approx(math.sqrt(0.061488), rel=1e-9)
    # rv_ratio_5_60 is NaN here (needs 60 returns); rv_20 uses the canonical estimator
    rets = log_returns(pd.Series(close, index=f.index))
    pd.testing.assert_series_equal(ew, ewma_volatility(rets, 0.94, 20), check_names=False, check_exact=True)


def test_volatility_features_use_canonical_estimators(price_frame: pd.DataFrame) -> None:
    f = build_features(price_frame)
    r = log_returns(price_frame["close"])
    for k in (5, 10, 20, 60):
        pd.testing.assert_series_equal(f[f"rv_{k}"], trailing_realized_vol(r, k),
                                       check_names=False, check_exact=True, check_freq=False)
    pd.testing.assert_series_equal(f["ewma_vol"], ewma_volatility(r, 0.94, 20),
                                   check_names=False, check_exact=True, check_freq=False)
    ratio = np.log(f["rv_5"] / f["rv_60"])
    np.testing.assert_allclose(f["rv_ratio_5_60"], ratio, rtol=1e-14, equal_nan=True)


def test_constant_returns_give_zero_rv_ratio() -> None:
    r = [0.01, -0.01] * 31  # |r| constant -> rv_5 == rv_60 -> ln(1) = 0
    f = build_features(_frame(_close_from_returns(r)))
    assert np.isnan(f["rv_ratio_5_60"].iloc[59])
    assert f["rv_ratio_5_60"].iloc[60] == pytest.approx(0.0, abs=1e-12)


# --------------------------------------------------------------------------------------
# infinities, zero volume, validation
# --------------------------------------------------------------------------------------

def test_infinities_become_nan_and_zero_volume_is_finite() -> None:
    n = 80
    close = np.full(n, 100.0)              # zero returns -> rv_5 = rv_60 = 0 -> ln(0/0) invalid
    volume = np.zeros(n)                   # all-zero volume -> ln(0/0) and constant ln1p(V)
    volume[70:] = 500.0
    f = build_features(_frame(close, volume=volume))
    values = f.to_numpy()
    assert not np.isinf(values).any()
    assert f["rv_ratio_5_60"].iloc[60:].isna().all()
    assert f["volume_ratio_5_60"].iloc[59:70].isna().all()        # 0 / 0
    assert np.isfinite(f["volume_ratio_5_60"].iloc[70])            # mean_5 > 0, mean_60 > 0
    assert f["volume_z_20"].iloc[19:70].isna().all()              # zero dispersion -> NaN, not inf
    assert np.isfinite(f["volume_z_20"].iloc[70])                  # ln1p(0) = 0 is finite
    # mean_5 = 0 but mean_60 > 0 -> ln(0) = -inf must be stored as NaN
    volume2 = np.full(n, 1000.0)
    volume2[75:] = 0.0
    f2 = build_features(_frame(close, volume=volume2))
    assert np.isnan(f2["volume_ratio_5_60"].iloc[79])
    assert not np.isinf(f2.to_numpy()).any()


def test_bounded_features_stay_in_range(price_frame: pd.DataFrame) -> None:
    f = build_features(price_frame, make_price_frame(len(price_frame), seed=9))
    eff = f["efficiency_60"].dropna()
    assert ((eff >= 0) & (eff <= 1)).all()
    corr = f["corr_bench_60"].dropna()
    assert ((corr >= -1) & (corr <= 1)).all()
    for col in ("drawdown_60", "drawdown_252"):
        assert (f[col].dropna() <= 0).all()
    for col in ("rv_5", "rv_10", "rv_20", "rv_60", "ewma_vol", "downside_vol_20", "parkinson_vol_20",
                "gap_abs_1d"):
        assert (f[col].dropna() >= 0).all()


def test_volume_zscore_constant_window_is_nan_not_inf() -> None:
    from src.features.engineering import volume_zscore

    idx = pd.bdate_range("2020-01-01", periods=25, name="date")
    z = volume_zscore(pd.Series(123456.0, index=idx), 20)
    assert z.isna().all()
    assert not np.isinf(z.to_numpy()).any()


def test_timezone_mismatch_with_benchmark_rejected(price_frame: pd.DataFrame) -> None:
    bench = price_frame.copy()
    bench.index = bench.index.tz_localize("America/New_York")
    with pytest.raises(ValueError, match="tz"):
        build_features(price_frame, bench)
    # two different timezones: midnight New York and midnight UTC are different instants, so a
    # reindex would silently match nothing
    stock = price_frame.copy()
    stock.index = stock.index.tz_localize("UTC")
    with pytest.raises(ValueError, match="tz"):
        build_features(stock, bench)
    # the same timezone on both sides is accepted and aligns
    tz_bench = make_price_frame(len(price_frame), seed=9)
    tz_bench.index = tz_bench.index.tz_localize("America/New_York")
    assert build_features(bench, tz_bench)["corr_bench_60"].iloc[48:].notna().all()


def test_corr_bench_is_nan_when_a_return_series_is_constant() -> None:
    # Closes doubling every session give r_t = ln(2) exactly on every row, i.e. zero variance.
    # Pearson correlation is then 0/0: undefined, so NaN, never a "perfect" +/-1.
    n = 80
    stock = _frame(100.0 * 2.0 ** np.arange(n))
    assert log_returns(stock["close"]).iloc[1:].nunique() == 1
    bench = make_price_frame(n, seed=3, start="2020-01-01")
    f = build_features(stock, bench)
    assert f["corr_bench_60"].isna().all()
    # constant benchmark (zero returns) is undefined as well
    g = build_features(make_price_frame(n, seed=4, start="2020-01-01"), _frame(np.full(n, 10.0)))
    assert g["corr_bench_60"].isna().all()
    assert not np.isinf(f.to_numpy()).any() and not np.isinf(g.to_numpy()).any()


def test_stale_windows_after_outliers_give_nan_not_spurious_zero() -> None:
    # Large moves earlier in the history leave a tiny residual in pandas' online rolling
    # variance, so an exactly constant window can come out with a std of ~1e-8 to 1e-7 and a
    # z-score or correlation of exactly 0 instead of "undefined". Both must be NaN.
    n = 220
    # seed 1: pandas' raw rolling corr returns -0.0/0.0 on the stale windows (about half of the
    # seeds tried do), so this test fails if the exact constancy check is removed
    rng = np.random.default_rng(1)
    r = rng.normal(0.0, 0.01, n - 1)
    r[49] = 2.5                   # r_50: +2.5 log-return jump (flagged by quality, not removed)
    r[69] = -2.4                  # r_70
    close = _close_from_returns(list(r))
    close[100:161] = close[99]    # stale closes on rows 99..160 -> r_100 .. r_160 are exactly 0
    # separate stream, seed 3: without the exact constancy check the old code returns z = 0.0
    # on every constant window below
    volume = np.random.default_rng(3).lognormal(15.0, 2.0, n)
    volume[140] = 1e13            # volume spike and a zero-volume day
    volume[148] = 0.0
    volume[150:200] = 5e6         # identical volume on rows 150..199
    stock = _frame(close, volume=volume)
    bench = make_price_frame(n, seed=3, start="2020-01-01")
    f = build_features(stock, bench)
    corr = f["corr_bench_60"]
    # corr window rows t-59..t is all-zero stock returns iff t-59 >= 100, i.e. t in {159, 160}
    assert corr.iloc[159:161].isna().all()
    assert np.isfinite(corr.iloc[158]) and np.isfinite(corr.iloc[161])  # windows include r_99 / r_161
    # volume_z_20 window rows t-19..t is constant iff 150 <= t-19 and t <= 199, i.e. t in 169..199
    z = f["volume_z_20"]
    assert z.iloc[169:200].isna().all()
    assert np.isfinite(z.iloc[168]) and np.isfinite(z.iloc[200])
    # the stale run is also visible in the volatility features, exactly zero (not a tiny residual)
    assert (f["rv_20"].iloc[119:161] == 0.0).all()   # windows t-19..t inside rows 100..160


def test_rolling_correlation_numerical_breakdown_is_nan_not_clipped() -> None:
    from src.features.engineering import CORR_OVERSHOOT_TOL, rolling_correlation

    # Badly scaled inputs (a 1e10 offset, 1e-6 variation, a block of huge values that later
    # leaves the window) make pandas' online moment updates cancel catastrophically, so the raw
    # rolling correlation can be far outside [-1, 1]. Such values are not correlations and must
    # become NaN; clipping them would report a fabricated "perfect" correlation.
    n = 400
    idx = pd.bdate_range("2020-01-01", periods=n, name="date")
    rng = np.random.default_rng(4)  # breakdown occurs for many seeds; 4 gives 78 broken rows
    base = rng.normal(0.0, 1.0, n)
    x = pd.Series(1e10 + 1e-6 * base, index=idx)
    y = pd.Series(1e10 + 1e-6 * (base + 1e-3 * rng.normal(0.0, 1.0, n)), index=idx)
    x.iloc[100:120] = 5e11
    y.iloc[100:120] = 5e11
    raw = x.rolling(60, min_periods=48).corr(y)
    got = rolling_correlation(x, y)
    broken = np.isinf(raw) | (raw.abs() > 1.0 + CORR_OVERSHOOT_TOL)
    assert broken.sum() > 0  # the scenario really exercises the breakdown branch
    assert got[broken].isna().all()
    ok = raw.notna() & ~broken
    np.testing.assert_array_equal(got[ok].to_numpy(), raw[ok].clip(-1.0, 1.0).to_numpy())
    assert ((got.dropna() >= -1.0) & (got.dropna() <= 1.0)).all()


def test_rescaling_past_prices_leaves_earlier_features_unchanged(price_frame: pd.DataFrame) -> None:
    # The docs claim: a later dividend adjustment rescales every price before the ex-date by one
    # factor, which leaves feature values on those rows essentially unchanged (all price
    # features are ratios; volume is untouched by dividend adjustment).
    t = 400
    rescaled = price_frame.copy()
    for col in PRICE_COLS:
        rescaled.iloc[: t + 1, rescaled.columns.get_loc(col)] = price_frame[col].to_numpy()[: t + 1] * 0.97
    a = build_features(price_frame).iloc[: t + 1]
    b = build_features(rescaled).iloc[: t + 1]
    np.testing.assert_allclose(b.to_numpy(), a.to_numpy(), rtol=1e-9, atol=1e-12, equal_nan=True)
    # row t+1 straddles the adjustment (unadjusted C_{t+1} over adjusted C_t), so it does change
    assert build_features(rescaled)["ret_1d"].iloc[t + 1] == pytest.approx(
        build_features(price_frame)["ret_1d"].iloc[t + 1] - math.log(0.97), rel=1e-9)


def test_build_features_does_not_mutate_inputs(price_frame: pd.DataFrame) -> None:
    bench = make_price_frame(len(price_frame), seed=9)
    p0, b0 = price_frame.copy(deep=True), bench.copy(deep=True)
    build_features(price_frame, bench)
    build_regime_features(price_frame)
    pd.testing.assert_frame_equal(price_frame, p0, check_exact=True)
    pd.testing.assert_frame_equal(bench, b0, check_exact=True)


def test_output_index_and_dtypes(price_frame: pd.DataFrame) -> None:
    f = build_features(price_frame)
    assert f.index.equals(price_frame.index)
    assert f.index.name == "date"
    assert all(dt == np.float64 for dt in f.dtypes)


def test_invalid_price_frames_rejected(price_frame: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="sorted"):
        build_features(price_frame.iloc[::-1])
    with pytest.raises(ValueError, match="duplicate"):
        build_features(pd.concat([price_frame.iloc[:5], price_frame.iloc[4:10]]))
    with pytest.raises(ValueError, match="missing required columns"):
        build_features(price_frame.drop(columns=["volume"]))
    dup_bench = pd.concat([price_frame.iloc[:5], price_frame.iloc[4:]])
    with pytest.raises(ValueError, match="duplicate"):
        build_features(price_frame, dup_bench)


# --------------------------------------------------------------------------------------
# (3) KEY LEAKAGE TESTS
# --------------------------------------------------------------------------------------

CUTS = [0, 1, 19, 20, 47, 48, 59, 60, 199, 250, 251, 252, 300, 480, 598]


@pytest.mark.parametrize("t", CUTS)
def test_features_on_rows_up_to_t_ignore_all_later_price_data(t: int) -> None:
    n = 600
    prices = make_price_frame(n, seed=21)
    bench = make_price_frame(n, seed=22)
    shocked = _perturb_after(prices, t, seed=1000 + t)
    for b in (None, bench):
        base = build_features(prices, b)
        pert = build_features(shocked, b)
        _assert_rows_identical(base, pert, t)
        # Non-vacuity, column by column: every feature that reads stock data after t must
        # actually move, otherwise "rows <= t unchanged" would prove nothing for that column.
        # bench_mom_20 / bench_rv_20 read only the (unperturbed) benchmark and must not move at
        # all; corr_bench_60 also reads the stock's returns and must move.
        bench_only = {"bench_mom_20", "bench_rv_20"}
        expected_same = _stock_lags_untouched(t, n) | (bench_only if b is not None else set())
        assert _unchanged_after(base, pert, t) == expected_same
    base_reg = build_regime_features(prices)
    pert_reg = build_regime_features(shocked)
    _assert_rows_identical(base_reg, pert_reg, t)
    assert _unchanged_after(base_reg, pert_reg, t) == set()  # every regime feature moves after t


@pytest.mark.parametrize("t", CUTS)
def test_features_on_rows_up_to_t_ignore_later_benchmark_data(t: int) -> None:
    prices = make_price_frame(600, seed=31)
    bench = make_price_frame(600, seed=32)
    base = build_features(prices, bench)
    # perturb benchmark values after t
    shocked_bench = _perturb_after(bench, t, seed=2000 + t)
    pert = build_features(prices, shocked_bench)
    _assert_rows_identical(base, pert, t)
    # every benchmark feature moves after t; no stock feature ever depends on the benchmark
    assert _unchanged_after(base, pert, t) == set(feature_names(include_benchmark=False))
    stock_cols = feature_names(include_benchmark=False)
    pd.testing.assert_frame_equal(base[stock_cols], pert[stock_cols], check_exact=True)
    # stock and benchmark perturbed together (independent shocks)
    both = build_features(_perturb_after(prices, t, seed=3000 + t), shocked_bench)
    _assert_rows_identical(base, both, t)
    assert _unchanged_after(base, both, t) == _stock_lags_untouched(t, len(prices))
    # delete benchmark sessions after t and append benchmark rows beyond the stock's last date
    later = bench.index[t + 1:]
    reshaped = bench.drop(later[::3]) if len(later) else bench
    extra_idx = pd.bdate_range(bench.index[-1] + pd.offsets.BDay(1), periods=10, name="date")
    extra = pd.DataFrame(np.tile(bench.iloc[[-1]].to_numpy() * 3.0, (10, 1)), index=extra_idx,
                         columns=bench.columns)
    reshaped = pd.concat([reshaped, extra])
    _assert_rows_identical(base, build_features(prices, reshaped), t)


@pytest.mark.parametrize("t", [30, 100, 251, 252, 400, 599])
def test_truncated_history_gives_identical_features(t: int) -> None:
    # What a researcher could compute at the close of session t equals the full-history table.
    prices = make_price_frame(600, seed=41)
    bench = make_price_frame(600, seed=42)
    full = build_features(prices, bench)
    _assert_rows_identical(full, build_features(prices.iloc[: t + 1], bench.iloc[: t + 1]), t)
    _assert_rows_identical(full, build_features(prices.iloc[: t + 1], bench), t)
    _assert_rows_identical(build_regime_features(prices), build_regime_features(prices.iloc[: t + 1]), t)


# --------------------------------------------------------------------------------------
# (5) benchmark alignment: no filling, min_periods 48
# --------------------------------------------------------------------------------------

def test_missing_benchmark_sessions_stay_nan() -> None:
    prices = make_price_frame(300, seed=1)
    bench = make_price_frame(300, seed=2)
    m = 150
    full = build_features(prices, bench)
    f = build_features(prices, bench.drop(bench.index[m]))
    # bench_mom_20 = ln(B_t / B_{t-20}) is NaN exactly when B_t or B_{t-20} is missing:
    # rows 0..19 (warm-up), row 150 (B_150) and row 170 (B_{170-20} = B_150). No filling.
    assert set(np.flatnonzero(f["bench_mom_20"].isna().to_numpy())) == set(range(20)) | {150, 170}
    # rb_150 = ln(B_150/B_149) and rb_151 = ln(B_151/B_150) are missing; every 20-return window
    # t-19..t containing 150 or 151 is incomplete -> rows 150..170 NaN; row 171 (window 152..171) valid.
    assert set(np.flatnonzero(f["bench_rv_20"].isna().to_numpy())) == set(range(20)) | set(range(150, 171))
    # rows whose windows do not touch the missing session equal the complete-benchmark values
    ok = [p for p in range(20, 300) if p not in (150, 170)]
    np.testing.assert_allclose(f["bench_mom_20"].iloc[ok], full["bench_mom_20"].iloc[ok], rtol=1e-12)
    ok = [p for p in range(20, 300) if not 150 <= p <= 170]
    np.testing.assert_allclose(f["bench_rv_20"].iloc[ok], full["bench_rv_20"].iloc[ok], rtol=1e-10)
    # correlation: at most 2 of 60 pairs are missing (>= 58 >= 48 remain), so it never goes NaN,
    # and at row 160 it equals the Pearson correlation of the 58 complete pairs in rows 101..160.
    assert f["corr_bench_60"].iloc[48:].notna().all()
    r = log_returns(prices["close"]).to_numpy()
    rb = log_returns(bench["close"].drop(bench.index[m]).reindex(prices.index)).to_numpy()
    window = slice(101, 161)
    pairs = np.isfinite(r[window]) & np.isfinite(rb[window])
    assert pairs.sum() == 58
    expected = np.corrcoef(r[window][pairs], rb[window][pairs])[0, 1]
    assert f["corr_bench_60"].iloc[160] == pytest.approx(expected, rel=1e-9)
    # stock features are untouched by benchmark gaps
    stock_cols = [c for c in f.columns if c not in BENCHMARK_FEATURES]
    pd.testing.assert_frame_equal(f[stock_cols], full[stock_cols], check_exact=True)


@pytest.mark.parametrize(("n_missing_closes", "expect_nan"), [(11, False), (12, True)])
def test_corr_bench_min_periods_48(n_missing_closes: int, expect_nan: bool) -> None:
    prices = make_price_frame(200, seed=5)
    bench = make_price_frame(200, seed=6)
    drop = bench.index[100: 100 + n_missing_closes]
    f = build_features(prices, bench.drop(drop))
    # k consecutive missing closes (rows 100..99+k) remove k+1 benchmark returns (rows 100..100+k).
    # Row 150's window is rows 91..150 (60 pairs): 11 missing closes -> 12 missing returns -> 48
    # pairs (valid); 12 missing closes -> 13 missing returns -> 47 pairs (NaN).
    assert np.isnan(f["corr_bench_60"].iloc[150]) == expect_nan
    # row 165's window 106..165 loses at most 7 returns -> always valid
    assert np.isfinite(f["corr_bench_60"].iloc[165])


def test_corr_bench_matches_pearson_and_sign(price_frame: pd.DataFrame) -> None:
    f_same = build_features(price_frame, price_frame)
    assert f_same["corr_bench_60"].iloc[48:].to_numpy() == pytest.approx(1.0, abs=1e-9)
    np.testing.assert_allclose(f_same["bench_rv_20"], f_same["rv_20"], rtol=1e-12, equal_nan=True)
    np.testing.assert_allclose(f_same["bench_mom_20"], f_same["mom_20"], rtol=1e-12, equal_nan=True)
    inverse = price_frame.copy()
    inverse["close"] = 1e4 / price_frame["close"]  # r_bench = -r_stock
    f_inv = build_features(price_frame, inverse)
    assert f_inv["corr_bench_60"].iloc[48:].to_numpy() == pytest.approx(-1.0, abs=1e-9)
    bench = make_price_frame(len(price_frame), seed=77)
    f = build_features(price_frame, bench)
    r = log_returns(price_frame["close"]).to_numpy()
    rb = log_returns(bench["close"]).to_numpy()
    t = 400
    expected = np.corrcoef(r[t - 59: t + 1], rb[t - 59: t + 1])[0, 1]
    assert f["corr_bench_60"].iloc[t] == pytest.approx(expected, rel=1e-9)


def test_benchmark_returns_span_the_stock_sessions() -> None:
    # The benchmark trades on a session (row 10 of its calendar) that the stock does not have.
    bench_idx = pd.bdate_range("2021-01-04", periods=30, name="date")
    b_close = np.full(30, 100.0)
    b_close[10] = 110.0
    b_close[11] = 99.0
    bench = _frame(b_close, start="2021-01-04")
    stock = _frame(np.full(30, 50.0), start="2021-01-04").drop(bench_idx[10])
    f = build_features(stock, bench)
    # On the stock's calendar the benchmark closes are 100 (..row 9), 99 (row 10 = bench day 11),
    # 100 afterwards: returns ln(99/100) on stock row 10 and ln(100/99) on stock row 11, all others 0.
    # (Computing returns on the benchmark calendar first would give ln(99/110) instead.)
    # bench_rv_20 on stock row 28 (window 9..28): sqrt(252/20 * 2 * ln(100/99)^2) = 0.05045202
    expected = math.sqrt(252 / 20 * 2 * math.log(100 / 99) ** 2)
    assert f["bench_rv_20"].iloc[28] == pytest.approx(expected, rel=1e-10)
    assert not f["bench_mom_20"].isna().iloc[20:].any()


def test_benchmark_index_resolution_mismatch_still_aligns(price_frame: pd.DataFrame) -> None:
    bench = make_price_frame(len(price_frame), seed=9)
    ref = build_features(price_frame, bench)
    p_s = price_frame.copy()
    p_s.index = p_s.index.as_unit("s")
    b_us = bench.copy()
    b_us.index = b_us.index.as_unit("us")
    got = build_features(p_s, b_us)
    np.testing.assert_array_equal(got.to_numpy(), ref.to_numpy())
    assert got[BENCHMARK_FEATURES].iloc[60:].notna().all().all()


# --------------------------------------------------------------------------------------
# (7) modelling_start and completeness on clean data; regime features
# --------------------------------------------------------------------------------------

def test_no_nans_after_modelling_start_on_clean_data(price_frame: pd.DataFrame) -> None:
    bench = make_price_frame(len(price_frame), seed=9)
    for b in (None, bench):
        f = build_features(price_frame, b)
        start = modelling_start(f, warmup=252)
        assert start == 252
        assert not f.iloc[start:].isna().any().any()
    # the longest window (drawdown_252: rows t-251..t) completes on row 251
    assert modelling_start(build_features(price_frame), warmup=0) == 251
    assert modelling_start(build_features(price_frame), warmup=400) == 400


def test_modelling_start_ignores_benchmark_gaps_but_not_stock_gaps(price_frame: pd.DataFrame) -> None:
    bench = make_price_frame(len(price_frame), seed=9)
    f = build_features(price_frame, bench)
    f.iloc[252, f.columns.get_loc("corr_bench_60")] = np.nan
    assert modelling_start(f, 252) == 252
    f.iloc[252, f.columns.get_loc("volume_z_20")] = np.nan
    assert modelling_start(f, 252) == 253


def test_modelling_start_insufficient_history() -> None:
    f = build_features(make_price_frame(200, seed=3))  # drawdown_252 can never be complete
    # the message states have vs need: 252 closes for drawdown_252 (rows 0..251)
    with pytest.raises(InsufficientHistoryError,
                       match=r"have 200 sessions from 2015-01-02, need at least 252"):
        modelling_start(f, 0)
    # warm-up 300 needs rows 0..300 = 301 sessions
    with pytest.raises(InsufficientHistoryError, match=r"have 260 sessions.*need at least 301"):
        modelling_start(build_features(make_price_frame(260, seed=3)), 300)
    # exactly 252 sessions is enough for warm-up 0 (the boundary), 251 is not
    assert modelling_start(build_features(make_price_frame(252, seed=3)), 0) == 251
    with pytest.raises(InsufficientHistoryError):
        modelling_start(build_features(make_price_frame(251, seed=3)), 0)
    with pytest.raises(ValueError):
        modelling_start(f, -1)


def test_modelling_start_names_features_that_are_never_complete() -> None:
    prices = make_price_frame(600, seed=3)
    prices["volume"] = 0.0  # ln(0/0) and zero dispersion: both volume features always NaN
    with pytest.raises(InsufficientHistoryError, match="volume_ratio_5_60, volume_z_20") as exc:
        modelling_start(build_features(prices), 252)
    assert "Have 600 sessions" in str(exc.value)


def test_regime_features_match_feature_table(price_frame: pd.DataFrame) -> None:
    reg = build_regime_features(price_frame)
    f = build_features(price_frame)
    assert list(reg.columns) == REGIME_FEATURES
    assert reg.index.equals(price_frame.index)
    for col in ("mom_20", "mom_60", "efficiency_60", "drawdown_252"):
        pd.testing.assert_series_equal(reg[col], f[col], check_exact=True)
    np.testing.assert_array_equal(reg["log_rv_20"].to_numpy(), np.log(f["rv_20"].to_numpy()))
    assert not reg.iloc[251:].isna().any().any()
