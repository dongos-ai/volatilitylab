"""Tests for ``src.backtesting.risk``: every expected value is derived by hand in comments."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.backtesting.engine import BacktestResult, CostModel, run_backtest
from src.backtesting.risk import (
    METRIC_KEYS,
    Metric,
    annual_returns,
    cagr,
    compute_metrics,
    drawdown_series,
    format_count,
    format_currency,
    format_level,
    format_multiple,
    format_pct,
    format_ratio,
    historical_var_es,
    max_drawdown,
    metrics_frame,
    sharpe_ratio,
    sortino_ratio,
)

TOL = 1e-9


def _result_from_returns(returns: list[float] | np.ndarray, capital: float = 100.0,
                         exposure: float = 1.0) -> BacktestResult:
    """A minimal BacktestResult whose equity follows the given daily returns (no trades/costs)."""
    r = np.asarray(returns, dtype=float)
    equity = capital * np.concatenate([[1.0], np.cumprod(1.0 + r)])
    idx = pd.bdate_range("2021-01-04", periods=equity.size, name="date")
    daily = pd.DataFrame(
        {
            "equity": equity,
            "daily_return": np.concatenate([[np.nan], r]),
            "cost": 0.0,
            "turnover": 0.0,
            "weight": exposure,
            "exposure": exposure,
        },
        index=idx,
    )
    trades = pd.DataFrame(columns=["date", "action", "fill", "price", "shares", "notional", "cost",
                                   "weight_before", "weight_after", "target_weight", "equity_after"])
    return BacktestResult(name="test", daily=daily, trades=trades, initial_capital=capital, cost_rate=0.0)


# ------------------------------------------------------------------------ drawdown / CAGR
def test_drawdown_of_hand_series():
    # running max: 100, 120, 120, 120 -> drawdown 0, 0, 90/120-1 = -0.25, 110/120-1 = -1/12
    eq = pd.Series([100.0, 120.0, 90.0, 110.0])
    np.testing.assert_allclose(drawdown_series(eq), [0.0, 0.0, -0.25, -1 / 12], atol=1e-15)
    assert max_drawdown(eq) == pytest.approx(-0.25, abs=1e-15)


def test_max_drawdown_is_zero_for_a_rising_curve():
    assert max_drawdown(pd.Series([100.0, 101.0, 105.0, 105.0, 200.0])) == 0.0


def test_cagr_over_exactly_one_two_and_half_years():
    rng = np.random.default_rng(0)
    # 252 returns = exactly one year: 100 -> 121 is +21% per year regardless of the path
    path = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 253)))
    path = path / path[0] * 100
    path[-1] = 121.0
    assert cagr(pd.Series(path)) == pytest.approx(0.21, abs=1e-12)
    # 504 returns = two years: 1.21 ** (1/2) - 1 = 0.10
    two = np.linspace(100, 121, 505)
    assert cagr(pd.Series(two)) == pytest.approx(0.10, abs=1e-12)
    # 126 returns = half a year: 1.10 ** 2 - 1 = 0.21
    half = np.linspace(100, 110, 127)
    assert cagr(pd.Series(half)) == pytest.approx(0.21, abs=1e-12)
    assert cagr(pd.Series([100.0])) is None


# ------------------------------------------------------------------------ VaR / ES
def test_historical_var_and_es_on_a_known_sample():
    # r_k = (k - 50)/1000 for k = 0..99: the sorted sample is -0.050, -0.049, ..., +0.049.
    # 5% quantile with linear interpolation: position (100 - 1) * 0.05 = 4.95, between the 5th
    # (-0.046) and 6th (-0.045) smallest: -0.046 + 0.95 * 0.001 = -0.04505 -> VaR = 0.04505.
    # Returns <= -0.04505: -0.050, -0.049, -0.048, -0.047, -0.046, mean -0.048 -> ES = 0.048.
    sample = (np.arange(100) - 50) / 1000
    shuffled = pd.Series(np.random.default_rng(3).permutation(sample))
    var, es = historical_var_es(shuffled, 0.95)
    assert var == pytest.approx(0.04505, abs=1e-12)
    assert es == pytest.approx(0.048, abs=1e-12)
    # 99% level: position 99 * 0.01 = 0.99 -> -0.050 + 0.99 * 0.001 = -0.04901 -> VaR 0.04901;
    # only -0.050 is at or below it -> ES = 0.050.
    var99, es99 = historical_var_es(shuffled, 0.99)
    assert var99 == pytest.approx(0.04901, abs=1e-12)
    assert es99 == pytest.approx(0.050, abs=1e-12)


def test_expected_shortfall_includes_returns_equal_to_the_quantile():
    # 100 returns: -0.08, -0.06, eight times -0.05, and 90 values of +0.01.
    # 5% quantile: position 99 * 0.05 = 4.95 lies between the 5th and 6th smallest values, both
    # -0.05, so q = -0.05 exactly and VaR = 0.05.
    # ES averages every return AT OR BELOW q: (-0.08 - 0.06 + 8 * -0.05)/10 = -0.054 -> ES = 0.054
    # (a strict "< q" would wrongly average only -0.08 and -0.06, giving 0.07).
    values = np.array([-0.08, -0.06] + [-0.05] * 8 + [0.01] * 90)
    sample = pd.Series(np.random.default_rng(8).permutation(values))
    var, es = historical_var_es(sample, 0.95)
    assert var == pytest.approx(0.05, abs=1e-12)
    assert es == pytest.approx(0.054, abs=1e-12)


def test_var_es_need_100_observations():
    assert historical_var_es(pd.Series(np.linspace(-0.02, 0.02, 99)), 0.95) == (None, None)
    var, es = historical_var_es(pd.Series(np.linspace(-0.02, 0.02, 100)), 0.95)
    assert var is not None and es is not None and es >= var


# ------------------------------------------------------------------------ Sharpe / Sortino
ALTERNATING = [0.01, -0.005] * 10  # 20 returns


def test_sharpe_and_sortino_on_a_small_known_series():
    # mean = (0.01 - 0.005)/2 = 0.0025; deviations are +-0.0075, so
    # std(ddof=1) = sqrt(20 * 0.0075^2 / 19) = 0.0075 * sqrt(20/19)
    # Sharpe = 0.0025 / (0.0075 * sqrt(20/19)) * sqrt(252) = sqrt(252 * 19/20) / 3 = 5.157...
    expected_sharpe = math.sqrt(252 * 19 / 20) / 3
    # downside (MAR 0): min(r, 0) = -0.005 on 10 of 20 days -> sqrt(10 * 0.005^2 / 20) = 0.005/sqrt(2)
    # Sortino = 0.0025 / (0.005/sqrt(2)) * sqrt(252) = sqrt(2)/2 * sqrt(252) = sqrt(126) = 11.225...
    expected_sortino = math.sqrt(126)
    assert sharpe_ratio(ALTERNATING) == pytest.approx(expected_sharpe, abs=1e-9)
    assert sortino_ratio(ALTERNATING) == pytest.approx(expected_sortino, abs=1e-9)

    metrics = compute_metrics(_result_from_returns(ALTERNATING))
    assert metrics["sharpe"].value == pytest.approx(expected_sharpe, abs=1e-9)
    assert metrics["sortino"].value == pytest.approx(expected_sortino, abs=1e-9)
    assert metrics["sharpe"].display == "5.16"
    assert metrics["sortino"].display == "11.22"  # sqrt(126) = 11.2250 -> 2 dp
    # annualised vol = 0.0075 * sqrt(20/19) * sqrt(252)
    assert metrics["ann_vol"].value == pytest.approx(0.0075 * math.sqrt(20 / 19) * math.sqrt(252), abs=1e-12)


def test_sharpe_uses_the_explicit_risk_free_rate_and_sortino_the_mar():
    # rf chosen so that rf_d = (1 + rf)^(1/252) - 1 = 0.0025 = the mean return -> Sharpe 0
    rf = 1.0025**252 - 1
    assert sharpe_ratio(ALTERNATING, rf_annual=rf) == pytest.approx(0.0, abs=1e-9)
    # MAR with mar_d = 0.01: excess = [0, -0.015] * 10, mean = -0.0075,
    # downside = sqrt(10 * 0.015^2 / 20) = 0.015/sqrt(2) -> Sortino = -0.0075*sqrt(2)/0.015*sqrt(252) = -sqrt(126)
    mar = 1.01**252 - 1
    assert sortino_ratio(ALTERNATING, mar_annual=mar) == pytest.approx(-math.sqrt(126), abs=1e-6)


# ------------------------------------------------------------------------ None + note cases
def test_fewer_than_20_returns_gives_not_available_with_note():
    m = compute_metrics(_result_from_returns([0.01, -0.02, 0.005] * 3))  # 9 returns
    for key in ("cagr", "ann_vol", "sharpe", "sortino", "calmar", "turnover_annual"):
        assert m[key].value is None, key
        assert m[key].display == "n/a"
        assert "fewer than 20 daily returns" in m[key].note
    # still measurable: 1.01 * 0.98 * 1.005 cubed
    assert m["cumulative_return"].value == pytest.approx((1.01 * 0.98 * 1.005) ** 3 - 1, abs=1e-12)
    assert m["n_days"].value == 9


def test_zero_volatility_no_downside_and_no_drawdown_notes():
    flat = compute_metrics(_result_from_returns([0.0] * 30, exposure=0.0))
    assert flat["ann_vol"].value == 0.0
    assert flat["sharpe"].value is None and "zero volatility" in flat["sharpe"].note
    assert flat["sortino"].value is None and "no downside" in flat["sortino"].note
    assert flat["max_drawdown"].value == 0.0
    assert flat["calmar"].value is None and "no drawdown occurred" in flat["calmar"].note
    assert flat["avg_exposure"].value == 0.0

    rising = compute_metrics(_result_from_returns([0.001, 0.002, 0.003] * 10))
    assert rising["sharpe"].value is not None
    assert rising["calmar"].value is None and "no drawdown occurred" in rising["calmar"].note
    assert rising["sortino"].value is None and "no downside" in rising["sortino"].note


def test_var_es_not_available_below_100_observations():
    rng = np.random.default_rng(5)
    m99 = compute_metrics(_result_from_returns(rng.normal(0, 0.01, 99)))
    assert m99["var_95"].value is None and m99["es_95"].value is None
    assert m99["var_95"].note == "fewer than 100 observations for a 95% tail estimate"
    m100 = compute_metrics(_result_from_returns(rng.normal(0, 0.01, 100)))
    assert m100["var_95"].value is not None and m100["var_95"].note is None


def test_short_history_cagr_carries_a_caution_note():
    m = compute_metrics(_result_from_returns([0.001, -0.0005] * 30))  # 60 returns < 252
    assert m["cagr"].value is not None
    assert "less than one year" in m["cagr"].note


# ------------------------------------------------------------------------ on an engine result
def test_compute_metrics_on_a_hand_checked_engine_run():
    # 253 sessions (252 returns = one year), every open/close at 100, w* = 0.5, c = 0.001,
    # capital 10,000, band 0.
    # D1: buy N = 5,000/1.0005, cost 0.001*N. Prices never move, so the weight stays exactly 0.5
    # and nothing trades until the final close, where the exit sells the N of stock: cost 0.001*N.
    #   total costs = 0.002 * N = 10/1.0005; n_trades = 2 (BUY, LIQUIDATE)
    #   final equity = 10,000 - 10/1.0005 -> cumulative return = CAGR = -0.001/1.0005
    #   max drawdown = the same -0.001/1.0005 (equity only ever falls) -> Calmar = -1
    #   turnover: D1 N/10,000 = 0.5/1.0005; exit N/(10,000 - 0.001N) = 5,000/(10,005 - 5) = 0.5
    #   annual turnover = (0.5/1.0005 + 0.5) / 1 year; average exposure = 0.5
    n = 253
    idx = pd.bdate_range("2022-01-03", periods=n, name="date")
    prices = pd.DataFrame({"open": 100.0, "close": 100.0}, index=idx)
    res = run_backtest(prices, pd.Series(0.5, index=idx), CostModel(commission_bps=5, slippage_bps=5),
                       initial_capital=10_000.0)
    m = compute_metrics(res)
    assert list(m) == METRIC_KEYS
    loss = 0.001 / 1.0005
    assert m["total_costs"].value == pytest.approx(10 / 1.0005, abs=TOL)
    assert m["total_costs_pct"].value == pytest.approx(loss, abs=1e-12)
    assert m["n_trades"].value == 2
    assert m["cumulative_return"].value == pytest.approx(-loss, abs=1e-12)
    assert m["cagr"].value == pytest.approx(-loss, abs=1e-12)
    assert m["max_drawdown"].value == pytest.approx(-loss, abs=1e-12)
    assert m["calmar"].value == pytest.approx(-1.0, abs=1e-9)
    assert m["avg_exposure"].value == pytest.approx(0.5, abs=1e-12)
    assert m["turnover_annual"].value == pytest.approx(0.5 / 1.0005 + 0.5, abs=1e-12)
    assert m["n_days"].value == 252
    assert m["total_costs"].display == "$10.00"  # 10/1.0005 = 9.99500 -> 2 dp
    assert m["turnover_annual"].display == "1.00x"
    assert m["avg_exposure"].display == "50.00%"


def test_compute_metrics_annualises_over_the_actual_number_of_returns():
    # Same flat-price construction as above but 127 sessions = 126 returns = HALF a year.
    #   N = 5,000/1.0005 bought on D1, sold at the final close; total costs = 0.002 * N = 10/1.0005.
    #   d := 0.001/1.0005;  growth G = 1 - d;  cumulative return = -d
    #   CAGR = G ** (252/126) - 1 = (1 - d)^2 - 1 = -2d + d^2   (NOT the cumulative -d)
    #   max drawdown = -d (peak = day-0 capital)  ->  Calmar = (-2d + d^2)/d = -(2 - d)
    #   turnover per period = 0.5/1.0005 + 0.5 (as above), years = 0.5
    #     -> annual turnover = 2 * (0.5/1.0005 + 0.5) = 1/1.0005 + 1
    n = 127
    idx = pd.bdate_range("2022-01-03", periods=n, name="date")
    prices = pd.DataFrame({"open": 100.0, "close": 100.0}, index=idx)
    res = run_backtest(prices, pd.Series(0.5, index=idx), CostModel(commission_bps=5, slippage_bps=5),
                       initial_capital=10_000.0)
    m = compute_metrics(res)
    d = 0.001 / 1.0005
    assert m["n_days"].value == 126
    assert m["cumulative_return"].value == pytest.approx(-d, abs=1e-12)
    assert m["cagr"].value == pytest.approx(-2 * d + d**2, abs=1e-12)
    assert m["max_drawdown"].value == pytest.approx(-d, abs=1e-12)
    assert m["calmar"].value == pytest.approx(-(2 - d), abs=1e-9)
    assert m["turnover_annual"].value == pytest.approx(1 / 1.0005 + 1, abs=1e-12)
    # annualising half a year is flagged for both CAGR and the CAGR-based Calmar ratio
    assert "less than one year" in m["cagr"].note
    assert "less than one year" in m["calmar"].note


def test_compute_metrics_uses_rf_for_sharpe_and_mar_for_sortino():
    # ALTERNATING: mean 0.0025, std(ddof=1) = 0.0075*sqrt(20/19) (see above).
    # rf with rf_d = 0.0025 and MAR 0: Sharpe = 0 (mean excess 0), Sortino unchanged = sqrt(126).
    # rf 0 and MAR with mar_d = 0.01: Sharpe = sqrt(252*19/20)/3, Sortino = -sqrt(126).
    result = _result_from_returns(ALTERNATING)
    by_rf = compute_metrics(result, rf_annual=1.0025**252 - 1, mar_annual=0.0)
    assert by_rf["sharpe"].value == pytest.approx(0.0, abs=1e-9)
    assert by_rf["sortino"].value == pytest.approx(math.sqrt(126), abs=1e-9)
    by_mar = compute_metrics(result, rf_annual=0.0, mar_annual=1.01**252 - 1)
    assert by_mar["sharpe"].value == pytest.approx(math.sqrt(252 * 19 / 20) / 3, abs=1e-9)
    assert by_mar["sortino"].value == pytest.approx(-math.sqrt(126), abs=1e-6)


def test_non_default_var_level_is_stated_without_rounding():
    assert format_level(0.95) == "95%" and format_level(0.975) == "97.5%" and format_level(0.99) == "99%"
    rng = np.random.default_rng(2)
    short = compute_metrics(_result_from_returns(rng.normal(0, 0.01, 99)), var_level=0.975)
    assert short["es_95"].note == "fewer than 100 observations for a 97.5% tail estimate"
    long = compute_metrics(_result_from_returns(rng.normal(0, 0.01, 150)), var_level=0.975)
    assert long["var_95"].note == "computed at the 97.5% level"


def test_non_positive_equity_gives_an_honest_note_not_a_sample_size_one():
    # 29 small returns then -150%: equity turns negative, so compound growth is undefined even
    # though there are 30 (>= 20) returns.
    m = compute_metrics(_result_from_returns([0.001] * 29 + [-1.5]))
    assert m["cagr"].value is None and "not positive" in m["cagr"].note
    assert m["calmar"].value is None and "not positive" in m["calmar"].note


# ------------------------------------------------------------------------ formatting / tables
def test_display_formatting():
    assert format_pct(0.123456) == "12.35%"
    assert format_pct(-0.25) == "-25.00%"
    assert format_ratio(1.2345) == "1.23"
    assert format_currency(1_234_567.891) == "$1,234,567.89"
    assert format_currency(-1_234.5) == "-$1,234.50"
    assert format_count(12_345) == "12,345"
    assert format_multiple(2.5) == "2.50x"
    for fmt in (format_pct, format_ratio, format_currency, format_count, format_multiple):
        assert fmt(None) == "n/a"
    assert Metric(None, "n/a", "why").note == "why"


def test_annual_returns_by_calendar_year():
    # 2022: 110/100 - 1 = 10% (from the first observation); 2023: 121/110 - 1 = 10%;
    # 2024: 133.1/121 - 1 = 10%.  (1.1)^3 = 1.331 = 133.1/100.
    idx = pd.DatetimeIndex(["2022-12-29", "2022-12-30", "2023-01-03", "2023-12-29", "2024-01-02"])
    eq = pd.Series([100.0, 110.0, 99.0, 121.0, 133.1], index=idx)
    ann = annual_returns(eq)
    assert ann.index.tolist() == [2022, 2023, 2024]
    np.testing.assert_allclose(ann.to_numpy(), [0.10, 0.10, 0.10], atol=1e-12)
    assert np.prod(1 + ann.to_numpy()) == pytest.approx(1.331, abs=1e-12)


def test_metrics_frame_values_displays_and_notes():
    results = {"a": _result_from_returns(ALTERNATING), "b": _result_from_returns([0.0] * 5)}
    values = metrics_frame(results)
    assert values.index.tolist() == ["a", "b"] and values.columns.tolist() == METRIC_KEYS
    assert values.loc["a", "sharpe"] == pytest.approx(math.sqrt(252 * 19 / 20) / 3, abs=1e-9)
    assert np.isnan(values.loc["b", "sharpe"])
    displays = metrics_frame(results, field="display")
    assert displays.loc["b", "sharpe"] == "n/a"
    notes = metrics_frame(results, field="note")
    assert "fewer than 20 daily returns" in notes.loc["b", "sharpe"]
    assert notes.loc["a", "sharpe"] is None
    with pytest.raises(ValueError):
        metrics_frame(results, field="bogus")
