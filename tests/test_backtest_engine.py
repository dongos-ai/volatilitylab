"""Tests for ``src.backtesting.engine`` (engine semantics: docs/architecture.md section 7).

Every expected number below is derived by hand in the comments from the documented
convention (signal at close t -> fill at open t+1, post-cost weight exactly w*, exit cost at
the final close); none is copied from the implementation's output.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.backtesting.engine import (
    DAILY_COLUMNS,
    TRADE_COLUMNS,
    CostModel,
    constant_weights,
    daily_cash_rate,
    run_backtest,
    volatility_target_weights,
)
from tests.conftest import make_price_frame

TOL = 1e-9
ZERO_COST = CostModel(commission_bps=0.0, slippage_bps=0.0)


def _prices(opens: list[float], closes: list[float], start: str = "2024-01-02") -> pd.DataFrame:
    idx = pd.bdate_range(start, periods=len(opens), name="date")
    o = np.asarray(opens, dtype=float)
    c = np.asarray(closes, dtype=float)
    return pd.DataFrame(
        {"open": o, "high": np.maximum(o, c), "low": np.minimum(o, c), "close": c, "volume": 1e6},
        index=idx,
    )


def _weights(prices: pd.DataFrame, values: list[float]) -> pd.Series:
    return pd.Series(np.asarray(values, dtype=float), index=prices.index)


def _approx(value: float) -> object:
    return pytest.approx(value, abs=TOL)


# =====================================================================================
# 1. Tiny hand-checkable backtest
# =====================================================================================
#
# Cost rate c = (10 + 10) / 1e4 = 0.002 per side, band 0, cash rate 0, capital 10,010.
#
#   i  date   open  close  target decided at this close (executed at the NEXT open)
#   0  D0     100   100    0.50
#   1  D1     100   110    0.50
#   2  D2     120   120    1.00     (overnight gap 110 -> 120 on D2)
#   3  D3     125   100    0.25
#   4  D4     100   105    0.80     (never executed: no session after D4)
#
# D0: all cash. cash = 10,010, shares = 0, equity = 10,010, daily return NaN.
#
# D1: w* = 0.50 (from D0). V_open = 10,010, H = 0, w_cur = 0.
#     buy N1 = (0.5*10,010 - 0)/(1 + 0.5*0.002) = 5,005/1.001 = 5,000
#     cost = 0.002*5,000 = 10;  cash = 10,010 - 5,000 - 10 = 5,000;  shares = 5,000/100 = 50
#     close 110: holdings = 5,500, equity = 10,500, weight = 5,500/10,500 = 11/21
#     return = 10,500/10,010 - 1 = 490/10,010 (= 4.8951%);  turnover = 5,000/10,010
#
# D2: w* = 0.50. The 50 pre-trade shares earn the overnight gap: V_open = 5,000 + 50*120 =
#     11,000 (+500 vs. the D1 close), H = 6,000, w_cur = 6/11 > 0.5 -> sell.
#     N2 = (0.5*11,000 - 6,000)/(1 - 0.5*0.002) = -500/0.999 (= -500.5005)
#     cost = 0.002*500/0.999 = 1/0.999 (= 1.001001)
#     cash = 5,000 + 500/0.999 - 1/0.999 = 5,000 + 499/0.999 = 5,494/0.999 =: X (= 5,499.4995)
#     shares = 50 - (500/0.999)/120;  holdings at 120 = 6,000 - 500/0.999 = 5,494/0.999 = X
#     equity = 2X = 10,988/0.999 (= 10,998.998999), weight = 0.5 exactly (close == open)
#     return = 2X/10,500 - 1;  turnover = (500/0.999)/11,000
#
# D3: w* = 1.00. V_open = X + X*125/120 (shares*125 = X*125/120), H = X*125/120,
#     w_cur = (125/120)/(245/120) = 25/49.
#     buy N3 = (V - H)/(1 + 1*0.002) = X/1.002;  cost = 0.002*X/1.002
#     cash = X - X/1.002 - 0.002*X/1.002 = 0 (fully invested, no leverage)
#     shares = X/120 + X/(1.002*125) = X/120 + X/125.25
#     close 100: equity = 100*(X/120 + X/125.25), weight = 1
#     return = equity/(2X) - 1 = 50/120 + 50/125.25 - 1 (= -18.4132%)
#     turnover = (X/1.002)/(X*245/120) = 120/(245*1.002)
#
# D4: w* = 0.25. Open = 100 = previous close, so V_open = equity_D3 =: V4 and w_cur = 1.
#     sell N4 = (0.25*V4 - V4)/(1 - 0.25*0.002) = -0.75*V4/0.9995;  cost = 0.0015*V4/0.9995
#     cash = 0.75*V4/0.9995 - 0.0015*V4/0.9995 = 0.7485*V4/0.9995
#     holdings at open = V4 - 0.75*V4/0.9995 = 0.2495*V4/0.9995 (weight 0.2495/0.998 = 0.25)
#     close 105: holdings L = 0.2495*1.05*V4/0.9995, pre-exit equity = 1.010475*V4/0.9995,
#     pre-exit weight = 0.261975/1.010475 = 7/27
#     LIQUIDATE at the close: exit cost = 0.002*L; final cash = equity
#       = (0.7485 + 0.2495*1.05*0.998)*V4/0.9995,  shares = 0, weight = 0
#     return = (0.7485 + 0.2495*1.05*0.998)/0.9995 - 1 (= 1.0456%)
#     turnover = 0.75/0.9995 + 7/27
# =====================================================================================

C_HAND = 0.002
X = 5_494 / 0.999
EQ2 = 2 * X
SH2 = 50 - (500 / 0.999) / 120
SH3 = X / 120 + X / 125.25
V4 = 100 * SH3
L4 = 0.2495 * 1.05 * V4 / 0.9995
EQ4 = (0.7485 + 0.2495 * 1.05 * 0.998) * V4 / 0.9995


@pytest.fixture
def hand_result():
    prices = _prices([100, 100, 120, 125, 100], [100, 110, 120, 100, 105])
    weights = _weights(prices, [0.5, 0.5, 1.0, 0.25, 0.8])
    costs = CostModel(commission_bps=10.0, slippage_bps=10.0)
    return run_backtest(prices, weights, costs, initial_capital=10_010.0, rebalance_band=0.0)


def test_hand_checked_backtest_daily_state(hand_result):
    d = hand_result.daily
    assert list(d.columns[: len(DAILY_COLUMNS)]) == DAILY_COLUMNS
    assert hand_result.cost_rate == pytest.approx(C_HAND, abs=1e-15)

    # signal executed at each open = target decided at the previous close
    assert np.isnan(d["signal_weight"].iloc[0])
    assert d["signal_weight"].iloc[1:].tolist() == [0.5, 0.5, 1.0, 0.25]
    assert d["traded"].tolist() == [False, True, True, True, True]

    expected = {
        "shares": [0.0, 50.0, SH2, SH3, 0.0],
        "cash": [10_010.0, 5_000.0, X, 0.0, EQ4],
        "holdings_value": [0.0, 5_500.0, X, 100 * SH3, 0.0],
        "equity": [10_010.0, 10_500.0, EQ2, V4, EQ4],
        "weight": [0.0, 11 / 21, 0.5, 1.0, 0.0],
        "exposure": [0.0, 11 / 21, 0.5, 1.0, 7 / 27],
        "traded_notional": [0.0, 5_000.0, 500 / 0.999, X / 1.002, 0.75 * V4 / 0.9995 + L4],
        "cost": [0.0, 10.0, 1 / 0.999, 0.002 * X / 1.002, 0.0015 * V4 / 0.9995 + 0.002 * L4],
        "turnover": [0.0, 5_000 / 10_010, (500 / 0.999) / 11_000, 120 / (245 * 1.002), 0.75 / 0.9995 + 7 / 27],
    }
    for col, values in expected.items():
        for i, value in enumerate(values):
            assert d[col].iloc[i] == _approx(value), f"{col} on session {i}"

    returns = d["daily_return"]
    assert np.isnan(returns.iloc[0])
    assert returns.iloc[1] == _approx(490 / 10_010)
    assert returns.iloc[2] == _approx(EQ2 / 10_500 - 1)
    assert returns.iloc[3] == _approx(50 / 120 + 50 / 125.25 - 1)
    assert returns.iloc[4] == _approx((0.7485 + 0.2495 * 1.05 * 0.998) / 0.9995 - 1)

    # decimal sanity checks of the closed forms above (computed by hand)
    assert EQ2 == pytest.approx(10_998.998999, abs=1e-6)
    assert EQ4 == pytest.approx(9_067.566074, abs=1e-6)
    assert hand_result.final_equity == _approx(EQ4)
    assert hand_result.total_costs == _approx(10 + 1 / 0.999 + 0.002 * X / 1.002 + 0.0015 * V4 / 0.9995 + 0.002 * L4)


def test_hand_checked_backtest_trade_log(hand_result):
    t = hand_result.trades
    assert list(t.columns) == TRADE_COLUMNS
    assert t["action"].tolist() == ["BUY", "SELL", "BUY", "SELL", "LIQUIDATE"]
    assert t["fill"].tolist() == ["open", "open", "open", "open", "close"]
    idx = hand_result.daily.index
    assert list(t["date"]) == [idx[1], idx[2], idx[3], idx[4], idx[4]]
    assert t["price"].tolist() == [100.0, 120.0, 125.0, 100.0, 105.0]

    expected_notional = [5_000.0, -500 / 0.999, X / 1.002, -0.75 * V4 / 0.9995, -L4]
    expected_shares = [50.0, -(500 / 0.999) / 120, X / (1.002 * 125), -0.75 * V4 / (0.9995 * 100), -(SH3 + (-0.75 * V4 / (0.9995 * 100)))]
    expected_cost = [10.0, 1 / 0.999, 0.002 * X / 1.002, 0.0015 * V4 / 0.9995, 0.002 * L4]
    expected_w_before = [0.0, 6 / 11, 25 / 49, 1.0, 7 / 27]
    expected_w_after = [0.5, 0.5, 1.0, 0.25, 0.0]
    expected_target = [0.5, 0.5, 1.0, 0.25, 0.0]
    # equity right after each fill = pre-trade value - cost
    expected_equity_after = [10_000.0, EQ2, X * (125 / 120 + 125 / 125.25), V4 * (1 - 0.0015 / 0.9995), EQ4]
    for i in range(5):
        assert t["notional"].iloc[i] == _approx(expected_notional[i]), f"notional {i}"
        assert t["shares"].iloc[i] == _approx(expected_shares[i]), f"shares {i}"
        assert t["cost"].iloc[i] == _approx(expected_cost[i]), f"cost {i}"
        assert t["weight_before"].iloc[i] == _approx(expected_w_before[i]), f"weight_before {i}"
        assert t["weight_after"].iloc[i] == _approx(expected_w_after[i]), f"weight_after {i}"
        assert t["target_weight"].iloc[i] == _approx(expected_target[i]), f"target {i}"
        assert t["equity_after"].iloc[i] == _approx(expected_equity_after[i]), f"equity_after {i}"

    # the D2 overnight gap (110 -> 120) accrued to the 50 pre-trade shares: V_open = 11,000
    assert t["equity_after"].iloc[1] + t["cost"].iloc[1] == _approx(11_000.0)


# =====================================================================================
# 2. Zero exposure earns exactly the cash return
# =====================================================================================
def test_zero_exposure_earns_nothing_whatever_prices_do():
    prices = _prices([100, 300, 5, 80, 1_000, 2], [150, 10, 400, 3, 900, 50])
    for values in ([0.0] * 6, [np.nan] * 6):
        res = run_backtest(prices, _weights(prices, values), CostModel(10, 10), initial_capital=1_000.0)
        assert (res.daily["equity"] == 1_000.0).all()
        assert (res.daily["daily_return"].iloc[1:] == 0.0).all()
        assert (res.daily["shares"] == 0.0).all()
        assert res.trades.empty
        assert res.total_costs == 0.0


def test_empty_trade_log_keeps_the_documented_schema():
    prices = _prices([100, 110, 90], [105, 95, 100])
    res = run_backtest(prices, _weights(prices, [0.0, 0.0, 0.0]), ZERO_COST)
    assert res.trades.empty and list(res.trades.columns) == TRADE_COLUMNS
    assert res.trades["date"].dtype == res.daily.index.dtype


def test_nan_signal_holds_the_position_and_cash_earns_interest_before_the_trade():
    # rf chosen so that rf_d = (1 + rf)^(1/252) - 1 = 0.001 exactly; zero cost, band 0, capital 10,000.
    #   i  open  close  target decided at this close
    #   0  100   100    0.50
    #   1  100   100    NaN   (no signal -> hold)
    #   2  120   120    NaN
    #   3  150   150    NaN
    # D0: cash 10,000 (no interest on day 0).
    # D1: interest first: cash = 10,000 * 1.001 = 10,010 = V_open; buy 0.5 * 10,010 = 5,005
    #     -> shares 50.05, cash 5,005; equity at 100 = 10,010, weight 0.5.
    # D2: cash = 5,005 * 1.001 = 5,010.005; NaN -> no trade even though w_cur = 6,006/11,016.005
    #     differs from 0.5 (band 0): holdings 50.05 * 120 = 6,006, equity 11,016.005.
    # D3: cash = 5,010.005 * 1.001 = 5,015.015005; holdings 50.05 * 150 = 7,507.5,
    #     equity 12,522.515005.
    rf = 1.001**252 - 1
    prices = _prices([100, 100, 120, 150], [100, 100, 120, 150])
    res = run_backtest(prices, _weights(prices, [0.5, np.nan, np.nan, np.nan]), ZERO_COST,
                       initial_capital=10_000.0, cash_rate_annual=rf, liquidate_at_end=False)
    d = res.daily
    assert d["traded"].tolist() == [False, True, False, False]
    assert np.isnan(d["signal_weight"].iloc[2]) and np.isnan(d["signal_weight"].iloc[3])
    np.testing.assert_allclose(d["shares"], [0.0, 50.05, 50.05, 50.05], rtol=0, atol=1e-9)
    np.testing.assert_allclose(d["cash"], [10_000.0, 5_005.0, 5_010.005, 5_015.015005], rtol=0, atol=1e-7)
    np.testing.assert_allclose(d["equity"], [10_000.0, 10_010.0, 11_016.005, 12_522.515005], rtol=0, atol=1e-7)
    assert d["weight"].iloc[3] == pytest.approx(7_507.5 / 12_522.515005, abs=1e-9)
    assert res.trades["notional"].tolist() == [pytest.approx(5_005.0, abs=1e-7)]


def test_zero_exposure_earns_exactly_the_cash_rate():
    # 253 sessions = 252 daily returns = one year: 1,000 * (1 + 3%) = 1,030 at the end.
    n = 253
    rng = np.random.default_rng(1)
    closes = 100 * np.exp(np.cumsum(rng.normal(0, 0.05, n)))
    prices = _prices(list(closes * 1.01), list(closes))
    res = run_backtest(prices, _weights(prices, [0.0] * n), ZERO_COST, initial_capital=1_000.0, cash_rate_annual=0.03)
    rf_d = 1.03 ** (1 / 252) - 1
    assert daily_cash_rate(0.03) == pytest.approx(rf_d, abs=1e-15)
    np.testing.assert_allclose(res.daily["daily_return"].iloc[1:], rf_d, rtol=0, atol=1e-13)
    assert res.final_equity == pytest.approx(1_030.0, abs=1e-9)


# =====================================================================================
# 3. Signal-to-fill timing
# =====================================================================================
def test_entry_signal_does_not_earn_the_overnight_gap():
    # Signal 0 -> 1 at the close of D0 (close 100). D1 gaps to open 150 and closes at 165.
    # The fill is at the D1 open (150), so the D1 return is 165/150 - 1 = +10%, NOT the
    # close-to-close +65% a naive "weight.shift(1) * close return" backtest would book.
    prices = _prices([100, 150, 165], [100, 165, 165])
    res = run_backtest(prices, _weights(prices, [1.0, 1.0, 1.0]), ZERO_COST, initial_capital=10_000.0)
    d = res.daily
    assert d["equity"].iloc[0] == 10_000.0
    assert d["daily_return"].iloc[1] == _approx(0.10)
    assert d["equity"].iloc[1] == _approx(11_000.0)
    naive = 1.0 * (165 / 100 - 1)
    assert abs(d["daily_return"].iloc[1] - naive) > 0.5
    assert res.trades["date"].iloc[0] == d.index[1]
    assert res.trades["price"].iloc[0] == 150.0


def test_exit_signal_bears_overnight_gap_but_not_later_moves():
    # Fully invested from the D1 open at 100 (shares = 100 with capital 10,000, zero cost).
    # Exit signal (0) at the close of D1 (close 100). D2 opens at 50 (gap down) and closes at 200.
    # The overnight gap 100 -> 50 accrues to the pre-trade position (equity 10,000 -> 5,000),
    # the sale happens at 50, and the intraday rally 50 -> 200 is not earned: D2 equity = 5,000.
    prices = _prices([100, 100, 50], [100, 100, 200])
    res = run_backtest(prices, _weights(prices, [1.0, 0.0, 0.0]), ZERO_COST, initial_capital=10_000.0)
    d = res.daily
    assert d["shares"].iloc[1] == _approx(100.0)
    assert d["equity"].iloc[2] == _approx(5_000.0)
    assert d["daily_return"].iloc[2] == _approx(-0.5)
    assert d["shares"].iloc[2] == 0.0
    assert res.trades["action"].tolist() == ["BUY", "SELL"]  # nothing left to liquidate


def test_changing_a_signal_never_affects_earlier_or_same_day_equity():
    prices = make_price_frame(n=120, seed=5)
    rng = np.random.default_rng(11)
    base = pd.Series(rng.uniform(0.2, 0.8, len(prices)), index=prices.index)
    k = 70
    changed = base.copy()
    changed.iloc[k:] = 1.0 - changed.iloc[k:]  # a very different future from the close of k
    costs = CostModel(1, 4)
    a = run_backtest(prices, base, costs).daily
    b = run_backtest(prices, changed, costs).daily
    # the signal decided at the close of k is executed at the open of k+1
    pd.testing.assert_series_equal(a["equity"].iloc[: k + 1], b["equity"].iloc[: k + 1])
    assert a["equity"].iloc[k + 1] != b["equity"].iloc[k + 1]


# =====================================================================================
# 4. Transaction costs
# =====================================================================================
def test_net_equals_gross_minus_costs_when_prices_are_flat():
    # With every open and close at 100 the gross (zero-cost) portfolio never changes value,
    # so any shortfall of the net portfolio is exactly the transaction costs paid.
    n = 7
    prices = _prices([100] * n, [100] * n)
    weights = _weights(prices, [0.5, 1.0, 0.3, 0.0, 0.6, 0.6, 0.2])
    gross = run_backtest(prices, weights, ZERO_COST, initial_capital=10_000.0)
    net = run_backtest(prices, weights, CostModel(commission_bps=7, slippage_bps=3), initial_capital=10_000.0)
    assert gross.final_equity == _approx(10_000.0)
    assert net.total_costs > 0
    assert gross.final_equity - net.final_equity == _approx(net.total_costs)
    assert net.trades["cost"].sum() == _approx(net.total_costs)
    # first trade by hand: buy (0.5*10,000)/(1 + 0.5*0.001) = 5,000/1.0005, cost = 0.001 * that
    assert net.trades["notional"].iloc[0] == _approx(5_000 / 1.0005)
    assert net.trades["cost"].iloc[0] == _approx(5 / 1.0005)


def test_higher_costs_monotonically_lower_final_equity():
    prices = make_price_frame(n=300, seed=2)
    r = np.log(prices["close"]).diff()
    vol = (r**2).rolling(20).mean().pow(0.5) * np.sqrt(252)
    weights = volatility_target_weights(vol, 0.10)
    finals, trade_dates = [], []
    for bps in (0.0, 1.0, 5.0, 10.0, 25.0, 50.0, 100.0):
        res = run_backtest(prices, weights, CostModel(commission_bps=bps, slippage_bps=0.0), rebalance_band=0.02)
        finals.append(res.final_equity)
        trade_dates.append(tuple(res.trades["date"]))
    assert all(a > b for a, b in zip(finals, finals[1:])), finals
    # trade decisions do not depend on the cost level (post-cost weight is always exactly w*)
    assert len(set(trade_dates)) == 1


def test_liquidation_charges_the_exit_cost():
    # c = 0.001. D1: buy N = 10,000/1.001 at 100 -> shares 100/1.001, cash 0.
    # D2 close 110: pre-exit equity = 11,000/1.001; exit cost = 0.001 * 11,000/1.001 = 11/1.001;
    # final equity = 11,000 * 0.999 / 1.001.
    prices = _prices([100, 100, 100], [100, 100, 110])
    weights = _weights(prices, [1.0, 1.0, 1.0])
    costs = CostModel(commission_bps=6, slippage_bps=4)
    res = run_backtest(prices, weights, costs, initial_capital=10_000.0)
    exit_trade = res.trades.iloc[-1]
    assert exit_trade["action"] == "LIQUIDATE" and exit_trade["fill"] == "close"
    assert exit_trade["price"] == 110.0
    assert exit_trade["notional"] == _approx(-11_000 / 1.001)
    assert exit_trade["cost"] == _approx(11 / 1.001)
    assert res.final_equity == _approx(11_000 * 0.999 / 1.001)
    assert res.daily["shares"].iloc[-1] == 0.0
    assert res.daily["weight"].iloc[-1] == 0.0

    kept = run_backtest(prices, weights, costs, initial_capital=10_000.0, liquidate_at_end=False)
    assert kept.trades["action"].tolist() == ["BUY"]
    assert kept.final_equity == _approx(11_000 / 1.001)
    assert kept.daily["shares"].iloc[-1] == _approx(100 / 1.001)


# =====================================================================================
# 5. Portfolio accounting
# =====================================================================================
def test_accounting_identities_on_a_random_path():
    prices = make_price_frame(n=400, seed=9, vol=0.02)
    rng = np.random.default_rng(4)
    raw = rng.uniform(0.0, 1.0, len(prices))
    raw[rng.uniform(size=len(prices)) < 0.1] = np.nan
    raw[rng.uniform(size=len(prices)) < 0.1] = 0.0
    raw[rng.uniform(size=len(prices)) < 0.1] = 1.0
    weights = pd.Series(raw, index=prices.index)
    costs = CostModel(commission_bps=3, slippage_bps=2)
    rf = 0.02
    res = run_backtest(prices, weights, costs, initial_capital=50_000.0, cash_rate_annual=rf, rebalance_band=0.03)
    d = res.daily
    close = prices["close"]

    np.testing.assert_allclose(d["holdings_value"], d["shares"] * close, rtol=1e-12, atol=1e-9)
    np.testing.assert_allclose(d["equity"], d["cash"] + d["shares"] * close, rtol=1e-12, atol=1e-9)
    assert (d["cash"] >= 0).all() and (d["shares"] >= 0).all()
    assert d["weight"].between(0, 1).all() and d["exposure"].between(0, 1).all()
    np.testing.assert_allclose(d["daily_return"].iloc[1:], (d["equity"] / d["equity"].shift(1) - 1).iloc[1:], rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(d["cost"], res.cost_rate * d["traded_notional"], rtol=1e-12, atol=1e-12)
    assert res.trades["cost"].sum() == pytest.approx(d["cost"].sum(), rel=1e-12)
    assert res.trades["notional"].abs().sum() == pytest.approx(d["traded_notional"].sum(), rel=1e-12)
    assert d["shares"].iloc[-1] == 0.0

    # P&L attribution: overnight move to the pre-trade shares, intraday move to the post-trade
    # shares, interest on the previous cash, minus the costs of the session.
    rf_d = (1 + rf) ** (1 / 252) - 1
    open_trades = res.trades[res.trades["fill"] == "open"].groupby("date")["shares"].sum()
    for i in range(1, len(d)):
        date = d.index[i]
        prev_shares = d["shares"].iloc[i - 1]
        post_shares = prev_shares + float(open_trades.get(date, 0.0))
        expected = (
            d["equity"].iloc[i - 1]
            + d["cash"].iloc[i - 1] * rf_d
            + prev_shares * (prices["open"].iloc[i] - close.iloc[i - 1])
            + post_shares * (close.iloc[i] - prices["open"].iloc[i])
            - d["cost"].iloc[i]
        )
        assert d["equity"].iloc[i] == pytest.approx(expected, rel=1e-11), f"session {i}"


def test_cash_never_negative_even_fully_invested_with_high_costs():
    prices = make_price_frame(n=250, seed=12, vol=0.03)
    rng = np.random.default_rng(0)
    for weights in (
        pd.Series(1.0, index=prices.index),
        pd.Series(rng.choice([0.0, 0.5, 1.0], size=len(prices)), index=prices.index),
    ):
        res = run_backtest(prices, weights, CostModel(commission_bps=60, slippage_bps=40))
        assert (res.daily["cash"] >= 0).all()
        assert (res.daily["equity"] > 0).all()
        after = res.trades.loc[res.trades["fill"] == "open", "weight_after"]
        np.testing.assert_allclose(after, res.trades.loc[res.trades["fill"] == "open", "target_weight"], atol=1e-12)


def test_buy_and_hold_makes_one_entry_and_one_liquidation():
    prices = make_price_frame(n=300, seed=21)
    costs = CostModel(commission_bps=1, slippage_bps=4)
    c = 0.0005
    res = run_backtest(prices, constant_weights(prices.index, 1.0), costs, initial_capital=100_000.0)
    t = res.trades
    assert t["action"].tolist() == ["BUY", "LIQUIDATE"]
    assert t["date"].iloc[0] == prices.index[1] and t["date"].iloc[1] == prices.index[-1]
    d = res.daily
    assert (d["cash"].iloc[1:-1].abs() < 1e-9).all()
    np.testing.assert_allclose(d["weight"].iloc[1:-1], 1.0, rtol=0, atol=1e-12)
    assert not d["traded"].iloc[2:-1].any()
    # buy 100,000/(1+c) at the first open, hold, sell at the last close paying c on the notional
    expected = 100_000 / (1 + c) * prices["close"].iloc[-1] / prices["open"].iloc[1] * (1 - c)
    assert res.final_equity == pytest.approx(expected, rel=1e-12)


# =====================================================================================
# 6. Rebalancing: drift re-trading and the no-trade band
# =====================================================================================
def test_drift_retrading_with_zero_band_trades_exactly_the_drift_gap():
    # capital 10,000, w* = 0.5, zero cost.
    # D1 open 100: buy 5,000 -> 50 shares, cash 5,000.
    # D2 open 120: H = 6,000, V = 11,000, target 5,500 -> sell exactly the 500 drift gap.
    #   shares = 50 - 500/120 = 45.8333, cash = 5,500.
    # D3 open 90: H = 45.8333*90 = 4,125, V = 9,625, target 4,812.5 -> buy exactly 687.5.
    prices = _prices([100, 100, 120, 90], [100, 100, 120, 90])
    weights = _weights(prices, [0.5] * 4)
    res = run_backtest(prices, weights, ZERO_COST, initial_capital=10_000.0, liquidate_at_end=False)
    notional = res.daily["traded_notional"]
    assert notional.iloc[1] == _approx(5_000.0)
    assert notional.iloc[2] == _approx(500.0)
    assert notional.iloc[3] == _approx(687.5)
    assert res.trades["notional"].tolist()[:3] == [_approx(5_000.0), _approx(-500.0), _approx(687.5)]
    np.testing.assert_allclose(res.trades["weight_after"].iloc[:3], 0.5, atol=1e-12)

    # with c = 0.001 the D2 sale is (5,500 - 6,000)/(1 - 0.5*0.001) = -500/0.9995
    costly = run_backtest(prices, weights, CostModel(5, 5), initial_capital=10_000.0)
    first = 5_000 / 1.0005
    shares = first / 100
    v2 = (10_000 - first - 0.001 * first) + shares * 120
    gap = 0.5 * v2 - shares * 120
    assert costly.trades["notional"].iloc[1] == _approx(gap / 0.9995)
    assert costly.trades["weight_after"].iloc[1] == _approx(0.5)


def test_band_suppresses_small_trades_but_not_large_ones():
    # band 0.05, w* = 0.5, zero cost, capital 10,000.
    # D1 open 100: flat -> |0.5 - 0| > 0.05 -> buy 5,000 (50 shares, cash 5,000).
    # D2 open 108: H = 5,400, V = 10,400, w = 0.5192 -> |diff| = 0.019 <= 0.05: no trade.
    # D3 open 125: H = 6,250, V = 11,250, w = 0.5556 -> |diff| = 0.056 > 0.05: sell 625 to 0.5.
    # D4 open 125: w = 0.5: no trade.
    prices = _prices([100, 100, 108, 125, 125], [100, 100, 108, 125, 125])
    res = run_backtest(prices, _weights(prices, [0.5] * 5), ZERO_COST, initial_capital=10_000.0,
                       rebalance_band=0.05, liquidate_at_end=False)
    assert res.daily["traded"].tolist() == [False, True, False, True, False]
    assert res.trades["notional"].tolist() == [_approx(5_000.0), _approx(-625.0)]
    assert res.daily["weight"].iloc[2] == _approx(5_400 / 10_400)


def test_band_governs_first_entry_but_never_blocks_a_full_exit():
    band = 0.05
    prices = _prices([100] * 3, [100] * 3)
    # flat and w* <= band -> stay flat (0.04 and exactly 0.05); w* > band -> enter
    for w, should_enter in ((0.04, False), (0.05, False), (0.06, True)):
        res = run_backtest(prices, _weights(prices, [w] * 3), ZERO_COST, rebalance_band=band, liquidate_at_end=False)
        assert bool(res.daily["traded"].iloc[1]) is should_enter, w

    # Enter at 0.06; the price then halves so the weight drifts to 0.03/0.97 = 0.0309 < band.
    # A small non-zero target (0.001) is inside the band -> no trade; a target of 0 -> full exit.
    prices = _prices([100, 100, 50, 50, 50], [100, 100, 50, 50, 50])
    res = run_backtest(prices, _weights(prices, [0.06, 0.06, 0.001, 0.0, 0.0]), ZERO_COST,
                       initial_capital=10_000.0, rebalance_band=band, liquidate_at_end=False)
    d = res.daily
    assert d["weight"].iloc[2] == _approx(0.03 / 0.97)
    assert d["traded"].tolist() == [False, True, False, False, True]
    assert d["shares"].iloc[4] == 0.0
    assert res.trades["action"].tolist() == ["BUY", "SELL"]


# =====================================================================================
# 7. Weights and validation
# =====================================================================================
def test_volatility_target_weights_formula_and_edge_cases():
    idx = pd.bdate_range("2024-01-02", periods=7)
    vol = pd.Series([0.05, 0.10, 0.20, 0.0, -0.1, np.nan, np.inf], index=idx)
    w = volatility_target_weights(vol, target_vol=0.10)
    # 0.10/0.05 = 2 -> clipped to 1; 0.10/0.10 = 1; 0.10/0.20 = 0.5; invalid forecasts -> NaN
    assert w.iloc[:3].tolist() == [1.0, 1.0, 0.5]
    assert w.iloc[3:].isna().all()
    capped = volatility_target_weights(vol, target_vol=0.10, max_weight=0.8)
    assert capped.iloc[:3].tolist() == [0.8, 0.8, 0.5]
    with pytest.raises(ValueError):
        volatility_target_weights(vol, target_vol=0.0)
    with pytest.raises(ValueError):
        volatility_target_weights(vol, target_vol=0.1, max_weight=1.5)


def test_cost_model_rate():
    assert CostModel().rate == pytest.approx(5e-4, abs=1e-15)
    assert CostModel(commission_bps=2.5, slippage_bps=7.5).rate == pytest.approx(1e-3, abs=1e-15)
    with pytest.raises(ValueError):
        CostModel(commission_bps=-1.0)


def test_invalid_inputs_are_rejected():
    prices = _prices([100] * 5, [100] * 5)
    with pytest.raises(ValueError, match="no shorting"):
        run_backtest(prices, _weights(prices, [0.5, -0.1, 0.5, 0.5, 0.5]), ZERO_COST)
    with pytest.raises(ValueError, match="leverage"):
        run_backtest(prices, _weights(prices, [0.5, 1.2, 0.5, 0.5, 0.5]), ZERO_COST)
    with pytest.raises(ValueError, match="not sessions"):
        run_backtest(prices, pd.Series(0.5, index=pd.bdate_range("2030-01-01", periods=3)), ZERO_COST)
    with pytest.raises(ValueError, match="contiguous"):
        run_backtest(prices, _weights(prices, [0.5] * 5).iloc[[0, 2, 3]], ZERO_COST)
    bad = prices.copy()
    bad.iloc[2, bad.columns.get_loc("open")] = np.nan
    with pytest.raises(ValueError, match="finite and positive"):
        run_backtest(bad, _weights(prices, [0.5] * 5), ZERO_COST)
    with pytest.raises(ValueError):
        run_backtest(prices, _weights(prices, [0.5] * 5), ZERO_COST, rebalance_band=-0.1)
    with pytest.raises(ValueError):
        run_backtest(prices, _weights(prices, [0.5] * 5), ZERO_COST, initial_capital=0.0)


def test_backtest_on_a_sub_slice_uses_only_those_dates():
    prices = make_price_frame(n=50, seed=1)
    weights = pd.Series(0.5, index=prices.index[10:30])
    res = run_backtest(prices, weights, ZERO_COST)
    assert res.daily.index.equals(prices.index[10:30])
    assert res.daily.index.name == "date"
    # first fill at the open of the second backtest session, never earlier
    assert res.trades["date"].iloc[0] == prices.index[11]
    assert res.trades["price"].iloc[0] == prices["open"].iloc[11]
