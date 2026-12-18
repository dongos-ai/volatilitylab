"""Independent checks of the separate intraday risk-budget experiment."""

import json

import numpy as np
import pandas as pd
import pytest

from src.intraday import ASSETS, MODELS, PLAN
from src.intraday.economics import _account, _schedule, _targets, evaluate

START = pd.Timestamp("2023-01-01", tz="UTC")
HOUR = pd.Timedelta(hours=1)


def sample(prices, goals):
    grid = pd.date_range(START, periods=len(prices), freq="h")
    bars = pd.DataFrame({"open": prices, "trades": 1}, index=grid)
    values = np.array([(0.30 / w) ** 2 if w else np.nan for w in goals])
    signal = pd.DataFrame({m: values for m in MODELS}, index=grid[:-1] - HOUR)
    signal["state"] = "ordinary"
    signal["y"] = np.nan
    return bars, signal


def run(bars, signal, *, model="reversal", bps=5, band=0.0):
    data = _schedule(bars, signal, START, bars.index[-1])
    return _account(data.price, _targets(data, model, band), bps)


def test_initial_and_terminal_fees_are_self_financed_even_at_unit_weight():
    bars, signal = sample([10.0, 20.0, 30.0], [1, 1])
    signal.loc[:, list(MODELS)] = 0.001
    a = run(bars, signal, bps=25)
    c = 0.0025
    np.testing.assert_allclose(a.turnover, [1 / (1 + c), 0, 1])
    np.testing.assert_allclose(a.before, [1, 2 / (1 + c), 3 / (1 + c)])
    assert a.after[-1] == pytest.approx(3 * (1 - c) / (1 + c))
    assert a.weight.tolist() == [1, 1, 0]
    assert np.prod(1 + a.returns) == pytest.approx(a.after[-1])
    np.testing.assert_array_equal(run(bars, signal, model="cash").after, 1)


def test_drift_requires_a_sale_at_constant_weight():
    bars, signal = sample([10.0, 20.0, 30.0], [0.5, 0.5])
    a = run(bars, signal, bps=0)
    np.testing.assert_allclose(a.after, [1, 1.5, 1.875])
    np.testing.assert_allclose(a.turnover, [0.5, 1 / 6, 0.6])
    assert a.returns.tolist() == pytest.approx([0.5, 0.25])


def test_gap_keeps_inventory_and_applies_latest_eligible_signal():
    bars, signal = sample([10.0, 20.0, 100.0, 40.0, 35.0], [0.4, 0.9, 0.15, 0.6])
    bars.loc[bars.index[2], "trades"] = 0
    bars = bars.drop(bars.index[1])
    schedule = _schedule(bars, signal, START, bars.index[-1])
    assert schedule.availability["missing_opens"] == schedule.availability["zero_trade_opens"] == 1
    a = run(bars, signal, bps=0)
    np.testing.assert_allclose(a.weight, [0.4, 0.6, 0])
    assert a.returns[0] == pytest.approx(0.4 * 3)
    assert a.returns[1] == pytest.approx(0.6 * (-5 / 40))
    # Two hours of cash while waiting for the first available print.
    b = run(bars.iloc[1:], signal, bps=0)
    np.testing.assert_allclose(b.after, [1, 0.925])


def test_missing_signal_forces_exit_and_an_exit_is_never_suppressed():
    bars, signal = sample([100.0, 100.0, 25.0, 50.0, 45.0], [0.02, 0, 0.4, 0.39])
    a = run(bars, signal, bps=0, band=0.05)
    assert a.weight[0] == pytest.approx(0.02)
    assert a.weight[1] == 0
    assert a.returns[1] == 0
    assert a.weight[2] == pytest.approx(0.4)
    assert a.weight[-1] == 0
    # A passive comparator remains invested even when no forecast is available.
    b = run(bars, signal, bps=0, model="unit")
    np.testing.assert_allclose(b.weight, [1, 1, 1, 1, 0])


def test_drift_band_holds_units_until_drift_exceeds_limit():
    bars, signal = sample([100.0, 102.0, 105.0, 145.0, 108.0], [0.5] * 4)
    a = run(bars, signal, band=0.05)
    np.testing.assert_allclose(a.turnover[1:3], 0, atol=1e-14)
    assert a.weight[2] == pytest.approx(105 / 205)
    assert a.weight[3] == pytest.approx(0.5)
    assert a.turnover[3] > 0.05


def test_no_trade_band_includes_exact_endpoints_only():
    bars, f = sample([1.0] * 5, [0.50, 0.55, 0.45, 0.550001])
    result = run(bars, f, band=0.05)
    np.testing.assert_array_equal(result.turnover[1:3], [0.0, 0.0])
    assert result.turnover[3] > 0.04


def test_trading_ignores_targets_and_initial_entry_cannot_earn_old_returns():
    bars, signal = sample([10.0, 50.0, 30.0, 40.0], [0, 0.4, 0.5])
    a = run(bars, signal, bps=0)
    assert a.returns[0] == 0
    assert a.returns[1] == pytest.approx(-0.16)
    later = signal.copy()
    later["y"] = [1.2, np.inf, 500]
    np.testing.assert_array_equal(run(bars, later, bps=0).after, a.after)
    later.iloc[2, : len(MODELS)] = 0.8
    changed = bars.copy()
    changed.iloc[3, 0] = 1e6
    b = run(changed, later, bps=0)
    np.testing.assert_array_equal(a.after[:2], b.after[:2])
    np.testing.assert_array_equal(a.before[:3], b.before[:3])


@pytest.mark.parametrize(
    "failure", ["terminal", "inf", "negative", "duplicate", "clock", "mismatch", "count", "coverage", "fit"]
)
def test_bad_inputs_fail_closed(failure):
    bars, signal = sample([10.0, 11.0, 12.0, 14.0], [0.3, 0.4, 0.5])
    if failure == "terminal":
        bars.iloc[-1, 1] = 0
    elif failure == "inf":
        signal.iloc[0, 0] = np.inf
    elif failure == "negative":
        bars.iloc[1, 0] = -1
    elif failure == "duplicate":
        bars = pd.concat([bars, bars.tail(1)])
    elif failure == "clock":
        signal.index = signal.index.tz_localize(None)
    elif failure == "mismatch":
        signal.iloc[0, 0] = np.nan
    elif failure == "count":
        bars["trades"] = 0.5
    elif failure == "coverage":
        signal = signal.iloc[1:]
    elif failure == "fit":
        signal["fit"] = signal.index + HOUR
    with pytest.raises(ValueError):
        run(bars, signal)


def inventory(prices, requested, bps, band):
    """Solve the post-trade budget equation for cash and shares by bisection."""
    fee = bps / 1e4
    cash, units = 1.0, 0.0
    values = []
    for price, w in zip(prices, requested, strict=True):
        old = units * price + cash
        drift = units * price / old
        if units and w > 0 and abs(w - drift) <= band:
            values.append((old, 0.0))
            continue
        # Given a tentative remaining equity, desired notional = w * equity.
        lo, hi = 0.0, old
        for _ in range(58):
            mid = (lo + hi) * 0.5
            cost = fee * abs(w * mid - units * price)
            if mid + cost > old:
                hi = mid
            else:
                lo = mid
        new_units = w * lo / price
        change = (new_units - units) * price
        cash -= change + fee * abs(change)
        units = new_units
        assert cash >= -1e-12 and units >= 0
        values.append((cash + units * price, abs(change) / old))
    return np.asarray(values)


@pytest.mark.parametrize("bps", PLAN["one_way_bps"])
@pytest.mark.parametrize("band", [0, 0.05])
def test_random_paths_match_independent_inventory_ledger(bps, band):
    rng = np.random.default_rng(93)
    prices = np.exp(rng.normal(0, 0.19, 500).cumsum())
    goals = np.clip(rng.normal(0.5, 0.4, 499), 0, 1)
    bars, signal = sample(prices, goals)
    a = run(bars, signal, bps=bps, band=band)
    ref = inventory(prices.tolist(), [*goals.tolist(), 0], bps, band)
    np.testing.assert_allclose(a.after, ref[:, 0], atol=2e-12, rtol=2e-12)
    np.testing.assert_allclose(a.turnover, ref[:, 1], atol=2e-12, rtol=2e-12)


def test_report_retains_every_fee_model_and_market_without_distributing_raw_data(monkeypatch):
    monkeypatch.setitem(PLAN, "start_test", "2023-01-01")
    monkeypatch.setitem(PLAN, "transport", "2023-02-01")
    monkeypatch.setitem(PLAN, "last_exclusive", "2023-03-01")
    n = 59 * 24
    prices = 100 * np.exp(np.sin(np.arange(n) * 0.2) * 0.05)
    bars, signal = sample(prices, [0.5] * (n - 1))
    signal.loc[signal.index.hour < 6, "state"] = "high"
    data = {s: bars for s in ASSETS}
    pred = {s: signal for s in ASSETS}
    result = evaluate(data, pred)
    json.dumps(result, allow_nan=False)
    assert result["target_vol"] == 0.3
    assert list(result["periods"]) == ["primary", "transport"]
    for p in result["periods"].values():
        assert len(p["results"]) == len(PLAN["one_way_bps"]) * (len(MODELS) + 2)
        assert len(p["band"]) == len(MODELS)
        for row in p["results"]:
            assert set(row["markets"]) == set(ASSETS)
            assert len(row["wealth"]) == len(p["months"]) == 1
            mean = row["mean"]
            assert row["wealth"][-1] == pytest.approx(1 + mean["return_pct"] / 100)
            assert mean["fee_drag_pp"] >= -1e-10
            assert mean["risk_gap_pp"] == pytest.approx(abs(30 - mean["risk_pct"]))
            if row["model"] == "cash":
                assert mean["risk_pct"] == 0 and mean["turnover"] == 0
                assert mean["growth_per_risk"] is None
            if row["model"] == "unit" and row["bps"] == 0:
                mask = (bars.index >= pd.Timestamp(p["start"])) & (bars.index <= pd.Timestamp(p["terminal"]))
                path = prices[mask]
                assert row["wealth"][-1] == pytest.approx(path[-1] / path[0])
                assert mean["max_drawdown_pct"] == pytest.approx(
                    100 * (1 - (path / np.maximum.accumulate(path)).min())
                )
            if row["model"] == "reversal" and row["bps"] == 5:
                assert mean["fee_drag_pp"] > 0
                assert p["band"][-1]["mean"]["turnover"] < mean["turnover"]
    with pytest.raises(ValueError):
        evaluate({}, pred)
