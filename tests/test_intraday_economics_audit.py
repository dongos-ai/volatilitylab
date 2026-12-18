"""Validate economic aggregates offline and with an independent holdings-based replay."""

import json
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from src.intraday import ASSETS, MODELS, PLAN, STUDY
from src.intraday.economics import evaluate
from src.intraday.economics_audit import audit, cost_bounds, verify
from tests.test_intraday_economics import sample


def short_periods(config):
    config.setitem(PLAN, "start_test", "2023-01-01")
    config.setitem(PLAN, "transport", "2023-03-01")
    config.setitem(PLAN, "last_exclusive", "2023-04-01")


@pytest.fixture(scope="module")
def synthetic():
    n = 90 * 24
    rng = np.random.default_rng(923)
    bars = {}
    signals = {}
    for k, asset in enumerate(ASSETS):
        x = np.exp(rng.normal(0, 0.003, n).cumsum())
        goal = rng.uniform(0.2, 0.75, n - 1)
        goal[15] = 0
        b, f = sample(x, goal)
        f.loc[f.index.hour < 11, "state"] = "high"
        f["controls"] = f["controls"] * (1 + 0.01 * k)
        b.iloc[20, 1] = 0
        b = b.drop(index=b.index[21])
        bars[asset] = b
        signals[asset] = f
    with pytest.MonkeyPatch.context() as config:
        short_periods(config)
        return bars, signals, evaluate(bars, signals)


@pytest.fixture
def panel(synthetic, monkeypatch):
    short_periods(monkeypatch)
    return synthetic


def test_inventory_reproduces_every_timing_boundary_and_fee(panel):
    bars, signals, packet = panel
    verify(packet)
    audit(bars, signals, packet)


def test_flat_market_trading_has_zero_gross_risk_and_positive_cost(panel):
    bars = {k: b.assign(open=10.0) for k, b in panel[0].items()}
    signals = panel[1]
    packet = evaluate(bars, signals)
    audit(bars, signals, packet)
    gross, paid = packet["periods"]["primary"]["results"][:2]
    assert gross["mean"]["risk_pct"] == 0
    assert gross["mean"]["growth_per_risk"] is None
    assert paid["mean"]["return_pct"] < 0
    assert paid["mean"]["risk_pct"] > 0


def test_year_boundary_gap_assigns_the_return_to_entry_and_keeps_inventory(monkeypatch):
    monkeypatch.setitem(PLAN, "start_test", "2023-12-01")
    monkeypatch.setitem(PLAN, "transport", "2024-02-01")
    monkeypatch.setitem(PLAN, "last_exclusive", "2024-03-01")
    hours = pd.date_range("2023-12-01", "2024-03-01", freq="h", inclusive="left", tz="UTC")
    bar, f = sample(np.where(hours.year == 2023, 10.0, 15.0), [0.5] * (len(hours) - 1))
    bar.index = hours
    f.index = hours[:-1] - pd.Timedelta(hours=1)
    first_january = 31 * 24
    bar = bar.drop(hours[[0, 1, first_january - 1, first_january]])
    bars = dict.fromkeys(ASSETS, bar)
    signals = dict.fromkeys(ASSETS, f)
    packet = evaluate(bars, signals)
    audit(bars, signals, packet)
    primary = packet["periods"]["primary"]
    assert primary["availability"][ASSETS[0]]["first_fill_delay_hours"] == 2
    assert primary["availability"][ASSETS[0]]["longest_interval_hours"] == 3
    free = primary["results"][0]
    assert free["wealth"] == [1.25, 1.25]
    assert free["years"]["2023"]["return_pct"] == 25
    assert free["years"]["2024"]["return_pct"] == 0
    # The last December position earns the jump over the halt, through 01 UTC on 1 January.
    assert free["monthly_risk_pct"][0] == pytest.approx(25 * np.sqrt(8760 / (first_january + 1)))
    assert free["monthly_risk_pct"][1] == 0
    assert packet["periods"]["transport"]["hours"] == 29 * 24 - 1


def test_public_fee_grid_and_calendar_reconcile():
    packet = json.loads((STUDY / "evidence" / "economics.json").read_bytes())
    verify(packet)
    # The initial year's mean return reconciles exactly to the year-end mean wealth.
    packet["periods"]["primary"]["results"][0]["years"]["2023"]["return_pct"] += 0.1
    with pytest.raises(ValueError, match="initial year"):
        verify(packet)


def test_zero_cost_accounts_alone_bracket_the_historical_cash_crossing():
    packet = json.loads((STUDY / "evidence" / "economics.json").read_bytes())
    accounts = packet["periods"]["primary"]["results"]
    gross = next(r for r in accounts if r["model"] == "reversal" and r["bps"] == 0)
    assert cost_bounds(gross, 4.668)[0] > 0
    assert cost_bounds(gross, 4.673)[1] < 0
    lo, hi = cost_bounds(gross, 5)
    assert -4.321 < lo < hi < -4.256
    for period in packet["periods"].values():
        zero = {r["model"]: r for r in period["results"] if r["bps"] == 0}
        for row in period["results"]:
            lo, hi = cost_bounds(zero[row["model"]], row["bps"])
            assert lo <= row["mean"]["return_pct"] <= hi


@pytest.mark.parametrize("cost", [-1, 26, True, np.inf, np.nan])
def test_bounds_only_use_zero_cost_rows_within_the_stress_range(panel, cost):
    free, paid = panel[2]["periods"]["primary"]["results"][:2]
    with pytest.raises(ValueError, match="fee sensitivity"):
        cost_bounds(free, cost)
    with pytest.raises(ValueError, match="zero-cost reference"):
        cost_bounds(paid, 1)


def test_reject_resealed_zero_cost_turnover_with_all_paid_rows_intact(panel):
    packet = deepcopy(panel[2])
    period = packet["periods"]["primary"]
    row = period["results"][0]
    # Raise turnover consistently in the market accounts, cross section and calendar.
    step = 8760 / period["hours"]
    for cell in (*row["markets"].values(), row["mean"]):
        cell["turnover"] += 1
        cell["annual_turnover"] += step
    row["years"]["2023"]["annual_turnover"] += step
    with pytest.raises(ValueError, match="rebalance size"):
        verify(packet)


@pytest.mark.parametrize(
    "fault",
    [
        "order",
        "market",
        "missing",
        "calendar",
        "future",
        "band",
        "raw",
        "monthly",
        "mean",
        "weights",
        "fees",
        "nan",
        "passive",
        "annual",
        "duration",
        "regime",
        "growth",
        "fee_type",
        "inverted",
        "monthly_risk",
        "cash_path",
        "unit_path",
        "fee_grid",
        "impossible_fees",
        "passive_fees",
        "cash_regime",
        "clock_gap",
        "growth_in_cash",
        "too_small_drawdown",
        "worst_month",
    ],
)
def test_reject_corrupted_public_claims(panel, fault):
    packet = deepcopy(panel[2])
    p = packet["periods"]["primary"]
    row = p["results"][2]
    first = row["markets"][ASSETS[0]]
    if fault == "order":
        p["results"].reverse()
    elif fault == "market":
        del row["markets"][ASSETS[1]]
    elif fault == "missing":
        p["availability"][ASSETS[0]]["missing_opens"] += 1
    elif fault == "calendar":
        p["months"][1] = "2024-01"
    elif fault == "future":
        p["terminal"] = "2023-03-01T00:00:00+00:00"
    elif fault == "band":
        p["band"] = p["band"][:-1]
    elif fault == "raw":
        row["raw_prices"] = ["private"]
    elif fault == "monthly":
        row["monthly_gap_pp"][0] += 0.01
    elif fault == "mean":
        row["mean"]["risk_pct"] += 0.01
    elif fault == "weights":
        first["turnover"] += 0.5
    elif fault == "fees":
        first["fee_drag_pp"] += 0.01
        row["mean"]["fee_drag_pp"] += 0.0025
    elif fault == "nan":
        row["wealth"][0] = np.nan
    elif fault == "passive":
        p["results"][-1]["markets"][ASSETS[0]]["return_pct"] = 1
    elif fault == "annual":
        row["years"]["2023"]["risk_pct"] += 0.2
    elif fault == "duration":
        p["hours"] -= 1
    elif fault == "regime":
        first["ordinary_risk_pct"] = -1
    elif fault == "growth":
        first["growth_per_risk"] += 0.2
        row["mean"]["growth_per_risk"] += 0.05
    elif fault == "fee_type":
        p["results"][1]["bps"] = True
    elif fault == "inverted":
        row["wealth"][0] = p["results"][0]["wealth"][0] + 0.1
    elif fault == "monthly_risk":
        row["monthly_risk_pct"][0] += 250
    elif fault == "cash_path":
        p["results"][-1]["wealth"][0] = 0.9
    elif fault == "unit_path":
        p["results"][-6]["wealth"][0] *= 0.99
    elif fault == "fee_grid":
        packet["one_way_bps"][0] = False
    elif fault == "impossible_fees":
        first["fees_paid_pct"] += 100
        row["mean"]["fees_paid_pct"] += 25
    elif fault == "passive_fees":
        unit = p["results"][-6]
        unit["markets"][ASSETS[0]]["fees_paid_pct"] += 0.0001
        unit["mean"]["fees_paid_pct"] += 0.000025
    elif fault == "cash_regime":
        cash = p["results"][-1]
        cash["markets"][ASSETS[0]]["high_risk_pct"] = 2.0
        cash["mean"]["high_risk_pct"] = 0.5
    elif fault == "clock_gap":
        p["availability"][ASSETS[0]]["longest_interval_hours"] = 1
    elif fault == "growth_in_cash":
        cash = p["results"][-1]
        cash["markets"][ASSETS[0]]["growth_per_risk"] = 0.0
    elif fault == "too_small_drawdown":
        losing = p["results"][4]
        assert losing["markets"][ASSETS[0]]["return_pct"] < 0
        for market in (*losing["markets"].values(), losing["mean"]):
            market["max_drawdown_pct"] = 0
    elif fault == "worst_month":
        for market in (*row["markets"].values(), row["mean"]):
            market["worst_month_gap_pp"] = market["monthly_gap_pp"]
    with pytest.raises(ValueError):
        verify(packet)


@pytest.mark.parametrize(
    "fault",
    [
        "price",
        "missing_bar",
        "market_forecast",
        "path",
        "market_offset",
        "state",
        "fit",
        "count",
        "missing",
        "scope",
    ],
)
def test_replay_uses_independent_source_records(panel, fault):
    bars = {k: b.copy() for k, b in panel[0].items()}
    signals = {k: f.copy() for k, f in panel[1].items()}
    packet = deepcopy(panel[2])
    if fault == "price":
        bars[ASSETS[0]].iloc[10, 0] *= 1.15
    elif fault == "fit":
        f = signals[ASSETS[0]]
        f["fit"] = f.index + pd.Timedelta(minutes=1)
    elif fault == "count":
        bars[ASSETS[0]]["trades"] = bars[ASSETS[0]]["trades"] * 0.5
    elif fault == "missing":
        signals[ASSETS[0]].iloc[1, 1] = np.nan
    elif fault == "scope":
        del bars[ASSETS[-1]]
    elif fault == "missing_bar":
        bars[ASSETS[0]] = bars[ASSETS[0]].drop(bars[ASSETS[0]].index[5])
    elif fault == "market_forecast":
        signals[ASSETS[0]].loc[signals[ASSETS[0]].index[45], list(MODELS)] = 0.05
    elif fault == "state":
        signals[ASSETS[0]].loc[signals[ASSETS[0]].index[45], "state"] = "high"
    elif fault == "market_offset":
        row = packet["periods"]["primary"]["results"][0]
        row["markets"][ASSETS[0]]["high_risk_pct"] += 0.25
        row["markets"][ASSETS[1]]["high_risk_pct"] -= 0.25
        verify(packet)
    elif fault == "path":
        packet["periods"]["primary"]["results"][0]["wealth"][0] += 0.0001
        verify(packet)
    with pytest.raises(ValueError):
        audit(bars, signals, packet)
