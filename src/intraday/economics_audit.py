"""Independent checks of risk and cost claims, without importing the allocation engine.

verify() uses public summaries only. audit() additionally reconstructs every fill
from the forecast clock and minute data with a cash-and-inventory recurrence.
"""

from __future__ import annotations

import math
from statistics import fmean

import numpy as np
import pandas as pd

from . import ANNUAL, ASSETS, MODELS, PLAN

_CLOCKS = (("primary", "start_test", "transport"), ("transport", "transport", "last_exclusive"))
_BOOKS = (*MODELS, "unit", "cash")
_YEAR = {"return_pct", "risk_pct", "risk_gap_pp", "annual_turnover"}
_ALL = _YEAR | {
    "turnover",
    "max_drawdown_pct",
    "fees_paid_pct",
    "fee_drag_pp",
    "growth_per_risk",
    "high_risk_pct",
    "ordinary_risk_pct",
    "monthly_gap_pp",
    "worst_month_gap_pp",
}
_HOUR = pd.Timedelta(hours=1)


def _require(ok, field):
    if not ok:
        raise ValueError(f"economic evidence mismatch in {field}")


def _fields(row, keys):
    _require(isinstance(row, dict) and set(row) == set(keys), "schema")


def _num(n):
    return type(n) in (float, int) and math.isfinite(n)


def _match(a, b, field):
    if a is None or b is None:
        _require(a is None and b is None, field)
    else:
        _require(_num(a) and _num(b) and math.isclose(a, b, abs_tol=2e-7, rel_tol=1e-10), field)


def _metrics(row, fields):
    _fields(row, fields)
    for key, value in row.items():
        if key in ("growth_per_risk", "ordinary_risk_pct", "high_risk_pct") and value is None:
            continue
        _require(_num(value) and (key in ("return_pct", "growth_per_risk") or value >= 0), key)
    risk, target = row["risk_pct"], 100 * PLAN["target_vol"]
    _require(row["return_pct"] > -100, "nonpositive terminal wealth")
    _require(abs(risk - target) - 2e-8 <= row["risk_gap_pp"] <= risk + target + 2e-8, "target error")


def _bounds(gross, turnover, cost):
    # Each trade contributes −c times an integral of 1 / (1 ± c*x)
    # over an interval inside [0, 1] of length |requested − drifted|.
    # Expand for the eight-place rounding of published inputs.
    padding = 1e-8
    low = max(0, gross - padding) * math.exp(-cost * (turnover + padding) / (1 - cost))
    high = (gross + padding) * math.exp(-cost * max(0, turnover - padding) / (1 + cost))
    return low, high


def cost_bounds(free: dict, bps: float) -> tuple[float, float]:
    """Bound mean cumulative return (%) from a verified, unbanded zero-cost row.

    Applies only when changing the one-way fee leaves each target weight unchanged.
    This is an algebraic interval for a fixed path, with no sampling interpretation.
    """
    _require(_num(bps) and 0 <= bps <= max(PLAN["one_way_bps"]), "fee sensitivity")
    _require(type(free.get("bps")) is int and free["bps"] == 0, "zero-cost reference")
    _fields(free["markets"], ASSETS)
    bounds = [
        _bounds(100 + row["return_pct"], row["turnover"], bps / 10000) for row in free["markets"].values()
    ]
    return fmean(x for x, _ in bounds) - 100, fmean(y for _, y in bounds) - 100


def _check_row(row, period, zero):
    _fields(row, ("model", "bps", "markets", "years", "wealth", "monthly_risk_pct", "monthly_gap_pp", "mean"))
    _fields(row["markets"], ASSETS)
    _fields(row["years"], {m[:4] for m in period["months"]})
    _metrics(row["mean"], _ALL)
    for annual in row["years"].values():
        _metrics(annual, _YEAR)
    if len(row["years"]) == 1:
        for k in _YEAR:
            _match(next(iter(row["years"].values()))[k], row["mean"][k], k)
    for key in ("wealth", "monthly_risk_pct", "monthly_gap_pp"):
        values = row[key]
        _require(
            isinstance(values, list)
            and len(values) == len(period["months"])
            and all(_num(x) and x >= 0 for x in values),
            key,
        )
    _require(min(row["wealth"]) > 0, "wealth")
    _match(row["wealth"][-1], 1 + row["mean"]["return_pct"] / 100, "terminal wealth")
    # The first year's sleeves all start at par. Subsequent years inherit
    # different capital in each market, so averaging does not commute with compounding.
    first_year = period["months"][0][:4]
    end = sum(m.startswith(first_year) for m in period["months"]) - 1
    _match(row["wealth"][end], 1 + row["years"][first_year]["return_pct"] / 100, "initial year")
    _match(fmean(row["monthly_gap_pp"]), row["mean"]["monthly_gap_pp"], "monthly error")
    _require(max(row["monthly_gap_pp"]) <= row["mean"]["worst_month_gap_pp"] + 1e-8, "worst monthly error")
    c = row["bps"] / 10000
    for i, (risk, gap) in enumerate(zip(row["monthly_risk_pct"], row["monthly_gap_pp"], strict=True)):
        target = 100 * PLAN["target_vol"]
        _require(abs(risk - target) - 2e-8 <= gap <= risk + target + 2e-8, "monthly risk")
        if row["model"] == "cash":
            _match(row["wealth"][i], 1, "cash path")
            _match(risk, 0, "cash risk")
        if row["model"] == "unit":
            scale = (1 - c if i == len(row["wealth"]) - 1 else 1) / (1 + c)
            _match(row["wealth"][i], zero["wealth"][i] * scale, "passive wealth")
    for market, metrics in row["markets"].items():
        _metrics(metrics, _ALL)
        _match(
            metrics["risk_gap_pp"], abs(metrics["risk_pct"] - 100 * PLAN["target_vol"]), "market target error"
        )
        _match(metrics["annual_turnover"] * period["hours"] / ANNUAL, metrics["turnover"], "turnover")
        growth = metrics["growth_per_risk"]
        risk = metrics["risk_pct"]
        _require((growth is None) == (risk == 0), "undefined growth")
        if growth is not None:
            # Bound log identity error from eight-place rounding, including near-total losses.
            years = period["hours"] / ANNUAL
            nav = 1 + metrics["return_pct"] / 100
            tol = 2e-7 + 1e-8 * (1 / nav + years * (abs(growth) + risk))
            _require(abs(growth * risk * years - 100 * math.log(nav)) <= tol, "growth per risk")
        _require(
            -metrics["return_pct"] - 1e-8 <= metrics["max_drawdown_pct"] <= 100
            and metrics["worst_month_gap_pp"] >= metrics["monthly_gap_pp"],
            "drawdown or monthly error",
        )
        net = 100 + metrics["return_pct"]
        gross = net + metrics["fee_drag_pp"]
        v = metrics["turnover"]
        _require(v <= period["availability"][market]["observed_intervals"] + 1, "trade capacity")
        # All marks are at least 1-D and at most terminal/(1-D), where D is maximum drawdown.
        # Fees use pre-trade capital, whereas terminal drag includes the cost of lost returns.
        retained = max(0, 1 - (metrics["max_drawdown_pct"] + 1e-8) / 100)
        fees = metrics["fees_paid_pct"]
        _require(
            fees + 2e-7 >= 100 * retained * c * v and fees * retained <= (net + 1e-8) * c * (v + 1e-8) + 2e-7,
            "fees paid",
        )
        if zero is not None:
            free = zero["markets"][market]
            _match(gross, 100 + free["return_pct"], "fee attribution")
            v0 = free["turnover"]
            _require(v0 / (1 + c) - 2e-7 <= v <= v0 / (1 - c) + 2e-7, "rebalance size")
            lo, hi = _bounds(100 + free["return_pct"], v0, c)
            _require(lo - 2e-7 <= net <= hi + 2e-7, "gross turnover bound")
        # For each trade x in [0,1], c*x <= -log(1-c*x) <= -x*log(1-c).
        # Exponentiate the bounds to avoid amplifying rounding near a total loss.
        _require(
            gross * math.exp((v + 1e-8) * math.log1p(-c)) - 2e-7
            <= net
            <= gross * math.exp(-(v - 1e-8) * c) + 2e-7,
            "trading friction",
        )
        if row["model"] == "unit":
            _match(v, 1 + 1 / (1 + c), "passive turnover")
            _match(net, gross * (1 - c) / (1 + c), "passive liquidation")
            _match(fees, c * (100 + gross) / (1 + c), "passive fees")
        if row["model"] == "cash":
            for k in (
                "turnover",
                "return_pct",
                "fees_paid_pct",
                "risk_pct",
                "max_drawdown_pct",
                "ordinary_risk_pct",
                "high_risk_pct",
            ):
                if metrics[k] is not None:
                    _match(metrics[k], 0, "cash")
        if not c:
            _match(metrics["fees_paid_pct"], 0, "zero fees")
    for key, value in row["mean"].items():
        cells = [d[key] for d in row["markets"].values()]
        _match(value, None if None in cells else fmean(cells), key)


def verify(packet: dict) -> None:
    """Validate panel coverage, fee bounds, passive comparators and cross-sectional arithmetic."""
    _fields(packet, ("target_vol", "one_way_bps", "band_pp", "band_bps", "periods"))
    _require(
        packet["one_way_bps"] == PLAN["one_way_bps"]
        and all(type(n) is int for n in packet["one_way_bps"])
        and packet["target_vol"] == PLAN["target_vol"]
        and packet["band_pp"] == 5
        and packet["band_bps"] == 5,
        "settings",
    )
    _fields(packet["periods"], ("primary", "transport"))
    for key, left, right in _CLOCKS:
        period = packet["periods"][key]
        _fields(period, ("start", "terminal", "hours", "months", "availability", "results", "band"))
        a, b = pd.Timestamp(PLAN[left], tz="UTC"), pd.Timestamp(PLAN[right], tz="UTC") - _HOUR
        hours = int((b - a) // _HOUR)
        months = pd.date_range(a, b, freq="MS").strftime("%Y-%m").tolist()
        _require(
            period["start"] == a.isoformat()
            and period["terminal"] == b.isoformat()
            and period["months"] == months
            and period["hours"] == hours,
            "calendar",
        )
        _fields(period["availability"], ASSETS)
        for v in period["availability"].values():
            _fields(
                v,
                (
                    "missing_opens",
                    "zero_trade_opens",
                    "observed_intervals",
                    "first_fill_delay_hours",
                    "longest_interval_hours",
                    "cash_fallbacks",
                    "missing_signals",
                ),
            )
            _require(all(type(n) is int and n >= 0 for n in v.values()), "observation count")
            gaps = v["missing_opens"] + v["zero_trade_opens"]
            _require(
                0 < v["observed_intervals"] == hours - gaps
                and v["first_fill_delay_hours"] <= gaps
                and 1 <= v["longest_interval_hours"] <= 1 + gaps - v["first_fill_delay_hours"]
                and v["observed_intervals"] * v["longest_interval_hours"]
                >= hours - v["first_fill_delay_hours"]
                and 0 <= v["missing_signals"] - v["cash_fallbacks"] <= gaps
                and v["cash_fallbacks"] <= v["observed_intervals"],
                "observation coverage",
            )
        for kind, models, costs in (("results", _BOOKS, PLAN["one_way_bps"]), ("band", MODELS, [5])):
            entries = period[kind]
            expected = [(m, c) for m in models for c in costs]
            _require(isinstance(entries, list) and len(entries) == len(expected), "account count")
            zero = previous = None
            for entry, (model, bps) in zip(entries, expected, strict=True):
                _require(
                    isinstance(entry, dict)
                    and entry.get("model") == model
                    and type(entry.get("bps")) is int
                    and entry["bps"] == bps,
                    "account order",
                )
                if bps == 0:
                    zero = entry
                _check_row(entry, period, zero)
                if previous is not None and previous["model"] == model:
                    for low, high in zip(previous["wealth"], entry["wealth"], strict=True):
                        _require(low >= high, "cost sensitivity")
                previous = entry


def _ledger(prices, requests, bps, band):
    """Recover shares and cash directly. No precomputed weights, drift ratios or signed trade formula."""
    cash, units = 1.0, 0.0
    fees = peak_loss = 0.0
    peak = 1.0
    wealth = []
    turnover = []
    cost = bps / 10000
    for px, target in zip(prices, requests, strict=True):
        held = units * px
        start = held + cash
        peak = max(peak, start)
        wealth.append(start)
        if band and units > 0 and target > 0 and abs(held / start - target) <= band + 1e-12:
            new_units = units
        else:
            # Solve V_post = V_pre - c * |target * V_post - held| by contraction.
            # At most 0.0025 per iteration under this protocol.
            budget = start
            if bps:
                for _ in range(7):
                    budget = start - cost * abs(target * budget - held)
            new_units = target * budget / px
        trade = (new_units - units) * px
        fee = cost * abs(trade)
        fees += fee
        turnover.append(abs(trade) / start)
        units = new_units
        cash -= trade + fee
        _require(cash >= -1e-12 * start and units >= 0, "borrowed funds")
        peak_loss = max(peak_loss, 1 - (cash + units * px) / peak)
    _require(units == 0 and cash > 0, "terminal inventory")
    wealth[-1] = cash
    return np.asarray(wealth), np.asarray(turnover), fees, peak_loss


def _inputs(bars, forecasts, period, market):
    grid = pd.date_range(period["start"], period["terminal"], freq="h")
    f = forecasts.loc[:, [*MODELS, "state"]].copy()
    f.index = f.index + pd.Timedelta(hours=PLAN["embargo_hours"])
    _require(grid[:-1].isin(f.index).all(), "forecast coverage")
    if "fit" in forecasts:
        fits = forecasts["fit"].reindex(grid[:-1] - PLAN["embargo_hours"] * _HOUR)
        _require((fits <= fits.index).all(), "future fit")
    selected = f.loc[grid[:-1]]
    eligible = selected[list(MODELS)].to_numpy(dtype=float)
    available = np.isfinite(eligible) & (eligible > 0)
    _require((available.all(axis=1) | np.isnan(eligible).all(axis=1)).all(), "forecast validity")
    _require(selected.state.isin(["high", "ordinary", "unknown"]).all(), "risk state")
    opens = bars[["open", "trades"]].reindex(grid)
    records = opens.loc[grid.isin(bars.index)]
    _require(
        np.isfinite(records.to_numpy(dtype=float)).all()
        and records.open.gt(0).all()
        and records.trades.ge(0).all()
        and records.trades.mod(1).eq(0).all(),
        "opening records",
    )
    fill = opens.trades.gt(0)
    live = opens.index[fill]
    _require(len(live) >= 2 and live[-1] == grid[-1], "terminal price")
    signal = f.reindex(live[:-1])
    missing = f.reindex(grid[:-1])[MODELS[0]].isna()
    lengths = np.diff((live - grid[0]) // _HOUR)
    waiting = int((live[0] - grid[0]) // _HOUR)
    expected = {
        "missing_opens": int(opens.trades.isna().sum()),
        "zero_trade_opens": int(opens.trades.eq(0).sum()),
        "observed_intervals": len(signal),
        "cash_fallbacks": int(signal[MODELS[0]].isna().sum()),
        "first_fill_delay_hours": waiting,
        "longest_interval_hours": int(lengths.max()),
        "missing_signals": int(missing.sum()),
    }
    _require(period["availability"][market] == expected, "trade calendar")
    return opens.open.loc[live].astype(float).tolist(), signal, lengths, waiting


def _replay(info, row, has_band):
    prices, f, lengths, waiting = info
    name = row["model"]
    if name in MODELS:
        goals = [
            min(1.0, PLAN["target_vol"] / math.sqrt(x)) if math.isfinite(x) else 0.0 for x in f[name].tolist()
        ]
    else:
        goals = [float(name == "unit")] * len(f)
    goals.append(0.0)
    band = 0.05 if has_band else 0
    nav, trades, fees, loss = _ledger(prices, goals, row["bps"], band)
    sq = (np.diff(nav) / nav[:-1]) ** 2
    target = 100 * PLAN["target_vol"]
    elapsed = lengths.copy()
    elapsed[0] += waiting
    annual = ANNUAL / elapsed.sum()
    risk = 100 * math.sqrt(annual * sq.sum())
    stats = {
        "return_pct": 100 * (nav[-1] - 1),
        "fees_paid_pct": 100 * fees,
        "risk_pct": risk,
        "max_drawdown_pct": 100 * loss,
        "turnover": trades.sum(),
        "growth_per_risk": math.log(nav[-1]) * annual * 100 / risk if round(risk, 8) else None,
    }
    if has_band:
        free = _ledger(prices, goals, 0, band)[0]
        stats["fee_drag_pp"] = 100 * (free[-1] - nav[-1])
    for state in ("ordinary", "high"):
        mask = f.state.to_numpy() == state
        hours = lengths[mask].sum()
        stats[state + "_risk_pct"] = 100 * math.sqrt(ANNUAL * sq[mask].sum() / hours) if hours else None
    trades[-2] += trades[-1]
    table = pd.DataFrame(
        {"elapsed": elapsed, "sq": sq, "turnover": trades[:-1], "nav": nav[1:]}, index=f.index
    )
    monthly = table.groupby(pd.Grouper(freq="MS"))
    month = monthly.sum()
    m_risk = 100 * np.sqrt(ANNUAL * month.sq / month.elapsed)
    gap = (m_risk - target).abs()
    stats["monthly_gap_pp"] = gap.mean()
    stats["worst_month_gap_pp"] = gap.max()
    yearly = table.groupby(pd.Grouper(freq="YS"))
    year = yearly.sum()
    levels = np.r_[1.0, yearly.nav.last()]
    returns = 100 * np.diff(levels) / levels[:-1]
    yearly_risk = 100 * np.sqrt(ANNUAL * year.sq / year.elapsed)
    year_result = pd.DataFrame(
        {
            "return_pct": returns,
            "risk_pct": yearly_risk,
            "risk_gap_pp": (yearly_risk - target).abs(),
            "annual_turnover": ANNUAL * year.turnover / year.elapsed,
        }
    )
    monthly_paths = {"wealth": monthly.nav.last(), "monthly_risk_pct": m_risk, "monthly_gap_pp": gap}
    return stats, year_result, monthly_paths


def audit(bars: dict[str, pd.DataFrame], forecasts: dict[str, pd.DataFrame], packet: dict) -> None:
    """Reconstruct the public report from source bars and the private hourly ledger."""
    verify(packet)
    _require(set(bars) == set(forecasts) == set(ASSETS), "account markets")
    for p in packet["periods"].values():
        info = {s: _inputs(bars[s], forecasts[s], p, s) for s in ASSETS}
        for kind in ("results", "band"):
            for row in p[kind]:
                annual = []
                paths = []
                for symbol in ASSETS:
                    stats, years, monthly = _replay(info[symbol], row, kind == "band")
                    for k, v in stats.items():
                        _match(row["markets"][symbol][k], float(v) if v is not None else None, k)
                    annual.append(years)
                    paths.append(monthly)
                avg_year = sum(annual) / len(annual)
                for y, cells in avg_year.iterrows():
                    for k, value in cells.items():
                        _match(row["years"][str(y.year)][k], float(value), k)
                for k in paths[0]:
                    avg = np.mean([m[k].to_numpy() for m in paths], axis=0)
                    _require(np.allclose(row[k], avg, atol=2e-7, rtol=1e-10), k)
