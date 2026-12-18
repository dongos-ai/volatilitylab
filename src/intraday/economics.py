"""Self-financing exposure experiments on the one-hour forecasts.

The independent sleeves start with one unit of cash. A single pass builds an
execution clock per market, without reading any realised variance labels.
See research/intraday/economics.md for the exact timing and return conventions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import ANNUAL, ASSETS, MODELS, PLAN
from .features import HOUR

BAND = 0.05
BAND_BPS = 5


@dataclass(frozen=True)
class _Schedule:
    times: pd.DatetimeIndex
    price: np.ndarray
    requests: dict[str, np.ndarray]
    state: np.ndarray
    elapsed: np.ndarray
    availability: dict[str, int]


@dataclass(frozen=True)
class _Path:
    weight: np.ndarray
    before: np.ndarray
    after: np.ndarray
    turnover: np.ndarray
    returns: np.ndarray


def _clock(index, unit):
    if (
        not isinstance(index, pd.DatetimeIndex)
        or str(index.tz) != "UTC"
        or index.empty
        or not index.is_monotonic_increasing
        or not index.is_unique
        or index.hasnans
        or not index.equals(index.floor(unit))
    ):
        raise ValueError("need ordered, unique UTC timestamps")


def _schedule(bars, forecasts, start, terminal):
    """The execution timestamp determines the requested signal even after a halt."""
    _clock(bars.index, "min")
    _clock(forecasts.index, "h")
    grid = pd.date_range(start, terminal, freq="h")
    if len(grid) < 2:
        raise ValueError("need a full holding interval")
    cutoffs = grid[:-1] - PLAN["embargo_hours"] * HOUR
    if not cutoffs.isin(forecasts.index).all():
        raise ValueError("missing forecast rows: provide the complete unfiltered ledger")
    signal = forecasts.loc[cutoffs]
    if "fit" in signal and (signal["fit"].isna().any() or (signal["fit"] > cutoffs).any()):
        raise ValueError("forecast uses a later refit")
    if not signal.state.isin(["high", "ordinary", "unknown"]).all():
        raise ValueError("invalid risk state")
    variance = signal[list(MODELS)].to_numpy(dtype=float)
    missing = np.isnan(variance)
    if not (missing == missing[:, :1]).all() or np.isinf(variance).any() or (variance <= 0).any():
        raise ValueError("invalid or unbalanced variance forecasts")
    goal = np.minimum(1.0, PLAN["target_vol"] / np.sqrt(np.where(missing, np.inf, variance)))

    locations = bars.index.get_indexer(grid)
    present = locations >= 0
    rows = bars.iloc[locations[present]]
    prices = rows.open.to_numpy(dtype=float)
    counts = rows.trades.to_numpy(dtype=float)
    if (
        not np.isfinite(prices).all()
        or (prices <= 0).any()
        or not np.isfinite(counts).all()
        or (counts < 0).any()
        or (counts != np.floor(counts)).any()
    ):
        raise ValueError("invalid price or trade count")
    traded = counts > 0
    marks = np.flatnonzero(present)[traded]
    if len(marks) < 2 or marks[-1] != len(grid) - 1:
        raise ValueError("missing terminal execution or no holding interval")
    active = marks[:-1]
    requests = {m: np.r_[goal[active, j], 0.0] for j, m in enumerate(MODELS)}
    requests["unit"] = np.r_[np.ones(len(active)), 0.0]
    requests["cash"] = np.zeros(len(marks))
    availability = {
        "missing_opens": int((~present).sum()),
        "zero_trade_opens": int((~traded).sum()),
        "missing_signals": int(missing[:, 0].sum()),
        "cash_fallbacks": int(missing[active, 0].sum()),
        "first_fill_delay_hours": int(marks[0]),
        "longest_interval_hours": int(np.diff(marks).max()),
        "observed_intervals": len(active),
    }
    return _Schedule(
        grid[marks], prices[traded], requests, signal.state.to_numpy()[active], np.diff(marks), availability
    )


def _targets(data, model, band):
    """A suppressed trade keeps the prior units and absorbs the new price move."""
    targets = data.requests[model]
    if band == 0:
        return targets
    if not 0 < band < 1:
        raise ValueError("invalid band")
    actual = targets.copy()
    for i, ratio in enumerate(data.price[1:] / data.price[:-1], 1):
        previous = actual[i - 1]
        if previous == 0 or targets[i] == 0:
            continue
        drift = previous * ratio / (1 - previous + previous * ratio)
        # Exact boundary weights can differ by a few ulps after converting variance.
        if abs(drift - targets[i]) <= band + 1e-12:
            actual[i] = drift
    return actual


def _account(price, weight, bps):
    """Exact post-fee weights. The drift ratio is independent of pre-trade capital."""
    if (
        price.ndim != 1
        or len(price) < 2
        or not np.isfinite(price).all()
        or (price <= 0).any()
        or weight.shape != price.shape
        or not np.isfinite(weight).all()
        or (weight < 0).any()
        or (weight > 1).any()
        or weight[-1] != 0
        or not 0 <= bps < 10_000
    ):
        raise ValueError("invalid exposure, terminal position, price or cost")
    c = bps / 10_000
    risky = weight[:-1] * (price[1:] / price[:-1])
    growth = (1 - weight[:-1]) + risky
    drift = np.r_[0.0, risky / growth]
    change = weight - drift
    trade = change / (1 + c * weight * np.sign(change))
    turnover = np.abs(trade)
    funding = 1 - c * turnover
    gross = funding[:-1] * growth
    before = np.r_[1.0, np.cumprod(gross)]
    after = before * funding
    # Charge each rebalance to the interval it funds and liquidation to the final interval.
    gross[-1] *= funding[-1]
    if (
        not np.isfinite(after).all()
        or (after <= 0).any()
        or not math.isclose(gross.prod(), after[-1], rel_tol=1e-10)
    ):
        raise ValueError("invalid compound account value")
    _check_inventory(price, weight, before, after, trade, c)
    return _Path(weight, before, after, turnover, gross - 1)


def _check_inventory(price, weight, before, after, trade, c):
    """Independently recover the cash account and units, then verify every funding identity."""
    units = after * weight / price
    cash = after * (1 - weight)
    paid = price * np.diff(units, prepend=0.0)
    delta = np.diff(cash, prepend=1.0)
    if (
        units[-1] != 0
        or (cash < 0).any()
        or not np.isfinite(units).all()
        or not (np.abs(paid / before - trade) < 1e-10).all()
        or not (np.abs((delta + paid + c * np.abs(paid)) / before) < 1e-10).all()
    ):
        raise ValueError("portfolio is not self-financing")


def _stats(path, data, cost_free, bps, hours):
    """Aggregate observable intervals. Only the cost at final liquidation has no next interval."""
    sq = path.returns**2
    risk = 100 * math.sqrt(ANNUAL * float(sq.sum()) / hours)
    budget = 100 * PLAN["target_vol"]
    all_marks = np.column_stack([path.before, path.after]).ravel()
    downside = 1 - all_marks / np.maximum.accumulate(all_marks)
    terminal = path.after[-1]
    turnover = path.turnover.sum()
    overall = {
        "return_pct": 100 * (terminal - 1),
        "risk_pct": risk,
        "risk_gap_pp": abs(risk - budget),
        "max_drawdown_pct": 100 * downside.max(),
        "turnover": turnover,
        "annual_turnover": turnover * ANNUAL / hours,
        "fee_drag_pp": 100 * (cost_free - terminal),
        "fees_paid_pct": float(path.turnover @ path.before) * bps / 100,
        "growth_per_risk": math.log(terminal) * ANNUAL / hours / (risk / 100) if round(risk, 8) else None,
    }
    for state in ("ordinary", "high"):
        active = data.state == state
        duration = data.elapsed[active].sum()
        overall[f"{state}_risk_pct"] = (
            100 * math.sqrt(ANNUAL * sq[active].sum() / duration) if duration else None
        )
    dates = data.times[:-1]
    periods = dates.year * 12 + dates.month
    _, month = np.unique(periods, return_inverse=True)
    month_hours = np.bincount(month, weights=data.elapsed)
    month_hours[0] += data.availability["first_fill_delay_hours"]
    month_risk = 100 * np.sqrt(ANNUAL * np.bincount(month, weights=sq) / month_hours)
    month_error = np.abs(month_risk - budget)
    overall["monthly_gap_pp"] = month_error.mean()
    overall["worst_month_gap_pp"] = month_error.max()
    # Wealth at the next mark before the next trade. The very last value includes liquidation.
    end_idx = np.r_[np.flatnonzero(np.diff(month)) + 1, len(month)]
    wealth = path.before[end_idx].copy()
    wealth[-1] = terminal
    by_year = {}
    traded = path.turnover[:-1].copy()
    traded[-1] += path.turnover[-1]
    for year in dates.year.unique():
        mask = dates.year == year
        annual_hours = data.elapsed[mask].sum()
        if year == dates.year[0]:
            annual_hours += data.availability["first_fill_delay_hours"]
        vol = 100 * math.sqrt(ANNUAL * sq[mask].sum() / annual_hours)
        by_year[str(year)] = {
            "return_pct": 100 * (np.prod(1 + path.returns[mask]) - 1),
            "risk_pct": vol,
            "risk_gap_pp": abs(vol - budget),
            "annual_turnover": traded[mask].sum() * ANNUAL / annual_hours,
        }
    return overall, by_year, wealth, month_risk


def _average(rows):
    return {
        k: float(np.mean([r[k] for r in rows])) if all(r[k] is not None for r in rows) else None
        for k in rows[0]
    }


def _period(data, start, terminal):
    hours = int((terminal - start) // HOUR)
    months = pd.date_range(start, terminal, freq="MS").strftime("%Y-%m").tolist()
    for d in data.values():
        if list(d.times[:-1].strftime("%Y-%m").unique()) != months:
            raise ValueError("missing complete month of executions")
    results = []
    sensitivity = []
    for model in (*MODELS, "unit", "cash"):
        for band in (0.0, BAND) if model in MODELS else (0.0,):
            goals = {s: _targets(d, model, band) for s, d in data.items()}
            free = {s: _account(d.price, goals[s], 0).after[-1] for s, d in data.items()}
            fees = [BAND_BPS] if band else PLAN["one_way_bps"]
            for bps in fees:
                stats = {}
                for s, d in data.items():
                    path = _account(d.price, goals[s], bps)
                    stats[s] = _stats(path, d, free[s], bps, hours)
                markets = {s: t[0] for s, t in stats.items()}
                years = {y: _average([t[1][y] for t in stats.values()]) for y in stats[ASSETS[0]][1]}
                wealth = np.mean([t[2] for t in stats.values()], axis=0)
                risks = np.stack([t[3] for t in stats.values()])
                row = {
                    "model": model,
                    "bps": bps,
                    "mean": _average(list(markets.values())),
                    "markets": markets,
                    "years": years,
                    "wealth": wealth.tolist(),
                    "monthly_risk_pct": risks.mean(axis=0).tolist(),
                    "monthly_gap_pp": np.abs(risks - 100 * PLAN["target_vol"]).mean(axis=0).tolist(),
                }
                (sensitivity if band else results).append(row)
    return {
        "start": start.isoformat(),
        "terminal": terminal.isoformat(),
        "hours": hours,
        "months": months,
        "availability": {s: d.availability for s, d in data.items()},
        "results": results,
        "band": sensitivity,
    }


def _compact(x):
    if isinstance(x, dict):
        return {k: _compact(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_compact(v) for v in x]
    if isinstance(x, (float, np.floating)):
        if not np.isfinite(x):
            raise ValueError("invalid account summary")
        return round(float(x), 8)
    return x


def evaluate(bars: dict[str, pd.DataFrame], forecasts: dict[str, pd.DataFrame]) -> dict:
    """Evaluate each sleeve independently, then report means across the four markets."""
    if set(bars) != set(ASSETS) or set(forecasts) != set(ASSETS):
        raise ValueError("need every market in the economic study")
    periods = {}
    for name, left, right in (
        ("primary", "start_test", "transport"),
        ("transport", "transport", "last_exclusive"),
    ):
        start = pd.Timestamp(PLAN[left], tz="UTC")
        terminal = pd.Timestamp(PLAN[right], tz="UTC") - HOUR
        data = {s: _schedule(bars[s], forecasts[s], start, terminal) for s in ASSETS}
        periods[name] = _period(data, start, terminal)
    return _compact(
        {
            "target_vol": PLAN["target_vol"],
            "one_way_bps": PLAN["one_way_bps"],
            "band_pp": BAND * 100,
            "band_bps": BAND_BPS,
            "periods": periods,
        }
    )
