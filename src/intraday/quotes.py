"""Displayed top-of-book capacity for independent, hypothetical hourly adjustments."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import ASSETS, PLAN, STUDY, digest
from .economics import _schedule, evaluate
from .evaluate import PERIODS
from .features import HOUR
from .quotes_sources import DATES, inputs, pins
from .sources import load_bars
from .sources import verify as check_file
from .study import REFERENCE, integrity
from .tape_feed import Quotes, read_quotes
from .verify import match, read_json, require

CAPITAL = (10_000, 100_000, 1_000_000)
AGE_US = 2_000_000
EPS = 1e-12
STATES = ("fresh", "missing", "stale", "invalid")


@dataclass(frozen=True)
class Position:
    price: float
    weight: float
    target: float
    missing_signal: bool = False


def position(schedule, forecasts, stamp) -> Position:
    """Strict predecessor, even when the current open is missing or has zero trades."""
    i = schedule.times.searchsorted(stamp, side="left") - 1
    variance = forecasts.at[stamp - HOUR, "reversal"]
    missing = bool(pd.isna(variance))
    target = 0.0 if missing else min(1.0, PLAN["target_vol"] / math.sqrt(variance))
    if i < 0:
        return Position(1.0, 0.0, target, missing)
    return Position(schedule.price[i], schedule.requests["reversal"][i], target, missing)


def size(pos: Position, bid: float, ask: float, capital: float) -> float:
    """Signed base units. The opening print and delayed book are deliberately absent."""
    mid = (bid + ask) / 2
    u = pos.weight * mid / ((1 - pos.weight) * pos.price + pos.weight * mid)
    w = pos.target
    if abs(w - u) <= EPS:
        return 0.0
    side = ask if w > u else bid
    q = capital * (w - u) / (mid + w * (side - mid))
    # Independently revalue the old holdings and settle the two balances.
    scale = capital / (1 - pos.weight + pos.weight * mid / pos.price)
    cash = scale * (1 - pos.weight) - q * side
    risky = (scale * pos.weight / pos.price + q) * mid
    wealth = cash + risky
    require(
        min(cash, risky) >= -EPS * capital
        and wealth > 0
        and abs(risky / wealth - w) <= EPS
        and abs(wealth - (capital + q * (mid - side))) <= EPS * capital,
        "infeasible quote adjustment",
    )
    return float(q)


def status(feed: Quotes, index: int) -> str:
    age = feed.age[index]
    if age == np.inf:
        return "missing"
    require(age > 0, "quote at or after the cutoff")
    level = feed.level[index]
    if not np.isfinite(level).all() or min(level) <= 0 or level[0] >= level[2]:
        return "invalid"
    return "fresh" if age <= AGE_US else "stale"


@dataclass
class Observation:
    decision: str
    delayed: str
    missing_signal: bool
    missing_open: bool
    direction: int = 0
    fit: tuple[bool, ...] = ()
    delayed_fit: tuple[bool, ...] = ()
    decision_bp: float | None = None
    delayed_bp: float | None = None
    opening_bp: float | None = None


def observe(pos: Position, feed: Quotes, minute: int, opening: float | None) -> Observation:
    result = Observation(status(feed, minute), status(feed, minute + 1), pos.missing_signal, opening is None)
    if result.decision != "fresh":
        return result
    book = feed.level[minute]
    bid, ask = float(book[0]), float(book[2])
    quantities = tuple(size(pos, bid, ask, c) for c in CAPITAL)
    if not quantities[0]:
        return result
    sign = result.direction = 1 if quantities[0] > 0 else -1
    index = 2 if sign > 0 else 0
    side, mid = float(book[index]), (bid + ask) / 2
    result.fit = tuple(abs(q) <= float(book[index + 1]) for q in quantities)
    result.decision_bp = sign * 10_000 * (side - mid) / mid
    if result.delayed == "fresh":
        later = feed.level[minute + 1]
        result.delayed_fit = tuple(abs(q) <= float(later[index + 1]) for q in quantities)
        result.delayed_bp = sign * 10_000 * (float(later[index]) - mid) / mid
    if opening is not None:
        result.opening_bp = sign * 10_000 * (side - opening) / opening
    return result


def _prices(values: list[float]) -> dict:
    quantiles = np.quantile(values, [0.05, 0.50, 0.95]).tolist() if values else [None] * 3
    return {
        "n": len(values),
        "mean": math.fsum(values) / len(values) if values else None,
        "p05": quantiles[0],
        "median": quantiles[1],
        "p95": quantiles[2],
        "adverse": sum(v > 0 for v in values),
        "favorable": sum(v < 0 for v in values),
        "equal": values.count(0),
    }


def _capacity(requests, pairs, index):
    fit = sum(r.fit[index] for r in requests)
    initial = sum(r.fit[index] for r in pairs)
    delayed = sum(r.delayed_fit[index] for r in pairs)
    both = sum(r.fit[index] and r.delayed_fit[index] for r in pairs)
    return {
        "fit": fit,
        "rate": fit / len(requests) if requests else None,
        "paired_fit": initial,
        "paired_rate": initial / len(pairs) if pairs else None,
        "delayed_fit": delayed,
        "delayed_rate": delayed / len(pairs) if pairs else None,
        "both": both,
        "lost": initial - both,
        "gained": delayed - both,
        "neither": len(pairs) - initial - delayed + both,
    }


def summarize(rows: list[Observation]) -> dict:
    def coverage(states):
        counts = Counter(states)
        return {k: counts[k] for k in STATES}

    requests = [r for r in rows if r.direction]
    pairs = [r for r in requests if r.delayed == "fresh"]
    return {
        "hours": len(rows),
        "decision": coverage(r.decision for r in rows),
        "delayed": coverage(r.delayed for r in rows),
        "requested_delay": coverage(r.delayed for r in requests),
        "missing_signals": sum(r.missing_signal for r in rows),
        "missing_opens": sum(r.missing_open for r in rows),
        "no_change": sum(r.decision == "fresh" and not r.direction for r in rows),
        "requests": len(requests),
        "buys": sum(r.direction > 0 for r in requests),
        "sells": sum(r.direction < 0 for r in requests),
        "paired": len(pairs),
        "capital": {str(c): _capacity(requests, pairs, i) for i, c in enumerate(CAPITAL)},
        "prices_bp": {
            "decision": _prices([r.decision_bp for r in requests]),
            "paired_decision": _prices([r.decision_bp for r in pairs]),
            "delayed": _prices([r.delayed_bp for r in pairs]),
            "move": _prices([r.delayed_bp - r.decision_bp for r in pairs]),
            "opening": _prices([r.opening_bp for r in requests if not r.missing_open]),
        },
    }


def design() -> dict:
    files = ("quotes-plan.md", "quotes/ticks.json", "minutes.json", "design.json", "evidence/economics.json")
    return {
        "sha256": {f: digest(STUDY / f) for f in files},
        "capital_usdt": list(CAPITAL),
        "max_age_us": AGE_US,
        "delay_s": 60,
        "weight_tolerance": EPS,
        "dates": list(DATES),
        "model": "reversal",
    }


def replay(cache: Path, quotes: Path, panel: Path) -> dict:
    require(panel.resolve().name == "panel", "private forecast panel")
    integrity(panel.resolve().parent)
    expected = pins()
    forecasts = {s: pd.read_parquet(panel / f"{s}-1.parquet") for s in ASSETS}
    bars = {s: load_bars(s, cache)[["open", "trades"]].copy() for s in ASSETS}
    match(evaluate(bars, forecasts), read_json(REFERENCE / "economics.json"), replay=True)
    periods, counts = {}, Counter()
    samples = {s: [] for s in ASSETS}
    for name, (start, end) in PERIODS.items():
        schedules = {
            s: _schedule(
                bars[s], forecasts[s], pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC") - HOUR
            )
            for s in ASSETS
        }
        for day, _ in inputs():
            if not start <= day.date < end:
                continue
            path = quotes / day.quotes
            check_file(path, expected[day.quotes])
            feed = read_quotes(path, day)
            counts.update(feed.counts)
            s = day.symbol
            schedule = schedules[s]
            for hour in range(1, 24):
                stamp = pd.Timestamp(day.date, tz="UTC") + hour * HOUR
                pos = position(schedule, forecasts[s], stamp)
                i = schedule.times.get_indexer([stamp])[0]
                opening = float(schedule.price[i]) if i >= 0 else None
                samples[s].append((name, observe(pos, feed, hour * 60, opening)))

    for name in (*PERIODS, "all"):
        groups = {s: [r for p, r in samples[s] if name == "all" or name == p] for s in ASSETS}
        periods[name] = {
            "markets": {s: summarize(group) for s, group in groups.items()},
            "total": summarize([r for group in groups.values() for r in group]),
        }
    return {"design": design(), "feed": dict(counts), "periods": periods}
