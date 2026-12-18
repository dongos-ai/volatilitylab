"""Test a side-specific depth implication using trailing shocks and two *prior* books."""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .depth_sources import inputs, pins
from .sources import verify
from .tape_feed import Quotes, Trades, read_quotes, read_trades

DIRECTIONS = ("up", "down")
MODES = ("primary", "post", "disjoint")
MIN_COUNT = 8
MAX_AGE_US = 2_000_000
COUNTS = ("trades", "quotes", "empty_minutes", "shocks", "immediate", "spaced", "spaced_immediate")


def events(trades: Trades) -> np.ndarray:
    """Columns are minute, move sign and pressure. Eligibility uses data only through that minute."""
    # A cutoff at 1,434 is fixed by the calendar, even if no late book is available.
    minute = np.arange(61, 1435)
    closes = trades.close[minute[:, None] + np.arange(-61, 1)]
    present = np.isfinite(closes).all(axis=1)
    r = np.log(closes[present, 1:] / closes[present, :-1])
    variance = (r[:, :-1] ** 2).mean(axis=1)
    shock = r[:, -1] ** 2 > 4 * variance
    t = minute[present][shock]
    change = r[shock, -1]
    side = np.sign(change)
    prior_turnover = trades.value[t[:, None] + np.arange(-60, 0)].mean(axis=1)
    turnover = trades.value[t]
    aligned = np.maximum(0, side * (2 * trades.buy[t] / turnover - 1))
    pressure = (
        aligned * np.abs(change) / (np.abs(change) + np.sqrt(variance[shock]) * turnover / prior_turnover)
    )
    return np.column_stack((t, side, pressure))


def _spaced(t: np.ndarray) -> np.ndarray:
    keep = np.zeros(len(t), dtype=bool)
    free = 0
    for i, minute in enumerate(t):
        if minute >= free:
            keep[i] = True
            free = minute + 6
    return keep


def _relative(book: Quotes) -> np.ndarray:
    """Log ask-to-bid value. An unusable top of book stays missing."""
    bid, bs, ask, ask_size = book.level.T
    valid = np.isfinite(book.level).all(axis=1) & (book.level > 0).all(axis=1)
    valid &= (ask > bid) & (book.age > 0) & (book.age <= MAX_AGE_US)
    out = np.full(len(bid), np.nan)
    out[valid] = np.log((ask[valid] * ask_size[valid]) / (bid[valid] * bs[valid]))
    if not np.isfinite(out[valid]).all():
        raise ValueError("nonfinite depth ratio")
    return out


def _direction(values: np.ndarray) -> dict:
    n = len(values)
    reason = "few" if n < MIN_COUNT else None
    if not reason:
        for name, col in zip(("pressure", "now", "lag"), values.T, strict=True):
            if np.ptp(col) == 0:
                reason = "constant_" + name
                break
    if reason:
        return {"n": n, "reason": reason, "now": None, "lag": None}
    # Twice the centered midrank is an integer, even at ties.
    ranks = pd.DataFrame(values).rank(method="average").to_numpy()
    x, now, lag = (2 * ranks - n - 1).astype(np.int64).T

    def rho(y):
        return round(int(x @ y) / math.sqrt(int(x @ x) * int(y @ y)), 10)

    return {"n": n, "reason": None, "now": rho(now), "lag": rho(lag)}


def match(moves: np.ndarray, book: Quotes) -> dict:
    t = moves[:, 0].astype(int)
    sign = moves[:, 1]
    spaced = _spaced(t)
    log_ratio = _relative(book)
    now = np.isfinite(log_ratio[t])
    pair = now & np.isfinite(log_ratio[t - 5])
    later = np.isfinite(log_ratio[t + 1]) & np.isfinite(log_ratio[t + 6])
    values = np.column_stack((moves[:, 2], sign * log_ratio[t], sign * log_ratio[t - 5]))
    out = {
        "shocks": len(t),
        "immediate": int(now.sum()),
        "spaced": int(spaced.sum()),
        "spaced_immediate": int((spaced & now).sum()),
    }
    for mode, use in zip(MODES, (pair, pair & later, pair & spaced), strict=True):
        out[mode] = {"up": _direction(values[use & (sign > 0)]), "down": _direction(values[use & (sign < 0)])}
    return out


def replay(cache: Path, workers: int = 2) -> list[dict]:
    """Return all 64 daily reductions or fail without publishing a partial result."""
    if workers not in (1, 2):
        raise ValueError("choose one or two workers")
    records = pins()

    def run(day):
        for name in (day.trades, day.quotes):
            verify(cache / name, records[name])
        trades = read_trades(cache / day.trades, day)
        book = read_quotes(cache / day.quotes, day)
        return {
            "date": day.date,
            "venue": day.venue,
            "asset": day.asset,
            "trades": trades.counts["trades"],
            "empty_minutes": trades.counts["empty_minutes"],
            "quotes": book.counts["quotes"],
            **match(events(trades), book),
        }

    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(run, (day for day, _ in inputs())))
