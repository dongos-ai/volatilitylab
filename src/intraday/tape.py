"""Pressure, pre-event liquidity and reversal on two separately reconstructed spot markets."""

from __future__ import annotations

import hashlib
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import PLAN, ROOT, STUDY, digest, encode
from .features import shock_terms
from .sources import manifest, verify
from .tape_feed import (
    MINUTES,
    Quotes,
    Session,
    Trades,
    read_quotes,
    read_trades,
    sessions,
)

# Hash of the complete protocol at 792bcc94e7e44d2f86edf8b347c58c2ca18fb8cf.
# Reader-facing results may change without silently editing the original event rule.
PROTOCOL = "41eccc54e0ad054711511ca7c923ee41d0d8dcd7c62fb647147930f48e9cd023"
MODULES = ("__init__", "features", "sources", "tape", "tape_feed")

# Ages refer to the receiver clock in microseconds.
AGES = {"primary": 2_000_000, "fresh": 500_000, "relaxed": 10_000_000, "disjoint": 2_000_000}
MIN_PAIRS = 8
CORRELATES = ("spread", "depth", "reversal", "midpoint")
MEDIANS = (
    "spread_bps",
    "depth_quote",
    "spread_shock_delta_bps",
    "spread_after_delta_bps",
    "depth_shock_delta_pct",
    "depth_after_delta_pct",
    "trade_undo",
    "mid_undo",
    "pre_age_ms",
)
OBSERVED = ("n", "aligned", "ofi_n", "ofi_agree")
AUDIT = (
    "trades",
    "trade_ties",
    "empty_minutes",
    "quotes",
    "quote_ties",
    "malformed",
    "locked",
    "crossed",
    "hours",
    "shocks",
    "matched",
    "boundaries",
    "missing",
    "invalid",
    "stale",
    "fresh",
)


def shocks(t: Trades) -> tuple[np.ndarray, int]:
    """Only fully observed hours. Columns are UTC minute, return, pressure and clipped reversal."""
    r = np.full(MINUTES, np.nan)
    r[1:] = np.log(t.close[1:] / t.close[:-1])
    hourly = r.reshape(24, 60)
    complete = np.isfinite(hourly).all(axis=1)
    value = t.value.reshape(24, 60)[complete]
    buy = t.buy.reshape(24, 60)[complete]
    weight, pressure, undo = shock_terms(hourly[complete], value, buy)
    i, j = np.nonzero(weight > 0)
    minute = 60 * np.flatnonzero(complete)[i] + j
    # Roundoff in a sum of offsetting log returns can split a large rank tie.
    # At equal price endpoints the response is known algebraically.
    response = undo[i, j]
    final = t.close[minute + 5]
    response[final == t.close[minute]] = 0.0
    response[final == t.close[minute - 1]] = 1.0
    return np.column_stack((minute, r[minute], pressure[i, j], response)), int(complete.sum())


def _disjoint(event: np.ndarray) -> np.ndarray:
    mask = np.zeros(len(event), dtype=bool)
    start = 0
    for i, t in enumerate(event[:, 0]):
        if t >= start:
            mask[i] = True
            start = t + 6
    return event[mask]


def _rounded(x) -> float:
    if not np.isfinite(x):
        raise ValueError("nonfinite result")
    return round(float(x), 10)


def _median(x) -> float | None:
    return _rounded(np.median(x)) if len(x) else None


def _rho(x: np.ndarray, y: np.ndarray) -> float | None:
    if len(x) < MIN_PAIRS or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    ranks = pd.DataFrame({"pressure": x, "measurement": y}).rank(method="average")
    return _rounded(np.corrcoef(ranks.to_numpy().T)[0, 1])


def measure(events: np.ndarray, quotes: Quotes, mode: str) -> dict:
    """Match exactly three strict prior states. Never fall through an invalid state to an older one."""
    if mode == "disjoint":
        events = _disjoint(events)
    idx = events[:, 0].astype(int)[:, None] + np.array([0, 1, 6])
    prices = quotes.level[idx]
    age = quotes.age[idx]
    ok = (age <= AGES[mode]).all(axis=1) & np.isfinite(prices).all(axis=(1, 2))
    t, r, p, a = events[ok].T
    bid, bsize, ask, asize = np.moveaxis(prices[ok], 2, 0)
    midpoint = (bid + ask) * 0.5
    # Tick width in native units ranks the spread. Dividing first by the moving mid can
    # create a price-level signal even when the spread is fixed at one tick all day.
    width = np.round(ask - bid, 8)
    spread = 10000 * (ask - bid) / midpoint
    depth = np.where(r[:, None] > 0, ask * asize, bid * bsize)
    change = spread[:, 1:] - spread[:, [0]]
    size_change = 100 * (depth[:, 1:] / depth[:, [0]] - 1)
    mid_undo = np.clip(-np.log(midpoint[:, 2] / midpoint[:, 1]) / r, 0, 1)
    flow = quotes.ofi[t.astype(int)]
    observed = np.isfinite(flow) & (flow != 0)
    result = {
        "n": len(p),
        "aligned": int((p > 0).sum()),
        "ofi_n": int(observed.sum()),
        "ofi_agree": int((flow[observed] * r[observed] > 0).sum()),
    }
    for k, v in zip(CORRELATES, (width[:, 0], depth[:, 0], a, mid_undo), strict=True):
        result["rho_" + k] = _rho(p, v)
    stats = (
        spread[:, 0],
        depth[:, 0],
        change[:, 0],
        change[:, 1],
        size_change[:, 0],
        size_change[:, 1],
        a,
        mid_undo,
        age[ok, 0] / 1e3,
    )
    for k, v in zip(MEDIANS, stats, strict=True):
        result[k] = _median(v)
    return result


def analyse(day: Session, t: Trades, q: Quotes) -> dict:
    events, hours = shocks(t)
    selections = {k: measure(events, q, k) for k in AGES}
    seen = np.isfinite(q.age)
    valid = seen & np.isfinite(q.level).all(axis=1)
    stale = valid & (q.age > AGES["primary"])
    audit = {
        **t.counts,
        **q.counts,
        "hours": hours,
        "shocks": len(events),
        "matched": selections["primary"]["n"],
        "boundaries": len(q.age),
        "missing": int((~seen).sum()),
        "invalid": int((seen & ~valid).sum()),
        "stale": int(stale.sum()),
        "fresh": int((valid & ~stale).sum()),
    }
    return {"venue": day.venue, "date": day.date, "asset": day.asset, "audit": audit, **selections}


def replay_day(day: Session, cache: Path, *, block_size: int = 4 << 20) -> dict:
    pins = manifest("ticks")
    for name in (day.trades, day.quotes):
        verify(cache / name, pins[name])
    t = read_trades(cache / day.trades, day, block_size=block_size)
    q = read_quotes(cache / day.quotes, day, block_size=block_size)
    return analyse(day, t, q)


def _summarise(rows: list[dict], mode: str) -> dict:
    group = [row[mode] for row in rows]
    out = {"sessions": len(group)}
    for k in OBSERVED:
        out[k] = sum(x[k] for x in group)
    for k in CORRELATES:
        key = "rho_" + k
        observed = [x[key] for x in group if x[key] is not None]
        out[key] = _rounded(math.fsum(observed) / len(observed)) if observed else None
        out["days_" + k] = len(observed)
    for k in MEDIANS:
        out[k] = _median([x[k] for x in group if x[k] is not None])
    return out


def _totals(rows):
    return {"sessions": len(rows), **{k: sum(x["audit"][k] for x in rows) for k in AUDIT}}


def paired(rows: list[dict], key: str) -> dict:
    """Binance minus Kraken. Equal dates after aligning asset-day pairs."""
    values = {(r["venue"], r["asset"], r["date"]): r["primary"][key] for r in rows}
    groups = {}
    for (venue, asset, date), a in values.items():
        if venue == "binance" and a is not None and (b := values.get(("kraken", asset, date))) is not None:
            groups.setdefault(date, []).append(a - b)
    avg = [math.fsum(v) / len(v) for v in groups.values()]
    total = math.fsum(avg)
    omit = [(total - x) / (len(avg) - 1) for x in avg] if len(avg) > 1 else []
    return {
        "pairs": sum(map(len, groups.values())),
        "dates": len(avg),
        "delta": _rounded(total / len(avg)) if avg else None,
        "omit_range": [_rounded(min(omit)), _rounded(max(omit))] if omit else None,
    }


def report(rows: list[dict]) -> dict:
    protocol = (STUDY / "tape.md").read_bytes().partition(b"\n## Findings\n")[0]
    if hashlib.sha256(protocol).hexdigest() != PROTOCOL:
        raise ValueError("tape protocol differs from the pre-analysis definition")
    sources = [f"src/intraday/{name}.py" for name in MODULES]
    venues = {}
    for venue in PLAN["venues"]:
        group = [r for r in rows if r["venue"] == venue]
        venues[venue] = {"totals": _totals(group), **{mode: _summarise(group, mode) for mode in AGES}}
    contrasts = {"rho_" + k: paired(rows, "rho_" + k) for k in CORRELATES}
    return {
        "format": 1,
        "protocol_sha256": PROTOCOL,
        "code_sha256": {name: digest(ROOT / name) for name in sources},
        "ticks_sha256": digest(STUDY / "ticks.json"),
        "design_sha256": digest(STUDY / "design.json"),
        "age_us": dict(AGES),
        "min_pairs": MIN_PAIRS,
        "totals": _totals(rows),
        "venues": venues,
        "paired": contrasts,
        "days": rows,
    }


def replay(cache: Path, workers: int = 1, *, block_size: int = 4 << 20) -> dict:
    if not 1 <= workers <= 4:
        raise ValueError("select one to four workers")
    with ThreadPoolExecutor(workers) as pool:
        days = list(pool.map(lambda d: replay_day(d, cache, block_size=block_size), sessions()))
    return report(days)


def _require(test: bool) -> None:
    if not test:
        raise ValueError("inconsistent trade and quote evidence")


def _counts(row: dict, keys) -> None:
    _require(all(type(row[k]) is int and row[k] >= 0 for k in keys))


def _subset(narrow: dict, wide: dict) -> None:
    """Nested age gates and disjoint selection can only discard observations."""
    for component, total in (("aligned", "n"), ("ofi_n", "n"), ("ofi_agree", "ofi_n")):
        _require(0 <= wide[component] - narrow[component] <= wide[total] - narrow[total])
    if narrow["n"] == wide["n"]:
        _require(narrow == wide)


def _validate_day(row: dict, session: Session) -> None:
    _require(set(row) == {"venue", "asset", "date", "audit", *AGES})
    _require((row["venue"], row["asset"], row["date"]) == (session.venue, session.asset, session.date))
    counts = row["audit"]
    _require(set(counts) == set(AUDIT))
    _counts(counts, AUDIT)
    _require(
        counts["boundaries"]
        == MINUTES + 1
        == sum(counts[k] for k in ("stale", "fresh", "invalid", "missing"))
    )
    _require(counts["missing"] >= 1 and counts["empty_minutes"] <= MINUTES)
    # Each missing close removes at most two hours. Complete runs need a prior close.
    _require(counts["hours"] >= 23 - 2 * counts["empty_minutes"])
    _require(60 * counts["hours"] < MINUTES - counts["empty_minutes"] <= counts["trades"])
    _require(counts["trade_ties"] < counts["trades"] and counts["quote_ties"] < counts["quotes"])
    _require(sum(counts[k] for k in ("locked", "crossed", "malformed")) <= counts["quotes"])
    # Each shock accounts for strictly more than 4/60 of a complete hour.
    _require(counts["hours"] <= 23 and counts["shocks"] <= 14 * counts["hours"])
    _require(row["primary"]["n"] == counts["matched"] <= counts["fresh"])
    _require(row["relaxed"]["n"] <= counts["shocks"])
    _require(row["disjoint"]["n"] <= 10 * counts["hours"])
    for mode, age in AGES.items():
        stats = row[mode]
        _require(set(stats) == {*OBSERVED, *MEDIANS, *("rho_" + name for name in CORRELATES)})
        _counts(stats, OBSERVED)
        n = stats["n"]
        _require(stats["aligned"] <= n and stats["ofi_agree"] <= stats["ofi_n"] <= n)
        for k in CORRELATES:
            value = stats["rho_" + k]
            _require(value is None or (n >= MIN_PAIRS and type(value) in (float, int) and -1 <= value <= 1))
        for k in MEDIANS:
            value = stats[k]
            _require(
                (not n and value is None) or (n > 0 and type(value) in (float, int) and math.isfinite(value))
            )
        if n:
            _require(
                stats["spread_bps"] >= 0
                and stats["depth_quote"] > 0
                and 0 < stats["pre_age_ms"] <= age / 1000
            )
            _require(0 <= stats["trade_undo"] <= 1 and 0 <= stats["mid_undo"] <= 1)
            _require(min(stats["depth_shock_delta_pct"], stats["depth_after_delta_pct"]) >= -100)
    _subset(row["fresh"], row["primary"])
    _subset(row["disjoint"], row["primary"])
    _subset(row["primary"], row["relaxed"])


def verify_report(saved: dict) -> None:
    """Offline check. Raw-source integrity and event-level reproduction require replay()."""
    manifest("ticks")
    try:
        rows = saved["days"]
        _require(isinstance(rows, list))
        for row, day in zip(rows, sessions(), strict=True):
            _validate_day(row, day)
        _require(encode(report(rows)) == encode(saved))
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError("malformed trade and quote evidence") from exc


def load_report(path: Path) -> dict:
    data = path.read_bytes()
    saved = json.loads(data)
    if encode(saved) != data:
        raise ValueError("noncanonical tape evidence")
    verify_report(saved)
    return saved


def compare_reports(reference: dict, candidate: dict) -> None:
    """Reconcile both summaries, then check every day with a tolerance only for rounded statistics."""
    for data in (reference, candidate):
        verify_report(data)
    for left, right in zip(reference["days"], candidate["days"], strict=True):
        for group in ("audit", *AGES):
            for key, x in left[group].items():
                y = right[group][key]
                if x == y or (
                    type(x) is type(y) is float and math.isclose(x, y, abs_tol=2e-10, rel_tol=1e-12)
                ):
                    continue
                raise ValueError(f"{left['date']} {left['venue']} {left['asset']} mismatch at {group}.{key}")
