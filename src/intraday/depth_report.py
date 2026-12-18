"""Reduce directional results on fixed support, with a date as the final unit of weight."""

from __future__ import annotations

import math
from itertools import product

from . import ROOT, STUDY, digest, encode
from .depth import COUNTS, DIRECTIONS, MIN_COUNT, MODES
from .depth_sources import ASSET_PAIRS, DATES, FOLDER, VENUES, inputs, pins

METRICS = ("now", "lag", "contrast")
PLAN_DIGEST = "6b6061233ed735c145630c874d6f9e7b74dae7a481546117b23e58cb81290926"


def _mean_pair(values):
    values = list(values)
    if not values:
        return None
    return tuple(math.fsum(x) / len(values) for x in zip(*values, strict=True))


def _difference(x, y):
    return x[0] - y[0], x[1] - y[1]


def _triple(pair):
    if pair is None:
        return None
    now, lag = pair
    return dict(zip(METRICS, (round(now, 10), round(lag, 10), round(now - lag, 10)), strict=True))


def _daily(pairs):
    """Map (date, asset) to an equal-asset aggregate for each available date."""
    return {
        d: _mean_pair(pairs[d, a] for a in ASSET_PAIRS if (d, a) in pairs)
        for d in DATES
        if any((d, a) in pairs for a in ASSET_PAIRS)
    }


def _stats(pairs):
    daily = _daily(pairs)
    estimate = _triple(_mean_pair(daily.values()))
    loo = {}
    if len(daily) >= 2:
        for date in daily:
            loo[date] = _triple(_mean_pair(v for k, v in daily.items() if k != date))
    limits = {}
    changes = {}
    for metric in METRICS:
        values = [v[metric] for v in loo.values()]
        limits[metric] = [min(values), max(values)] if values else None
        changes[metric] = [
            d
            for d, v in loo.items()
            if (v[metric] < 0, v[metric] > 0) != (estimate[metric] < 0, estimate[metric] > 0)
        ]
    return {
        "sessions": len(pairs),
        "dates": len(daily),
        "mean": estimate,
        "by_date": {k: _triple(v) for k, v in daily.items()},
        "omit_range": limits,
        "sign_changes": changes,
    }


def _support(rows, mode):
    return {
        (r["date"], r["asset"]): r[mode]
        for r in rows
        if all(r[mode][side]["reason"] is None for side in DIRECTIONS)
    }


def _values(group, sides=DIRECTIONS):
    return {k: _mean_pair((r[s]["now"], r[s]["lag"]) for s in sides) for k, r in group.items()}


def _mode(rows, mode):
    group = _support(rows, mode)
    pairs = _values(group)
    out = _stats(pairs)
    out["included_pairs"] = sum(r[s]["n"] for r in group.values() for s in DIRECTIONS)
    out["by_asset"] = {}
    out["by_side"] = {}
    for asset in ASSET_PAIRS:
        subset = [pair for (_, a), pair in pairs.items() if a == asset]
        out["by_asset"][asset] = {"dates": len(subset), "mean": _triple(_mean_pair(subset))}
    for side in DIRECTIONS:
        out["by_side"][side] = {
            "events": sum(r[mode][side]["n"] for r in rows),
            "included": sum(r[side]["n"] for r in group.values()),
            "eligible": sum(r[mode][side]["reason"] is None for r in rows),
            "mean": _triple(_mean_pair(_daily(_values(group, (side,))).values())),
        }
    out["adequate"] = out["dates"] >= 8 and all(v["dates"] >= 4 for v in out["by_asset"].values())
    return out


def _common(left, right):
    shared = left.keys() & right.keys()
    delta = {k: _difference(left[k], right[k]) for k in shared}
    return {
        "left": _triple(_mean_pair(_daily({k: left[k] for k in shared}).values())),
        "right": _triple(_mean_pair(_daily({k: right[k] for k in shared}).values())),
        "difference": _stats(delta),
    }


def _counts(rows):
    out = {key: sum(r[key] for r in rows) for key in COUNTS}
    for mode in MODES:
        out[mode] = sum(r[mode][side]["n"] for r, side in product(rows, DIRECTIONS))
    return out


def report(rows: list[dict]) -> dict:
    if digest(STUDY / "depth-plan.md") != PLAN_DIGEST:
        raise ValueError("the held-out plan differs from its published version")
    _require(isinstance(rows, list))
    for row, (day, _) in zip(rows, inputs(), strict=True):
        _check_row(row, day)
    groups = {v: [r for r in rows if r["venue"] == v] for v in VENUES}
    venues = {}
    for venue, group in groups.items():
        venues[venue] = {
            "counts": _counts(group),
            **{mode: _mode(group, mode) for mode in MODES},
            "post_minus_primary": _common(
                _values(_support(group, "post")), _values(_support(group, "primary"))
            ),
        }
    paired = {mode: _common(*(_values(_support(groups[v], mode)) for v in VENUES)) for mode in MODES}
    primary = [venues[v]["primary"] for v in VENUES]
    decision = "insufficient"
    if all(x["adequate"] for x in primary):
        negative = all(x["mean"][k] < 0 for x in primary for k in ("now", "contrast"))
        decision = "passed" if negative else "failed"
    sources = ("__init__", "sources", "tape_feed", "depth", "depth_report", "depth_sources")
    return {
        "format": 1,
        "plan_sha256": PLAN_DIGEST,
        "source_sha256": digest(FOLDER / "ticks.json"),
        "code_sha256": {m: digest(ROOT / "src/intraday" / (m + ".py")) for m in sources},
        "decision": decision,
        "totals": _counts(rows),
        "venues": venues,
        "binance_minus_kraken": paired,
        "days": rows,
    }


def _require(ok: bool):
    if not ok:
        raise ValueError("inconsistent held-out depth evidence")


def _check_row(row, day):
    _require(set(row) == {"venue", "date", "asset", *COUNTS, *MODES})
    _require((row["venue"], row["asset"], row["date"]) == (day.venue, day.asset, day.date))
    _require(all(type(row[k]) is int and row[k] >= 0 for k in COUNTS))
    _require(row["quotes"] > 0 and 0 < 1440 - row["empty_minutes"] <= row["trades"])
    _require(row["immediate"] <= row["shocks"] <= min(1374, max(0, 1379 - row["empty_minutes"])))
    _require((row["shocks"] + 5) // 6 <= row["spaced"] <= min(row["shocks"], 229))
    _require(row["spaced_immediate"] <= min(row["immediate"], row["spaced"]))
    _require(row["immediate"] - row["spaced_immediate"] <= row["shocks"] - row["spaced"])
    for mode in MODES:
        _require(set(row[mode]) == set(DIRECTIONS))
        for side in DIRECTIONS:
            stats = row[mode][side]
            _require(set(stats) == {"n", "reason", "now", "lag"})
            n, reason = stats["n"], stats["reason"]
            _require(type(n) is int and n >= 0 and (n < MIN_COUNT) == (reason == "few"))
            if reason is None:
                _require(all(type(stats[k]) is float and -1 <= stats[k] <= 1 for k in ("now", "lag")))
            else:
                _require(reason in ("few", "constant_now", "constant_lag", "constant_pressure"))
                _require(stats["now"] is stats["lag"] is None)
            if mode != "primary":
                parent = row["primary"][side]
                _require(n <= parent["n"] and (n != parent["n"] or stats == parent))
                _require(parent["reason"] is None or reason is not None)
    n = {mode: sum(r["n"] for r in row[mode].values()) for mode in MODES}
    _require(n["primary"] <= row["immediate"] and n["disjoint"] <= row["spaced_immediate"])
    _require(n["primary"] - n["disjoint"] <= row["immediate"] - row["spaced_immediate"])


def verify_report(packet: dict) -> None:
    """Check the calendar, directional selections, source pins, reductions and fixed decision offline."""
    pins()
    try:
        _require(encode(report(packet["days"])) == encode(packet))
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError("invalid held-out depth evidence") from exc
