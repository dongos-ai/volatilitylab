"""Audit common support and all eight loss substitutions from the released aggregates."""

from __future__ import annotations

import math

import numpy as np

from . import PLAN, STUDY
from .venue import (
    HOURS,
    MINUTES,
    ORDERS,
    SHOCK,
    STEPS,
    TEST,
    TRAIN,
    VENUES,
    runs,
    sources,
)
from .venue_attribution import decompose
from .verify import match, read_json, require


def _valid(clock, step):
    size = len(HOURS)
    require(
        clock.keys() == {"invalid_hours", "buckets", "observed", "event_rv", "longest_run"}, "clock fields"
    )
    n = len(MINUTES) // step
    require(
        clock["buckets"] == n and type(clock["observed"]) is int and 0 <= clock["observed"] <= n,
        "bucket counts",
    )
    valid = np.ones(size, bool)
    for start, stop in clock["invalid_hours"]:
        require(type(start) is type(stop) is int and 0 <= start < stop <= size, "invalid hour bounds")
        valid[start:stop] = False
    match(clock["invalid_hours"], runs(~valid), "hour runs")
    boundaries = np.r_[-1, np.flatnonzero(~valid), size]
    match(clock["longest_run"], int(np.diff(boundaries).max() - 1), "unbroken hours")
    # The source starts on the hour without its preceding bucket. A missing close can
    # spoil its own hour and, at a boundary, one more hour.
    lost = n - clock["observed"]
    require(
        not valid[0] and lost <= (~valid).sum() * (60 // step) and (~valid).sum() <= 1 + 2 * lost,
        "empty bucket effect",
    )
    value = clock["event_rv"]
    if valid[HOURS.get_loc(SHOCK)]:
        require(type(value) is float and 0 <= value < math.inf, "event variation")
    else:
        require(value is None, "missing event")
    return valid


def support(valid):
    """Take literal 168-hour and six-hour slices, skipping the embargo hour."""

    def windows(index):
        times = HOURS.get_indexer(index)
        require(min(times) >= 167 and max(times) + 7 < len(valid), "grid bounds")
        x = valid[times[:, None] - np.arange(168)].all(axis=1)
        y = valid[times[:, None] + np.arange(2, 8)].all(axis=1)
        return x, x & y

    _, train = windows(TRAIN)
    future, scored = windows(TEST)
    distance = HOURS.get_loc(SHOCK) - HOURS.get_indexer(TRAIN)
    event = train & (distance >= 2) & (distance <= 7)
    return {
        "training": runs(train),
        "n": int(train.sum()),
        "feature_rows": runs(future),
        "complete_rows": runs(scored),
        "n_features": int(future.sum()),
        "n_complete": int(scored.sum()),
        "n_event": int(event.sum()),
    }, scored


def _part(section, count):
    if not count:
        require(section is None, "empty subset")
        return
    require(section.keys() == {"n", "losses", "trailing", "change"} and section["n"] == count, "subset size")
    ref = section["trailing"]
    require(
        set(ref) == set(VENUES) and all(type(v) is float and 0 <= v < math.inf for v in ref.values()),
        "trailing loss",
    )
    match(section["change"], decompose(section["losses"]), "source contributions")


def check_result(row, valid):
    expected, scored = support(valid)
    require(set(row) == set(expected) | {"Y", "fits", "periods", "event_shares"}, "venue result schema")
    match({key: row[key] for key in expected}, expected, "clock and common support")
    shares = row["event_shares"]
    if row["n_event"] == 6:
        require(
            set(shares) == set(VENUES) and all(type(v) is float and 0 < v <= 1 for v in shares.values()),
            "event shares",
        )
    else:
        require(shares is None, "partial event window")
    if row["n"] < PLAN["min_train"]:
        require(row["fits"] is None and row["periods"] is None, "insufficient history")
        return
    require(set(row["fits"]) == set(VENUES), "weekly fits")
    for fit in row["fits"].values():
        require(
            set(fit) == {"slope_168", "profile_error", "gradient"}
            and all(type(v) is float and math.isfinite(v) for v in fit.values())
            and 0 <= fit["profile_error"] < 1e-7
            and 0 <= fit["gradient"] < 1e-9,
            "solver diagnostics",
        )
    periods = row["periods"]
    require(set(periods) == {"full", "exposed", "after"}, "time split")
    for name, mask in (("full", scored), ("exposed", scored[:142]), ("after", scored[142:])):
        _part(periods[name], int(mask.sum()))
    if not scored.any():
        return
    full = periods["full"]
    for family in ("trailing", "losses"):
        for key, value in full[family].items():
            total = math.fsum(
                sub["n"] * sub[family][key] for name, sub in periods.items() if name != "full" and sub
            )
            match(total / full["n"], float(value), "split loss average")


def verify(packet: dict):
    from .venue_sources import DAYS, pins

    pins()
    require(set(packet) == {"inputs", "binance", "bybit", "grids"}, "venue evidence")
    match(packet["inputs"], sources(), "venue inputs")
    b, y = packet["binance"], packet["bybit"]
    require(0 <= b["traded"] <= b["minutes"] <= len(MINUTES), "provider minutes")
    for k in (
        "trades",
        "time_reversals",
        "tied_timestamps",
        "tied_trades",
        "tied_minutes",
        "changed_minutes",
        "mixed_minutes",
        "unlabelled_fields",
        "empty_minutes",
        "minutes",
        "longest_gap_minutes",
    ):
        require(type(y[k]) is int and y[k] >= 0, "Bybit counters")
    require(
        y["trades"] == y["unlabelled_fields"]
        and y["longest_gap_minutes"] <= y["empty_minutes"]
        and y["time_reversals"] < y["trades"]
        and y["first_minute"] == MINUTES[0].isoformat()
        and y["last_minute"] == MINUTES[-1].isoformat(),
        "source coverage",
    )
    require(
        y["minutes"] + y["empty_minutes"] == len(MINUTES)
        and y["trades"] >= y["minutes"] > 0
        and 0 <= y["changed_minutes"] <= y["mixed_minutes"] <= y["tied_minutes"] <= y["minutes"]
        and 2 * y["tied_timestamps"] <= y["tied_trades"] <= y["trades"],
        "trade counts",
    )
    require(set(y["daily"]) == set(DAYS), "complete archive overlap")
    for day in y["daily"].values():
        require(
            day["trades"] > 0
            and type(day["time_reversals"]) is int
            and 0 <= day["time_reversals"] < day["trades"]
            and all(day[k] is True for k in ("same_observations", "same_last", "same_first")),
            "same daily records",
        )
    grids = packet["grids"]
    require(set(grids) == {str(k) for k in STEPS}, "clock inventory")
    earlier = read_json(STUDY / "sampling" / "summary.json")["hours"][21]["steps"]
    for step in STEPS:
        grid = grids[str(step)]
        require(
            set(grid) == {"B", "changed", *ORDERS}
            and type(grid["changed"]) is int
            and 0 <= grid["changed"] <= y["changed_minutes"],
            "tie treatments",
        )
        base = _valid(grid["B"], step)
        if step in (1, 5):
            match(grid["B"]["event_rv"], earlier[str(60 * step)]["ordinary"], "Binance event")
        for order in ORDERS:
            valid = _valid(grid[order]["Y"], step)
            check_result(grid[order], base & valid)
        for key in ("invalid_hours", "observed"):
            match(grid["last"]["Y"][key], grid["first"]["Y"][key], "ties cannot change coverage")
    match(grids["1"]["changed"], y["changed_minutes"], "tie count")
    match(grids["1"]["B"]["observed"], b["traded"], "Binance minute counts")
    match(grids["1"]["last"]["Y"]["observed"], y["minutes"], "Bybit minute counts")
