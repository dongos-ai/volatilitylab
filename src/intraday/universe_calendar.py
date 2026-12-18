"""Infer the complete six-hour scoring calendar from gaps alone, without prices or forecasts."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from .verify import match, require

FIRST = pd.Timestamp("2022-01-01", tz="UTC")
START = pd.Timestamp("2023-01-01", tz="UTC")
STOP = pd.Timestamp("2026-12-01", tz="UTC")
MINUTE = pd.Timedelta(minutes=1)
LENGTH = int((STOP - FIRST) // MINUTE)
ANCHOR = int((START - FIRST) // pd.Timedelta(hours=1))
DATES = pd.date_range(START, STOP, inclusive="left", freq="D")
ISSUES = ANCHOR - 1 + np.arange(len(DATES) * 24)
WEEKS = np.arange(ANCHOR - 168, ISSUES[-1] + 1, 168)
CAUSES = ("boundary", "features", "fit", "target")


def _range(gaps: list) -> tuple[np.ndarray, np.ndarray]:
    """Only canonical, non-empty, maximal runs of absent minutes are accepted."""
    previous = -1
    require(type(gaps) is list, "gap inventory")
    for pair in gaps:
        require(
            isinstance(pair, list) and len(pair) == 2 and all(type(i) is int for i in pair),
            "integer minute endpoints",
        )
        a, b = pair
        require(previous < a < b <= LENGTH, "ordered, disjoint gap runs")
        previous = b
    records = np.asarray(gaps, dtype=np.int64).reshape(-1, 2)
    return records[:, 0], records[:, 1]


def calendar(gaps: list) -> tuple[dict, np.ndarray]:
    left, right = _range(gaps)
    total = LENGTH - int(np.sum(right - left))
    first = int(right[0]) if len(left) and left[0] == 0 else 0
    last = int(left[-1] - 1) if len(right) and right[-1] == LENGTH else LENGTH - 1

    def complete(begin, end):
        # An interval [begin,end) intersects a gap if some gap starts strictly
        # before end but has not ended by begin. No missing minute may be skipped.
        starts = left.searchsorted(end, side="left")
        finished = right.searchsorted(begin, side="right")
        return (begin >= 0) & (end <= LENGTH) & (starts == finished)

    # These direct calendar intervals also contain the one prior minute close.
    cutoff = np.arange(LENGTH // 60 + 1)
    features = complete(60 * (cutoff - 168) - 1, 60 * cutoff)
    labels = complete(60 * (cutoff + 1) - 1, 60 * (cutoff + 7))
    # A training label from cutoff T expires at T+7. The integer training
    # cutoffs at refit F therefore run from F-4326 to F-7 inclusive.
    counts = np.r_[0, (features & labels).cumsum()]
    train = counts[WEEKS - 6] - counts[WEEKS - 4326]
    enough = train >= 2880
    valid_fit = enough[(ISSUES - WEEKS[0]) // 168]
    failures = [(ISSUES + 7) * 60 > LENGTH, ~features[ISSUES], ~valid_fit, ~labels[ISSUES]]
    included = np.ones(len(DATES), dtype=bool)
    excluded = {}
    for key, failed in zip(CAUSES, failures, strict=True):
        bad = failed.reshape(-1, 24).any(axis=1)
        excluded[key] = int((included & bad).sum())
        included &= ~bad
    return {
        "minutes": total,
        "endpoint": bool(last == LENGTH - 1),
        "first_minute": (FIRST + first * MINUTE).isoformat() if total else None,
        "last_minute": (FIRST + last * MINUTE).isoformat() if total else None,
        "scheduled": len(train),
        "fitted": int(enough.sum()),
        "unavailable": int((~enough).sum()),
        "train_counts": train.tolist(),
        "included": int(included.sum()),
        "excluded": excluded,
    }, included


def audit(row: dict, months: tuple[str, ...]) -> np.ndarray:
    result, mask = calendar(row["gaps"])
    other = {"gaps", "zero_trades", "quarantined", "boundary_fits", "max_kkt", "max_profile_error"}
    require(set(row) == set(result) | other, "calendar fields")
    match({key: row[key] for key in result}, result, "calendar from absent minutes")
    left, right = _range(row["gaps"])
    edges = pd.date_range(FIRST, STOP, freq="MS")
    absent = 0
    for a, b in itertools.pairwise(edges):
        if a.strftime("%Y-%m") in months:
            continue
        start, stop = int((a - FIRST) // MINUTE), int((b - FIRST) // MINUTE)
        n = int(np.maximum(0, np.minimum(right, stop) - np.maximum(left, start)).sum())
        require(n == stop - start, "minutes counted in an absent archive")
        absent += n
    for field, upper in [
        ("zero_trades", row["minutes"]),
        ("quarantined", LENGTH - row["minutes"] - absent),
        ("boundary_fits", row["fitted"]),
    ]:
        require(type(row[field]) is int and 0 <= row[field] <= upper, field)
    for key, maximum in (("max_kkt", 1e-8), ("max_profile_error", 1e-6)):
        v = row[key]
        if row["fitted"]:
            require(type(v) in (int, float) and 0 <= v <= maximum, key)
        else:
            require(v is None, key)
    return mask
