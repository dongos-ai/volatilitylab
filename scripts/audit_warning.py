"""Rebuild the eight-market warning masks from cached minute closes, without fitting any models."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import audit_intraday as audit

MARKETS = ("ADAUSDT", "BNBUSDT", "DOGEUSDT", "LTCUSDT", "LINKUSDT", "AVAXUSDT", "ATOMUSDT", "TRXUSDT")
PINS = "086125935f963acfc6cac6f1452ba3bf8428a4b3fd697de67b6a629e877e193c"


def hourly(close):
    """Slot i ends at UTC hour i. A missing close invalidates both adjacent returns."""
    returns = np.diff(np.log(close), prepend=np.nan)
    return np.r_[np.nan, np.square(returns.reshape(-1, 60)).sum(axis=1)]


def indicators(rv, first):
    # Target starts run from first through the last hour in the archive, even with no outcome.
    cutoff = np.arange(first - 1, len(rv) - 2)
    refits, groups = np.unique(first + 168 * ((cutoff - first) // 168), return_inverse=True)
    training = refits[:, None] - 7 - np.arange(4320)
    audit.require(training.size and training.min() > 0, "warning history")
    variance = np.maximum(rv * 8760, 1e-8)
    day, week = (np.log(audit.mean_window(variance, k)) for k in (24, 168))
    gap = week - day
    # With valid source bars, 168 complete hours suffice for every historical input.
    valid = np.isfinite(week)
    # The embargo skips i+1. Only training rows require all six hours i+2 through i+7.
    complete = np.lib.stride_tricks.sliding_window_view(np.isfinite(rv), 6).all(axis=1)
    eligible = valid[training] & complete[training + 2]
    audit.require((eligible.sum(axis=1) >= 2880).all(), "warning training count")

    def exceeds(series):
        maximum = np.where(eligible, series[training], -np.inf).max(axis=1)
        return valid[cutoff] & (series[cutoff] > maximum[groups])

    return {"available": valid[cutoff], "gap": exceeds(gap), "levels": exceeds(week) | exceeds(-day)}


def compare(symbol, actual, saved):
    for key, observed in actual.items():
        spans = saved[key] if key == "available" else saved[key]["runs"]
        expected = np.zeros(len(observed), dtype=bool)
        previous = -1
        for left, right in spans:
            audit.require(
                type(left) is int and type(right) is int and previous < left < right <= len(expected),
                f"{symbol} {key} span",
            )
            expected[left:right] = True
            previous = right
        audit.require(np.array_equal(observed, expected), f"{symbol} {key} indicators")


def verify(cache, episodes):
    audit.checked_bytes(audit.STUDY / "design.json", audit.DESIGN)
    pins = json.loads(audit.checked_bytes(audit.STUDY / "replication/minutes.json", PINS))
    audit.require(set(episodes) == set(MARKETS), "warning market list")
    first = (audit.TEST - audit.T0) // audit.HOUR
    hours = (audit.T1 - audit.T0) // audit.HOUR
    totals = {"scheduled": len(MARKETS) * (hours - first), "available": 0, "gap": 0, "levels": 0}
    for symbol in MARKETS:
        close = np.full(hours * 60, np.nan)
        for month in pd.date_range(audit.T0, audit.T1, freq="MS", inclusive="left"):
            name = f"{symbol}-1m-{month:%Y-%m}.zip"
            minute, bars, _ = audit.read_month(cache / name, pins[name], month)
            close[minute - int(audit.T0.timestamp()) // 60] = bars[:, 0]
        actual = indicators(hourly(close), first)
        compare(symbol, actual, episodes[symbol])
        for key, flag in actual.items():
            totals[key] += int(flag.sum())
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True, help="directory of pinned replication ZIPs")
    args = parser.parse_args()
    saved = json.loads((audit.STUDY / "warning/episodes.json").read_bytes())
    print(json.dumps(verify(args.cache, saved), indent=2))
