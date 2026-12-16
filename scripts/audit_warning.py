"""Rebuild the eight-market warning masks from cached minute closes, with optional independent refits."""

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


# A second, optional pass rebuilds both horizons. It never consumes a production
# feature, fitted coefficient, forecast or list of dates to include.
STARTS = pd.date_range(audit.TEST, audit.T1, freq="h", inclusive="left")
REPLICATION = audit.STUDY / "replication"


def refits(symbol, cache, pins, close, trades, coverage, masks, errors):
    # Complete the independent parser's inventory using the first, price-only pass.
    quality = {k: v for k, v in coverage.items() if k not in {"excluded", "reversed_minutes"}}
    ret = np.diff(np.log(close))
    quality.update(
        hours=len(close) // 60,
        trades=trades,
        flat_returns=int((ret == 0).sum()),
        max_abs_return_bp=float(np.nanmax(abs(ret)) * 10000),
    )
    clock, v, v5, x = audit.raw_hours(cache, pins, symbol, quality, errors)
    out = {}
    for h in audit.HORIZONS:
        panel, _ = audit.reconstruct(None, symbol, h, clock, x, v, v5, errors)
        p = panel.loc[STARTS].drop(columns="state")
        audit.require(
            np.array_equal(np.isfinite(p.controls), masks["available"]), f"{symbol} {h}h availability"
        )
        complete = np.isfinite(p).all(axis=1).to_numpy().reshape(-1, 24).all(axis=1)
        omitted = STARTS[::24][~complete].strftime("%Y-%m-%d").tolist()
        audit.require(omitted == coverage["excluded"][str(h)], f"{symbol} {h}h omitted dates")
        out[h] = (complete, audit.loss_frame(p, "y"))
    return out


def compare_parts(delta, warned, parts, label, errors):
    # Target starts identify the four disjoint contributions. Late 11 October
    # six-hour windows can overlap the excluded week without starting in it.
    dates = delta.index
    periods = {
        "before": dates < "2025-10-01",
        "week": (dates >= "2025-10-12") & (dates < "2025-10-19"),
        "later": dates >= "2026-01-01",
    }
    periods["other"] = ~np.logical_or.reduce(list(periods.values()))
    for key, where in periods.items():
        selected = delta[where & warned].dropna()
        reported = parts[key]
        audit.require((selected > 0).sum() == reported["wins"], f"{label} {key} wins")
        errors.check(
            "warning_sums",
            [selected.clip(lower=0).sum(), -selected.clip(upper=0).sum()],
            [reported["saved"], reported["cost"]],
            f"{label} {key} losses",
            atol=1e-8,
            rtol=1e-8,
        )


def reconcile(frames, flags, episodes, daily, errors):
    # A day must be complete for both horizons, every market and every model.
    calendar = np.logical_and.reduce([good for f in frames.values() for good, _ in f.values()])
    for symbol, panels in frames.items():
        for h, (_, loss) in panels.items():
            group = daily[(daily.asset == symbol) & (daily.horizon == h)]
            label = f"{symbol} {h}h"
            audit.require(
                group.date.tolist() == loss.index[::24].strftime("%Y-%m-%d").tolist(), f"{label} dates"
            )
            audit.require(np.array_equal(group.included, calendar), f"{label} balanced dates")
            means = loss.to_numpy().reshape(-1, 24, len(audit.MODELS)).mean(axis=1)
            means[~calendar] = np.nan
            errors.check(
                "market_days", means, group[list(audit.MODELS)], f"{label} QLIKE", atol=1e-8, rtol=1e-8
            )
        six = panels[6][1]
        delta = (six.controls - six.trailing).where(np.repeat(calendar, 24))
        for rule in ("gap", "levels"):
            compare_parts(
                delta, flags[symbol][rule], episodes[symbol][rule]["parts"], f"{symbol} {rule}", errors
            )
    return int(calendar.sum())


def verify(cache, episodes, *, refit=False):
    audit.checked_bytes(audit.STUDY / "design.json", audit.DESIGN)
    pins = json.loads(audit.checked_bytes(REPLICATION / "minutes.json", PINS))
    audit.require(set(episodes) == set(MARKETS), "warning market list")
    first = (audit.TEST - audit.T0) // audit.HOUR
    hours = (audit.T1 - audit.T0) // audit.HOUR
    totals = {"scheduled": len(MARKETS) * (hours - first), "available": 0, "gap": 0, "levels": 0}
    if refit:
        info = json.loads((REPLICATION / "summary.json").read_bytes())["cohorts"]["assets"]
        errors = audit.Comparisons()
        frames, flags = {}, {}
    for symbol in MARKETS:
        close = np.full(hours * 60, np.nan)
        trades = 0
        for month in pd.date_range(audit.T0, audit.T1, freq="MS", inclusive="left"):
            name = f"{symbol}-1m-{month:%Y-%m}.zip"
            minute, bars, _ = audit.read_month(cache / name, pins[name], month)
            close[minute - int(audit.T0.timestamp()) // 60] = bars[:, 0]
            trades += int(bars[:, 3].sum())
        actual = indicators(hourly(close), first)
        compare(symbol, actual, episodes[symbol])
        for key, flag in actual.items():
            totals[key] += int(flag.sum())
        if refit:
            flags[symbol] = actual
            frames[symbol] = refits(
                symbol, cache, pins, close, trades, info["coverage"][symbol], actual, errors
            )
    if refit:
        daily = pd.read_csv(REPLICATION / "daily.csv.gz", float_precision="round_trip")
        study = daily.loc[daily.cohort == "assets"]
        audit.require(len(study) == len(MARKETS) * len(audit.HORIZONS) * len(STARTS) // 24, "daily inventory")
        totals["days"] = reconcile(frames, flags, episodes, study, errors)
        totals["comparisons"] = errors.metrics
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True, help="directory of pinned replication ZIPs")
    parser.add_argument(
        "--refit", action="store_true", help="also solve both horizons and check the loss contributions"
    )
    args = parser.parse_args()
    saved = json.loads((audit.STUDY / "warning/episodes.json").read_bytes())
    print(json.dumps(verify(args.cache, saved, refit=args.refit), indent=2))
