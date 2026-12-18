"""Recompute prospective forecasts and available outcomes from a private, offline cache.

Run python -I scripts/audit_pilot.py --cache data_cache/intraday after seeding
the minute archives and running forward.py reproduce. This script never
downloads data or writes records. Use check_pilot.py for chain and public times.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from . import audit_intraday as core
else:  # -I excludes the script directory.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import audit_intraday as core

require = core.require
HOUR = core.HOUR
MINUTE = pd.Timedelta(minutes=1)
HISTORY = 270 * 24
WEEK = 168 * HOUR


def rest(cache: Path, symbol: str, start: pd.Timestamp, stop: pd.Timestamp) -> np.ndarray:
    """Read exactly the requested half-open interval in the issuer's 960-minute pages."""
    pages = []
    left, limit = (int(t.timestamp()) * 1000 for t in (start, stop))
    while left < limit:
        right = min(limit, left + 960 * 60_000)
        path = cache / "rest" / f"{symbol}-{left}-{right}.json"
        rows = json.loads(core.checked_bytes(path, path.with_suffix(".sha256").read_text().strip()))
        require(
            isinstance(rows, list)
            and len(rows) == (right - left) // 60_000
            and all(
                isinstance(row, list)
                and len(row) == 12
                and type(row[0]) is type(row[6]) is int
                and row[0] == left + i * 60_000
                and row[6] == row[0] + 59_999
                for i, row in enumerate(rows)
            ),
            f"{symbol} REST minute clock",
        )
        bars = np.array([[r[4], r[7], r[10]] for r in rows], dtype="<f8")
        price, value, bought = bars.T
        require(
            np.isfinite(bars).all() and (price > 0).all() and (value >= bought).all() and (bought >= 0).all(),
            f"{symbol} REST values",
        )
        pages.append(bars)
        left = right
    return np.concatenate(pages)


def history(cache: Path, pins: dict, symbol: str, cutoff: pd.Timestamp, fingerprint: str) -> np.ndarray:
    """The fixed December pilot has a complete minute clock, including the prior close."""
    start = cutoff - HISTORY * HOUR - MINUTE
    require(start < core.T1 < cutoff, "pilot archive boundary")
    first = int(start.timestamp()) // 60
    parts = []
    for month in pd.date_range(start.replace(day=1).normalize(), core.T1, freq="MS", inclusive="left"):
        name = f"{symbol}-1m-{month:%Y-%m}.zip"
        stamps, bars, _ = core.read_month(cache / name, pins[name], month)
        begin = max(first, int(month.timestamp()) // 60)
        end = int((month + pd.offsets.MonthBegin()).timestamp()) // 60
        keep = stamps >= begin
        require(np.array_equal(stamps[keep], np.arange(begin, end)), f"{name} incomplete pilot history")
        parts.append(bars[keep, :3])
    parts.append(rest(cache, symbol, core.T1, cutoff))
    values = np.concatenate(parts, dtype="<f8")
    minutes = np.arange(first, int(cutoff.timestamp()) // 60, dtype="<i8")
    require(len(values) == len(minutes) == 60 * HISTORY + 1, "pilot input length")
    digest = hashlib.sha256((minutes * 60_000_000).astype("<i8").tobytes())
    digest.update(values.tobytes())
    require(digest.hexdigest() == fingerprint, f"{symbol} pilot input digest")
    return values


def features(bars: np.ndarray, cutoff: pd.Timestamp):
    """Build the hourly design from observed minutes only. The first row supplies the prior close."""
    price = bars[:, 0]
    r = np.log(price[1:] / price[:-1]).reshape(-1, 60)
    cash, buys = bars[1:, 1:].reshape(-1, 60, 2).transpose(2, 0, 1)
    volume = cash.sum(axis=1)
    rv = np.square(r).sum(axis=1)
    bv = abs(r[:, 1:] * r[:, :-1]).sum(axis=1) * (30 * np.pi / 59)
    times = pd.date_range(end=cutoff, periods=len(rv), freq="h")
    target = times + HOUR
    hour = target.hour * (np.pi / 12)
    weekday = target.dayofweek * (2 * np.pi / 7)

    def divide(x, y):
        return np.divide(x, y, out=np.zeros_like(y), where=y != 0)

    x = np.column_stack(
        [
            *[np.log(core.mean_window(np.maximum(1e-8, rv * 8760), n)) for n in (1, 6, 24, 168)],
            np.sin(hour),
            np.cos(hour),
            np.sin(weekday),
            np.cos(weekday),
            np.maximum(0, rv - bv) / np.maximum(1e-8 / 8760, rv),
            divide(np.square(r.clip(max=0)).sum(axis=1), rv),
            divide(r.sum(axis=1), np.sqrt(rv)),
            np.log(volume.clip(min=1) / core.mean_window(volume, 24).clip(min=1)),
            divide(abs(2 * buys.sum(axis=1) - volume), volume),
            core.impulses(r, cash, buys),
        ]
    )
    require(np.isfinite(x[167:]).all(), "pilot feature history")
    return times, x, rv


def refit(times, x, rv, h, errors):
    """Reconstruct the 1,440 mature ratios and the point forecast at this cutoff."""
    cutoff = times[-1]
    maturity = times + (h + 1) * HOUR
    y = core.future(rv, h)
    past = np.flatnonzero((maturity > cutoff - 1440 * HOUR) & (maturity <= cutoff))
    require(len(past) == 1440 and np.isfinite(y[past]).all(), "pilot calibration clock")
    origins = np.r_[past, len(times) - 1]
    fits = core.TEST + ((times[origins] - core.TEST) // WEEK) * WEEK
    points = np.empty((len(origins), len(core.MODELS)))
    points[:, 0] = np.exp(x[origins, 2])
    # HAR, Jump, Controls, rotated placebo, and Controls plus the actual reversal.
    columns = (slice(8), slice(11), slice(16), slice(17), [*range(16), 17])
    for fit in fits.unique():
        train = np.flatnonzero((maturity > fit - 4320 * HOUR) & (maturity <= fit))
        require(len(train) == 4320 and train[0] >= 167, "pilot training clock")
        use = fits == fit
        for j, selected in enumerate(columns, 1):
            a, b = core.profile_fit(x[train][:, selected], y[train], errors)
            points[use, j] = np.exp(a + x[origins[use]][:, selected] @ b)
    require(np.isfinite(points).all() and (points > 0).all(), "pilot fitted variance")
    ratios = y[past, None] / points[:-1]
    quantiles = np.sqrt(points[-1] * np.quantile(ratios, core.PROBS, axis=0)).T
    return fits[-1], points[-1], quantiles


def check_issue(cache, pins, body, stamp, errors):
    cutoff = stamp.floor("h")
    require(
        cutoff + MINUTE <= stamp < cutoff + 55 * MINUTE
        and body["cutoff"] == cutoff.isoformat()
        and body["start"] == (cutoff + HOUR).isoformat()
        and body["study_sha256"] == core.DESIGN,
        "pilot issue clock or design",
    )
    require(len(body["forecasts"]) == len(core.SYMBOLS) * len(core.HORIZONS), "pilot forecast count")
    rows = iter(body["forecasts"])
    forecasts = {}
    for symbol in core.SYMBOLS:
        bars = history(cache, pins, symbol, cutoff, body["inputs"][symbol])
        times, x, rv = features(bars, cutoff)
        state = "high" if x[-1, 2] > np.quantile(x[-721:-1, 2], 0.75) else "ordinary"
        for h in core.HORIZONS:
            row = next(rows)
            fit, point, quantiles = refit(times, x, rv, h, errors)
            label = f"{symbol} {cutoff} {h}h"
            require(
                row["symbol"] == symbol
                and row["horizon"] == h
                and row["fit"] == fit.isoformat()
                and row["state"] == state
                and set(row["models"]) == set(core.MODELS),
                f"{label} forecast metadata",
            )
            values = [row["models"][model] for model in core.MODELS]
            for key, actual in (("variance", point), ("quantiles", quantiles)):
                errors.check(key, actual, [v[key] for v in values], f"{label} {key}", atol=1e-12, rtol=1e-8)
            forecasts[symbol, h] = point
    return cutoff + HOUR, forecasts


def check_score(cache, body, stamp, issue, errors):
    start, forecasts = issue
    h = body["horizon"]
    require(type(h) is int and h in core.HORIZONS, "pilot score horizon")
    end = start + h * HOUR
    require(body["end"] == end.isoformat() and stamp >= end + MINUTE, "pilot score clock")
    for symbol, row in zip(core.SYMBOLS, body["results"], strict=True):
        prices = rest(cache, symbol, start - MINUTE, end)[:, 0]
        require(
            row["symbol"] == symbol
            and hashlib.sha256(prices.astype("<f8").tobytes()).hexdigest() == row["input_sha256"],
            f"{symbol} outcome digest",
        )
        actual = max(1e-8, 8760 / h * np.square(np.log(prices[1:] / prices[:-1])).sum())
        errors.check("realised", actual, row["variance"], f"{symbol} realised", atol=1e-12, rtol=1e-10)
        ratio = actual / forecasts[symbol, h]
        losses = [row["qlike"][m] for m in core.MODELS]
        errors.check("qlike", ratio - 1 - np.log(ratio), losses, f"{symbol} loss", atol=1e-8, rtol=1e-8)


def audit(cache: Path, ledger: Path) -> dict:
    core.checked_bytes(core.STUDY / "design.json", core.DESIGN)
    pins = json.loads(core.checked_bytes(core.STUDY / "minutes.json", core.MINUTES))
    errors = core.Comparisons()
    batches, settled = {}, set()
    for path in sorted(ledger.glob("*.json")):
        event = json.loads(path.read_bytes())
        body = event["body"]
        stamp = pd.Timestamp(event["recorded"])
        require(str(stamp.tz) == "UTC", "pilot UTC timestamp")
        if event["type"] == "issue":
            require(event["hash"] not in batches, "duplicate pilot issue")
            batches[event["hash"]] = check_issue(cache, pins, body, stamp, errors)
        else:
            key = (body["issue"], body["horizon"])
            require(event["type"] == "score" and key[0] in batches and key not in settled, "pilot score join")
            check_score(cache, body, stamp, batches[key[0]], errors)
            settled.add(key)
    require(batches, "empty pilot")
    issued = len(batches) * len(core.SYMBOLS) * len(core.HORIZONS)
    scored = len(settled) * len(core.SYMBOLS)
    return {
        "issued": issued,
        "settled": scored,
        "pending": issued - scored,
        "issue_fingerprints": len(batches) * len(core.SYMBOLS),
        "outcome_fingerprints": scored,
        "comparisons": errors.metrics,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, default=core.STUDY / "forward")
    args = parser.parse_args()
    print(json.dumps(audit(args.cache, args.ledger), indent=2, allow_nan=False))
