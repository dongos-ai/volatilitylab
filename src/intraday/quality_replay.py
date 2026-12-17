"""Drop complete hours implicated by the cross-check and rerun the original forecasting code."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from . import ASSETS, HORIZONS, MODELS, PLAN, STUDY
from .evaluate import (
    QUANTILE_COLUMNS,
    balanced,
    distributions,
    inference,
    losses_by_day,
)
from .features import HOUR, clock
from .reserve_clock import sensitivity
from .reserve_study import (
    EARLIER,
    REPORT,
    changes,
    from_bars,
    inspect,
    record,
    schedule,
    sources,
    totals,
)
from .sources import load_bars
from .transaction_check import DAILY
from .verify import read_daily, read_json, require
from .walk import ANCHOR, DISTRIBUTIONS, LAG, QUANTILES, build_table, scores, warmup


def exclusions(months: dict, days: dict):
    """UTC starts, counting overlapping findings once. No replacement values."""
    skipped = defaultdict(set)
    for name, row in months.items():
        start = pd.Timestamp(name[-11:-4] + "-01", tz="UTC")
        skipped[name.split("-")[0]].update(start + i * HOUR for i, _ in row["differences"])
    for name in DAILY.values():
        start = pd.Timestamp(name[-14:-4], tz="UTC")
        skipped[name.split("-")[0]].update(
            start + (row["minute"] // 60) * HOUR for row in days[name]["mismatches"]
        )
    return {k: pd.DatetimeIndex(sorted(v)) for k, v in skipped.items() if v}


def omit(bars, hours):
    return bars.loc[~bars.index.floor("h").isin(hours)]


def changed(a, b, columns):
    left, right = (p[list(columns)].to_numpy() for p in (a, b))
    require(a.index.equals(b.index) and np.array_equal(np.isnan(left), np.isnan(right)), "changed sample")
    moves = ~np.isclose(left, right, rtol=0, atol=1e-10, equal_nan=True)
    locations = np.flatnonzero(moves.any(axis=1))
    return {
        "values": int(moves.sum()),
        "origins": len(locations),
        "first_start": (a.index[locations[0]] + LAG * HOUR).isoformat() if len(locations) else None,
        "last_start": (a.index[locations[-1]] + LAG * HOUR).isoformat() if len(locations) else None,
        "largest_abs": float(np.nanmax(np.abs(left - right), initial=0.0)),
    }


def compare(bars, hours):
    results, original, filtered = {}, {}, {}
    start = warmup(ANCHOR)
    tables = [clock(source) for source in (bars, omit(bars, hours))]
    for h in HORIZONS:
        (a, before), (b, after) = (build_table(table, h, start) for table in tables)
        original[h], filtered[h] = a, b
        reduced = [
            {"cutoff": x["cutoff"], "lost": x["count"] - y["count"]}
            for x, y in zip(before, after, strict=True)
            if x["count"] != y["count"]
        ]
        # Include forecasts used for calibration. Then compare every in-scope issue
        # before the more restrictive complete-day filter of the paper.
        cut = ANCHOR - LAG * HOUR
        last = pd.Timestamp(PLAN["last_exclusive"], tz="UTC") - (LAG + h) * HOUR
        left, right = a.loc[cut:last], b.loc[cut:last]
        require(left[["y", "y5", "state", "fit"]].equals(right[["y", "y5", "state", "fit"]]), "outcomes")
        results[str(h)] = {
            "hours_removed": len(hours),
            "reduced_fits": reduced,
            "warmup": changed(a.loc[: cut - HOUR], b.loc[: cut - HOUR], MODELS),
            "issued": int(left.controls.notna().sum()),
            "point": changed(left, right, MODELS),
            "quantiles": changed(left, right, QUANTILE_COLUMNS),
        }
    return results, original, filtered


def reference_days():
    daily = read_daily(STUDY / "evidence" / "daily.csv.gz")
    return daily[daily.period == "primary"].drop(columns="period").reset_index(drop=True)


def score_rows(before, after):
    """Publish only the changed daily means so the paired test can run offline."""
    start, end = ANCHOR, pd.Timestamp(PLAN["transport"], tz="UTC")
    old, cal = balanced(before, start, end)
    new, updated = balanced(after, start, end)
    require(updated.equals(cal), "changed evaluation calendar")
    a, b = losses_by_day(old, cal), losses_by_day(new, cal)
    ref = reference_days()
    require(
        a[["included", "horizon"]].equals(ref[["included", "horizon"]]) and a.date.eq(ref.date).all(), "dates"
    )
    require(
        np.allclose(a[list(MODELS)], ref[list(MODELS)], atol=1e-9, rtol=1e-8, equal_nan=True),
        "original scores",
    )
    changed_dates = (a[list(MODELS)] - b[list(MODELS)]).abs().max(axis=1) > 1e-12
    rows = [
        [str(row.date.date()), int(row.horizon), *(float(row[k]) for k in MODELS)]
        for _, row in b.loc[changed_dates].iterrows()
    ]
    metrics = {}
    for name, data in (("before", old), ("after", new)):
        metrics[name] = {}
        for h, frame in data.items():
            summary = {}
            for k in DISTRIBUTIONS:
                d = distributions(frame, k)
                summary[k] = {"pinball_pp": d["pinball_pp"], "coverage80": d["coverage"]["80"]["rate"]}
            metrics[name][str(h)] = summary
    reported = {}
    for h in HORIZONS:
        issued, alternative = old[h], new[h]
        require(
            issued.index.equals(alternative.index) and issued.asset.equals(alternative.asset), "paired rows"
        )
        counts = {}
        for label, cols in (
            ("points", MODELS),
            ("model_quantiles", [k + "_" + q for k in MODELS for q in QUANTILES]),
            ("unconditional", ["unconditional_" + q for q in QUANTILES]),
        ):
            left, right = (p[list(cols)].to_numpy() for p in (issued, alternative))
            changed_values = np.abs(left - right) > 1e-10
            counts[label] = {
                "total": left.size,
                "different": int(changed_values.sum()),
                "origins": int(changed_values.any(axis=1).sum()),
            }
        reported[str(h)] = counts
    return {"days": rows, "scores": recompute(rows), "calibration": metrics, "scored_changes": reported}


def recompute(rows):
    daily = reference_days()
    seen = set()
    for date, h, *means in rows:
        require(type(h) is int and h in HORIZONS and (date, h) not in seen, "duplicate daily comparison")
        seen.add((date, h))
        day = pd.Timestamp(date, tz="UTC")
        mask = daily.date.eq(day) & daily.horizon.eq(h) & daily.included
        require(mask.sum() == 1 and str(day.date()) == date, "unknown evaluation day")
        require(
            len(means) == len(MODELS) and all(type(v) is float and np.isfinite(v) and v >= 0 for v in means),
            "loss",
        )
        daily.loc[mask, list(MODELS)] = means
    paired = inference(daily, primary=True)
    return {
        str(h): {
            key: {k: paired[h][key][k] for k in ("pct", "delta", "lo", "hi", "adjusted_p")}
            for key in PLAN["primary"]
        }
        for h in HORIZONS
    }


def additional(period, cache, bad):
    original = read_json(REPORT / "summary.json")["periods"]["earlier"]
    rows, common, spans = {}, {}, {}
    for asset, hours in bad.items():
        if asset in ASSETS:
            continue
        bars = sensitivity(period, asset, cache, sources())
        old, old_alert = from_bars(period, bars)
        new, new_alert = from_bars(period, omit(bars, hours))
        require(old.y.equals(new.y) and old.controls.notna().all() and old.y.notna().all(), "sample")
        starts = schedule(period)
        entry = record(period, new, new_alert)
        rows[asset] = inspect(starts, entry)
        spans[asset] = entry["scored"]

        # Debit and settle the earlier policy on its original, full path.
        # Slice its losses only after all forecasts have been issued.
        mask = new.controls.notna().to_numpy()
        c, t, y, har = (old[k].to_numpy() for k in ("controls", "trailing", "y", "har"))
        forecasts = {"controls": c, "har": har, **changes(c, t, old_alert, y)}
        common[asset] = {
            "scored": int(mask.sum()),
            "loss": {k: float(scores(y[mask], v[mask]).sum()) for k, v in forecasts.items()},
        }
    return {
        "replacements": rows,
        "spans": spans,
        "on_same_cases": common,
        "pooled": totals(list((original | rows).values())),
        "before_on_same_cases": totals(list((original | common).values())),
    }


def stress(cache: Path, months: dict, days: dict):
    bad = exclusions(months, days)
    require(set(bad) == {*ASSETS, "TRXUSDT", "LINKUSDT"}, "unexpected market coverage")
    main, original, filtered = {}, {}, {}
    for k in ASSETS:
        main[k], before, after = compare(load_bars(k, cache / "intraday"), bad[k])
        for h in HORIZONS:
            original[k, h], filtered[k, h] = before[h], after[h]
    scores = score_rows(original, filtered)
    del original, filtered
    return {
        "hours": {k: len(v) for k, v in bad.items()},
        "main": main,
        "primary": scores,
        "earlier": additional(EARLIER, cache / "replication", bad),
    }
