"""A single inequality on the Controls model. Six-hour forecasts only."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.paired import holm

from . import PLAN, ROOT, STUDY, digest
from .constraint_model import HORIZON, METHODS, WEEK, check, forecast, residual
from .evaluate import resample
from .features import HOUR, MINUTE, clock
from .replication import FILES, checksums, read_day
from .replication_sources import Cohort, checked_pins, load, pin_bytes
from .verify import match, read_json, require
from .walk import ANCHOR, LAG, last_refit, scores

PUBLIC = STUDY / "constraint"
ASSETS = ("BCHUSDT", "DOTUSDT", "ETCUSDT", "FILUSDT", "NEARUSDT", "UNIUSDT")
SAMPLE = Cohort(ASSETS, "2022-01-01", "2023-01-01", "2026-12-01")
DIAGNOSTIC = Cohort(("AVAXUSDT",), "2022-01-01", "2023-01-01", "2026-12-01")
AVAX_REFIT = pd.Timestamp("2025-10-12", tz="UTC")
PERIODS = {"primary": (SAMPLE.start, "2025-10-01"), "stress": ("2025-10-01", SAMPLE.end)}
DRAWS = 99_999


def pins(path: Path) -> dict:
    original = checked_pins(STUDY / "replication" / "minutes.json")
    raw = path.read_bytes()
    records = json.loads(raw)
    require(
        isinstance(records, dict)
        and records.keys() == SAMPLE.urls().keys()
        and raw == pin_bytes(records)
        and all(isinstance(x, str) and re.fullmatch("[a-f0-9]{64}", x) for x in records.values()),
        "constraint archive pins",
    )
    return records | {name: original[name] for name in DIAGNOSTIC.urls()}


def _times(left: str, right: str, freq="D"):
    return pd.date_range(left, right, freq=freq, inclusive="left", tz="UTC")


def _keys() -> pd.DataFrame:
    dates = _times(SAMPLE.start, SAMPLE.end)
    keys = pd.MultiIndex.from_product([dates.strftime("%Y-%m-%d"), ASSETS], names=["date", "asset"])
    return keys.to_frame(index=False)


def _daily(frame: pd.DataFrame, left: str, right: str) -> np.ndarray:
    hours = _times(left, right, "h")
    f = frame.loc[hours - LAG * HOUR, ["y", *METHODS]]
    within = hours + HORIZON * HOUR <= hours[-1] + HOUR
    valid = (within & f.notna().all(axis=1).to_numpy()).reshape(-1, 24).all(axis=1)
    sample = f.loc[np.repeat(valid, 24)]
    loss = scores(sample.y.to_numpy()[:, None], sample[list(METHODS)].to_numpy())
    require(np.isfinite(loss).all(), "nonfinite loss")
    result = np.full((len(valid), len(METHODS)), np.nan)
    result[valid] = loss.reshape(-1, 24, len(METHODS)).mean(axis=1)
    return result


def _stats(means: np.ndarray) -> dict:
    return {
        "means": dict(zip(METHODS, means.tolist(), strict=True)),
        "delta": {k: float(means[i] - means[-1]) for i, k in enumerate(METHODS[:-1])},
        "pct": {
            k: float(100 * (1 - means[-1] / means[i])) if means[i] else None
            for i, k in enumerate(METHODS[:-1])
        },
    }


def _diagnostic(cache: Path, manifest: dict) -> dict:
    table = clock(load(DIAGNOSTIC, "AVAXUSDT", cache, manifest))
    p, fits = forecast(table, AVAX_REFIT, AVAX_REFIT + WEEK)
    require(len(fits) == 1 and len(p) == 168 and p.notna().all().all(), "AVAX diagnostic clock")
    record = next(iter(fits.values()))
    mean = scores(p.y.to_numpy()[:, None], p[list(METHODS)].to_numpy()).mean(axis=0)
    slopes = {k: record[k] / record["weekly_scale"] for k in METHODS}
    return {
        "post_hoc": True,
        "cutoff": AVAX_REFIT.isoformat(),
        "n": len(p),
        "fit": record,
        "slopes": slopes,
        **_stats(mean),
    }


def build(cache: Path, manifest: dict) -> tuple[pd.DataFrame, dict, dict, dict]:
    """Train without resetting when the stress period starts. Never take a label over a scoring boundary."""
    markets, coverage, fits = [], {}, {}
    dates = _times(SAMPLE.start, SAMPLE.end)
    for asset in ASSETS:
        print("Replaying", asset, flush=True)
        bars = load(SAMPLE, asset, cache, manifest)
        table = clock(
            bars, start=pd.Timestamp(SAMPLE.history, tz="UTC"), end=pd.Timestamp(SAMPLE.end, tz="UTC")
        )
        gaps = table.missing.groupby((table.index - HOUR).floor("D")).sum()
        frame, fits[asset] = forecast(
            table, dates[0] - LAG * HOUR, dates[-1] + pd.Timedelta(days=1) - LAG * HOUR
        )
        rows = np.vstack([_daily(frame, start, stop) for start, stop in PERIODS.values()])
        markets.append(rows)
        coverage[asset] = {
            "minutes": len(bars),
            "short_minutes": bars.attrs["quarantined"],
            "missing_by_day": {str(d.date()): int(n) for d, n in gaps.items() if n},
            "zero_trades": int(table.zero.sum()),
            "excluded": dates[np.isnan(rows[:, 0])].strftime("%Y-%m-%d").tolist(),
        }
        del bars
    cube = np.stack(markets, axis=1)
    valid = np.isfinite(cube).all(axis=(1, 2))
    cube[~valid] = np.nan
    day = _keys()
    day["included"] = np.repeat(valid.astype(int), len(ASSETS))
    day[list(METHODS)] = cube.reshape(-1, len(METHODS))
    print("Replaying AVAX diagnostic", flush=True)
    return day, coverage, fits, _diagnostic(cache, manifest)


def inference(daily: np.ndarray) -> dict:
    diffs = daily[:, :-1] - daily[:, [-1]]
    observed = np.nanmean(diffs, axis=0)
    errors = resample(diffs, PLAN["primary_block"], DRAWS, PLAN["seed"]) - observed
    lo, hi = observed - np.quantile(errors, [0.9875, 0.0125], axis=0)
    p = (1 + (abs(errors) >= abs(observed)).sum(axis=0)) / (DRAWS + 1)
    adjusted = holm(p)
    return {
        key: {
            "delta": float(observed[i]),
            "lo": float(lo[i]),
            "hi": float(hi[i]),
            "p": float(p[i]),
            "holm": float(adjusted[i]),
            "improved": bool(observed[i] > 0 and adjusted[i] <= 0.05),
        }
        for i, key in enumerate(METHODS[:-1])
    }


def _weeks(dates: pd.DatetimeIndex, daily: np.ndarray) -> dict:
    """Only complete anchor-aligned, seven-date buckets can be named a worst week."""
    bucket = (dates - ANCHOR) // WEEK
    data = pd.DataFrame(daily, columns=METHODS)
    grouped = data.groupby(bucket)
    valid = grouped.count().eq(7).all(axis=1)
    means = grouped.mean().loc[valid]
    require(not means.empty, "no complete weeks")
    result = {}
    for key in METHODS:
        i = means[key].idxmax()
        result[key] = {
            "start": str((ANCHOR + int(i) * WEEK).date()),
            "loss": float(means.at[i, key]),
            "without": _stats(np.nanmean(daily[bucket != i], axis=0)),
        }
    return result


def _certificate(rows: list[dict]) -> dict:
    for row in rows:
        check(row)
    return {
        "windows": len(rows),
        "boundary": sum(r["controls"] < 0 for r in rows),
        "max_kkt": max(map(residual, rows)),
        "max_intercept": max(abs(r["intercept_gradient"]) for r in rows),
        "max_free": max(r["free_max"] for r in rows),
        "max_profile_error": max(r["profile_error"] for r in rows),
    }


def _period(name: str, dates: pd.DatetimeIndex, cube: np.ndarray, fits: dict) -> dict:
    use = np.isfinite(cube).all(axis=(1, 2))
    require(use.any() and not use[-1], "balanced period")
    daily = cube.mean(axis=1)
    market = cube[use].mean(axis=0)
    # A Sunday date can contain two distinct refits, one at the first start, one for the rest.
    served = set()
    for hour in (0, 23):
        served.update(last_refit(dates[use] + (hour - LAG) * HOUR).strftime("%Y-%m-%d"))
    active = {k: [fits[k][d] for d in sorted(served)] for k in ASSETS}
    result = {
        "start": PERIODS[name][0],
        "end_exclusive": PERIODS[name][1],
        "days": int(use.sum()),
        "n": int(use.sum()) * 24 * len(ASSETS),
        "excluded": dates[~use].strftime("%Y-%m-%d").tolist(),
        **_stats(daily[use].mean(axis=0)),
        "by_market": {k: {**_stats(market[i]), "kkt": _certificate(active[k])} for i, k in enumerate(ASSETS)},
        "omit_market": {k: _stats(np.delete(market, i, axis=0).mean(axis=0)) for i, k in enumerate(ASSETS)},
        "worst_week": _weeks(dates, daily),
        "kkt": _certificate([r for rows in active.values() for r in rows]),
    }
    if name == "primary":
        result["tests"] = inference(daily)
    return result


def _audit_diagnostic(packet: dict) -> None:
    record = packet["fit"]
    check(record)
    require(record["n"] == PLAN["training_hours"], "AVAX training rows")
    means = np.array([packet["means"][k] for k in METHODS], float)
    require((means >= 0).all(), "AVAX QLIKE")
    slopes = {k: record[k] / record["weekly_scale"] for k in METHODS}
    match(
        packet,
        {
            "cutoff": AVAX_REFIT.isoformat(),
            "n": 168,
            "post_hoc": True,
            "fit": record,
            "slopes": slopes,
            **_stats(means),
        },
        "AVAX diagnostic",
    )
    known = read_json(STUDY / "influence" / "summary.json")["models"]["controls"]["baseline"]
    match(slopes["controls"], known["slope_168"], "AVAX baseline slope", replay=True)
    match(float(means[0]), known["loss"], "AVAX baseline loss", replay=True)


def training_bounds(refit: pd.Timestamp, gaps: dict[str, int]) -> tuple[int, int]:
    """Conservative row counts when only the number of missing minutes per date is public.

    Endpoints are minutes relative to the refit. Each row needs 168 feature hours
    and six outcome hours, each with its own prior close. The embargo in between
    is outside both requirements except for the close preceding the first label.
    """
    maturity = 60 * np.arange(1 - PLAN["training_hours"], 1)
    cutoff = maturity - 60 * (LAG + HORIZON)
    feature_start = cutoff - 168 * 60 - 1
    outcome_start = maturity - HORIZON * 60 - 1
    # The first archive has no prior mark. Early windows may lack warm-up.
    history = (pd.Timestamp(SAMPLE.history, tz="UTC") - refit) // MINUTE
    forced = feature_start < history
    possible = forced.copy()
    for date, missing in gaps.items():
        day = (pd.Timestamp(date, tz="UTC") - refit) // MINUTE
        # A missing minute could fall anywhere on that date. Combine the two
        # disjoint intersections before bounding how many could fall outside.
        used = np.maximum(0, np.minimum(day + 1440, cutoff) - np.maximum(day, feature_start))
        used += np.maximum(0, np.minimum(day + 1440, maturity) - np.maximum(day, outcome_start))
        possible |= used > 0
        forced |= used + missing > 1440
    return int((~possible).sum()), int((~forced).sum())


def _audit_calendar(day: pd.DataFrame, coverage: dict, fits: dict) -> np.ndarray:
    require(
        list(day) == ["date", "asset", "included", *METHODS]
        and day.iloc[:, :2].equals(_keys())
        and pd.api.types.is_integer_dtype(day.included)
        and day.included.isin([0, 1]).all()
        and set(coverage) == set(fits) == set(ASSETS),
        "constraint daily grid",
    )
    dates = _times(SAMPLE.start, SAMPLE.end)
    history = _times(SAMPLE.history, SAMPLE.end)
    result = day[list(METHODS)].to_numpy(dtype=float).reshape(len(dates), len(ASSETS), -1)
    valid = day.included.to_numpy().reshape(len(dates), len(ASSETS)).astype(bool)
    require(
        (valid == valid[:, :1]).all()
        and np.isnan(result[~valid]).all()
        and np.isfinite(result[valid]).all()
        and (result[valid] >= 0).all(),
        "paired losses",
    )
    first = last_refit(dates - LAG * HOUR)
    last = last_refit(dates + (23 - LAG) * HOUR)
    expected = set(pd.date_range(first[0], last[-1], freq=WEEK).strftime("%Y-%m-%d"))
    omitted = set()
    for i, asset in enumerate(ASSETS):
        ledger = fits[asset]
        require(set(ledger) == expected, "weekly schedule")
        for rec in ledger.values():
            check(rec)
            require(PLAN["min_train"] <= rec["n"] <= PLAN["training_hours"], "training count")
        # The restriction is exactly inactive if no serving refit needed a boundary solve.
        active = {d for d, rec in ledger.items() if rec["controls"] < 0}
        inactive = ~first.strftime("%Y-%m-%d").isin(active) & ~last.strftime("%Y-%m-%d").isin(active)
        subset = result[valid[:, i] & inactive, i]
        require(np.array_equal(subset[:, 0], subset[:, 2]), "inactive restriction changed a forecast")
        q = coverage[asset]
        gaps = q["missing_by_day"]
        require(
            set(q) == {"minutes", "short_minutes", "missing_by_day", "zero_trades", "excluded"}
            and all(type(q[k]) is int for k in ("minutes", "short_minutes", "zero_trades"))
            and set(gaps) <= set(history.strftime("%Y-%m-%d"))
            and all(type(v) is int and 0 < v <= 1440 for v in gaps.values())
            and q["minutes"] + sum(gaps.values()) == len(history) * 1440
            and 0 <= q["short_minutes"] <= sum(gaps.values())
            and 0 <= q["zero_trades"] <= q["minutes"]
            and q["excluded"] == sorted(set(q["excluded"]))
            and all(str((pd.Timestamp(end) - HOUR).date()) in q["excluded"] for _, end in PERIODS.values()),
            "source counts or boundary",
        )
        for date, record in ledger.items():
            lo, hi = training_bounds(pd.Timestamp(date, tz="UTC"), gaps)
            require(lo <= record["n"] <= hi, "training count inconsistent with source coverage")
        omitted.update(q["excluded"])
    require(omitted == set(dates[~valid[:, 0]].strftime("%Y-%m-%d")), "balanced exclusions")
    return result


def summary(day: pd.DataFrame, coverage: dict, fits: dict, diagnostic: dict, manifest: dict) -> dict:
    cube = _audit_calendar(day, coverage, fits)
    _audit_diagnostic(diagnostic)
    dates = _times(SAMPLE.start, SAMPLE.end)
    periods = {}
    for name, (start, stop) in PERIODS.items():
        active = dates.isin(_times(start, stop))
        periods[name] = _period(name, dates[active], cube[active], fits)
    inputs = (
        "research/intraday/constraint-plan.md",
        "research/intraday/design.json",
        "research/intraday/replication/minutes.json",
        "research/intraday/influence/summary.json",
        "scripts/constraint.py",
        "src/intraday/constraint.py",
        "src/intraday/constraint_model.py",
        "src/intraday/evaluate.py",
        "src/evaluation/paired.py",
        "src/intraday/features.py",
        "src/intraday/walk.py",
        "src/models/variance.py",
        "src/intraday/replication_sources.py",
        "scripts/audit_intraday.py",
    )
    pinned = {name: manifest[name] for name in SAMPLE.urls()}
    return {
        "inputs": {name: digest(ROOT / name) for name in inputs},
        "minutes": hashlib.sha256(pin_bytes(pinned)).hexdigest(),
        "horizon": HORIZON,
        "draws": DRAWS,
        "block_days": PLAN["primary_block"],
        "seed": PLAN["seed"],
        "coverage": coverage,
        "fits": fits,
        "kkt": _certificate([r for x in fits.values() for r in x.values()]),
        "periods": periods,
        "avax": diagnostic,
    }


def verify(folder: Path = PUBLIC) -> dict:
    require(
        {p.name for p in folder.iterdir()} == {*FILES, "SHA256SUMS"}
        and all(p.is_file() and not p.is_symlink() for p in folder.iterdir()),
        "constraint inventory",
    )
    require(checksums(folder) == (folder / "SHA256SUMS").read_bytes(), "constraint SHA256SUMS")
    records = pins(folder / "minutes.json")
    packet = read_json(folder / "summary.json")
    computed = summary(read_day(folder), packet["coverage"], packet["fits"], packet["avax"], records)
    match(packet, computed, "constraint")
    return packet


def compare(day: pd.DataFrame, packet: dict, saved: dict) -> None:
    match(packet, saved, "constraint replay", replay=True)
    expected = read_day(PUBLIC)
    require(day.iloc[:, :3].equals(expected.iloc[:, :3]), "replayed dates and flags")
    require(
        np.allclose(day.iloc[:, 3:], expected.iloc[:, 3:], rtol=1e-8, atol=1e-10, equal_nan=True),
        "replayed daily QLIKE",
    )
