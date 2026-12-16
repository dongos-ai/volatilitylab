"""Separate market composition, calendar loss and date reweighting in a fixed universe."""

from __future__ import annotations

import gzip
import math
from pathlib import Path

import numpy as np
import pandas as pd

from . import ROOT, STUDY, digest, encode
from .universe_calendar import DATES, audit
from .verify import match, read_json, require

PUBLIC = STUDY / "universe"
FILES = ("inventory.json", "minutes.json", "daily.csv.gz", "summary.json")
MODELS = ("har", "controls", "reversal", "rotated", "restricted")
COLUMNS = ["date", "asset", "included", *MODELS]
CONTRASTS = (
    ("controls", "reversal"),
    ("controls", "rotated"),
    ("controls", "restricted"),
    ("har", "restricted"),
)


def pool(frame: pd.DataFrame) -> dict:
    """One row is one market on one complete day. No interpolation or weighting by liquidity."""
    stats = {
        "markets": int(frame.asset.nunique()),
        "dates": int(frame.date.nunique()),
        "rows": len(frame),
        "cases": len(frame) * 24,
    }
    if frame.empty:
        return {**stats, "means": None, "contrasts": None}
    means = {k: math.fsum(frame[k]) / len(frame) for k in MODELS}
    contrasts = {}
    for base, model in CONTRASTS:
        delta = math.fsum(frame[base] - frame[model]) / len(frame)
        contrasts[model + "_vs_" + base] = {
            "delta": delta,
            "pct": 100 * delta / means[base] if means[base] else None,
        }
    return {**stats, "means": means, "contrasts": contrasts}


def decompose(full: pd.DataFrame, end: pd.DataFrame) -> dict | None:
    if end.empty:
        return None

    def group(rows):
        gaps = (rows.controls - rows.reversal).groupby(rows.date)
        return gaps.agg(["mean", "size"])

    left, right = group(full), group(end)
    common = left.loc[right.index]
    a = math.fsum(full.controls - full.reversal) / len(full)
    b = math.fsum(end.controls - end.reversal) / len(end)
    ac = math.fsum(common["mean"] * common["size"]) / int(common["size"].sum())
    bc = math.fsum(right["mean"] * common["size"]) / int(common["size"].sum())
    return {
        "shared_dates": len(common),
        "lost_dates": len(left) - len(right),
        "all": a,
        "all_shared": ac,
        "endpoint_reweighted": bc,
        "endpoint": b,
        "lost_calendar": ac - a,
        "composition": bc - ac,
        "date_weights": b - bc,
        "total": b - a,
    }


def analyze(daily: pd.DataFrame, endpoints: dict[str, bool]) -> dict:
    active = daily.loc[daily.included == 1]
    keep = active.asset.isin([k for k, v in endpoints.items() if v])
    excluded = active.date.between("2025-10-10", "2025-10-18")
    result = {
        "all": pool(active),
        "endpoint": pool(active[keep]),
        "other": pool(active[~keep]),
        "decomposition": decompose(active, active[keep]),
        "by_asset": {k: pool(active[active.asset == k]) for k in endpoints},
        "omit": {k: pool(active[active.asset != k]) for k in endpoints},
        "years": {str(y): pool(active[active.date.str[:4] == str(y)]) for y in range(2023, 2027)},
        "omit_event": pool(active[~excluded]),
    }
    if result["decomposition"] is not None:
        d = result["decomposition"]
        match(d["all"], result["all"]["contrasts"]["reversal_vs_controls"]["delta"], "before selection")
        match(
            d["endpoint"], result["endpoint"]["contrasts"]["reversal_vs_controls"]["delta"], "after selection"
        )
        match(
            math.fsum(d[k] for k in ("lost_calendar", "composition", "date_weights")),
            d["total"],
            "attribution",
        )
    return result


def sources() -> dict:
    paths = (
        "research/intraday/design.json",
        "research/intraday/universe-plan.md",
        "research/intraday/universe/inventory.json",
        "research/intraday/universe/minutes.json",
        "src/models/variance.py",
        "scripts/audit_intraday.py",
        "scripts/universe.py",
        *(
            "src/intraday/" + name + ".py"
            for name in (
                "__init__",
                "features",
                "walk",
                "constraint_model",
                "sources",
                "replication_sources",
                "universe_sources",
                "universe_calendar",
                "universe_fit",
                "universe",
            )
        ),
    )
    return {p: digest(ROOT / p) for p in paths}


def validate(rows: pd.DataFrame, coverage: dict, assets: tuple[str, ...], months: dict[str, tuple[str, ...]]):
    """Reconstruct the membership of every cell independently of the estimator."""
    require(set(coverage) == set(assets) and len(set(assets)) == len(assets), "selected markets")
    keys = pd.MultiIndex.from_product([DATES.strftime("%Y-%m-%d"), assets])
    require(
        rows.columns.tolist() == COLUMNS and pd.MultiIndex.from_frame(rows[["date", "asset"]]).equals(keys),
        "complete market calendar in rank order",
    )
    valid = np.column_stack([audit(coverage[k], months[k]) for k in assets]).ravel()
    require(rows.included.dtype.kind in "iu" and np.array_equal(rows.included, valid), "incorrect inclusion")
    require(all(rows[k].dtype.kind in "if" for k in MODELS), "numeric scores")
    losses = rows[list(MODELS)].to_numpy(float)
    require(
        np.isnan(losses[~valid]).all() and np.isfinite(losses[valid]).all() and (losses[valid] >= 0).all(),
        "invalid or nonempty excluded loss",
    )


def summary(day: pd.DataFrame, coverage: dict) -> dict:
    from .universe_sources import available, inventory

    selected = inventory()
    validate(day, coverage, selected, {k: available(k) for k in selected})
    return {
        "horizon": 6,
        "selection_month": "2022-11",
        "ranking": list(selected),
        "inputs": sources(),
        "coverage": coverage,
        **analyze(day, {k: coverage[k]["endpoint"] for k in selected}),
    }


def replay(cache: Path, download: bool) -> tuple[pd.DataFrame, dict]:
    from .universe_fit import evaluate
    from .universe_sources import load, prepare, reconcile

    assets = prepare(cache, download=download)
    parts = []
    coverage = {}
    for asset in assets:
        print("Refitting", asset, flush=True)
        bars = load(asset, cache)
        reconcile(asset, cache)
        df, coverage[asset] = evaluate(bars)
        require(df.index.equals(DATES), "forecast dates")
        parts.append(df.assign(date=DATES.strftime("%Y-%m-%d"), asset=asset)[COLUMNS])
    # Stable sorting puts same-day symbols back in rank order.
    rows = pd.concat(parts, ignore_index=True).sort_values("date", kind="stable", ignore_index=True)
    return rows, summary(rows, coverage)


def checksums(folder: Path) -> bytes:
    return "".join(f"{digest(folder / k)}  {k}\n" for k in FILES).encode()


def save(folder: Path, day: pd.DataFrame, report: dict):
    folder.mkdir(exist_ok=False, parents=True)
    for pin in FILES[:2]:
        (folder / pin).write_bytes((PUBLIC / pin).read_bytes())
    raw = day.to_csv(index=False, lineterminator="\n", float_format="%.17g").encode()
    (folder / "daily.csv.gz").write_bytes(gzip.compress(raw, mtime=0))
    (folder / "summary.json").write_bytes(encode(report))
    (folder / "SHA256SUMS").write_bytes(checksums(folder))


def verify(folder: Path = PUBLIC) -> tuple[pd.DataFrame, dict]:
    require(
        {p.name for p in folder.iterdir()} == {*FILES, "SHA256SUMS"}
        and all(p.is_file() and not p.is_symlink() for p in folder.iterdir()),
        "universe file inventory",
    )
    require((folder / "SHA256SUMS").read_bytes() == checksums(folder), "universe digest")
    require(all(digest(folder / k) == digest(PUBLIC / k) for k in FILES[:2]), "changed source inventory")
    daily = pd.read_csv(
        folder / "daily.csv.gz", keep_default_na=False, na_values=[""], float_precision="round_trip"
    )
    result = read_json(folder / "summary.json")
    match(result, summary(daily, result["coverage"]), "endpoint comparison")
    return daily, result


def compare(daily, packet):
    old, published = verify()
    require(
        old[COLUMNS[:3]].equals(daily[COLUMNS[:3]])
        and np.allclose(old[list(MODELS)], daily[list(MODELS)], rtol=1e-8, atol=1e-10, equal_nan=True),
        "replayed daily calendar and losses",
    )
    match(packet, published, "replayed universe", replay=True)
