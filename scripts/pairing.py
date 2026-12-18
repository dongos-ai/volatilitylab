"""Check the descriptive same-shock decomposition or rebuild it from local minute archives."""

from __future__ import annotations

import argparse
import gzip
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.intraday import ASSETS, HORIZONS, ROOT, STUDY, digest, encode
from src.intraday.pairing import COLUMNS_OUT, COUNTS, KEYS, LOSSES, calendar, replay
from src.intraday.study import REFERENCE, private
from src.intraday.verify import match, read_daily, read_json, require

PUBLIC = STUDY / "pairing"
DATA = "by-fit.csv.gz"
FILES = (
    "research/intraday/design.json",
    "research/intraday/minutes.json",
    "research/intraday/pairing-plan.md",
    "research/intraday/evidence/daily.csv.gz",
    "research/intraday/evidence/summary.json",
    "src/intraday/pairing.py",
    "src/intraday/features.py",
    "src/intraday/sources.py",
    "src/intraday/walk.py",
    "src/models/variance.py",
    "scripts/pairing.py",
    "scripts/audit_pairing.py",
    "scripts/audit_intraday.py",
)


def partition(d):
    """Keep the denominator fixed for contributions but local for within-group gains."""
    sums = d[LOSSES].sum().to_dict()
    total = sums["controls"]
    require(total > 0 and sums["reversal"] > 0 and sums["product"] > 0, "pairing denominator")
    result = {
        **{k: int(d[k].sum()) for k in COUNTS},
        "means": {k: float(sums[k] / d.n.sum()) for k in LOSSES},
        "reversal_vs_controls": 100 * (total - sums["reversal"]) / total,
        "product_vs_controls": 100 * (total - sums["product"]) / total,
        "product_vs_reversal": 100 * (sums["reversal"] - sums["product"]) / sums["reversal"],
        "split_vs_product": 100 * (sums["product"] - sums["split"]) / sums["product"],
        "fixed_covariance": 100 * (sums["substituted"] - sums["reversal"]) / total,
        "insert_last": 100 * (sums["neutral"] - sums["reversal"]) / total,
        "insert_first": 100 * (total - sums["inserted"]) / total,
    }
    for name, group in (("negative", d[d.slope < 0]), ("nonnegative", d[d.slope >= 0])):
        denom = float(group.controls.sum())
        diff = float((group.controls - group.reversal).sum())
        result[name] = {
            "n": int(group.n.sum()),
            "gain": 100 * diff / denom if denom else None,
            "contribution_pp": 100 * diff / total,
        }
    return result


def validate(d):
    require(list(d.columns) == COLUMNS_OUT, "pairing columns")
    require(not d.duplicated(KEYS).any() and not d.isna().any().any(), "missing or repeated refits")
    require(all(pd.api.types.is_integer_dtype(d[k]) for k in ["horizon", *COUNTS]), "pairing counts")
    require(d[COUNTS].ge(0).all().all() and (d.zero + d.one + d.many == d.n).all(), "shock counts")
    require(set(d.asset) == set(ASSETS) and set(d.horizon) == set(HORIZONS), "pairing markets and horizons")
    require(
        np.isfinite(d[[*LOSSES, "slope", "split_slope"]].to_numpy()).all() and d[LOSSES].ge(0).all().all(),
        "nonfinite pairing estimate or negative loss",
    )
    require(
        (d.groupby(["asset", "refit", "horizon"])[["slope", "split_slope"]].nunique() == 1).all().all(),
        "different coefficients on the two sides of a period boundary",
    )
    day = read_daily(REFERENCE / "daily.csv.gz")
    for h in HORIZONS:
        expected = calendar(day, h).groupby(["period", "refit"]).size()
        for a in ASSETS:
            part = d[(d.horizon == h) & (d.asset == a)].set_index(["period", "refit"]).sort_index()
            require(part.n.equals(expected), "pairing calendar or refit count")
    for k in ("n", "zero", "one", "many"):
        pairs = d.pivot(index=["period", "refit", "asset"], columns="horizon", values=k)
        require(pairs[1].equals(pairs[6]), "different shock counts across horizons")


def summary(d):
    validate(d)
    original = read_json(REFERENCE / "summary.json")["periods"]
    periods = {}
    for (p, h), panel in d.groupby(["period", "horizon"]):
        rep = original[p]["panels"][str(h)]
        stats = partition(panel)
        stats["markets"] = {}
        for asset, sub in panel.groupby("asset"):
            market = partition(sub)
            for name in ("controls", "reversal"):
                match(
                    market["means"][name], rep["markets"][asset]["means"][name], "original mean", replay=True
                )
            # The published coefficient counts use refit dates. The sign split uses target dates.
            fit = sub[sub.refit >= pd.Timestamp(original[p]["start"], tz="UTC")].slope
            coefficients = rep["coefficients"][asset]
            require(
                len(fit) == coefficients["count"] and (fit < 0).sum() == coefficients["negative"],
                "original signs",
            )
            for key, q in (("q10", 0.1), ("median", 0.5), ("q90", 0.9)):
                match(float(fit.quantile(q)), coefficients[key], "original coefficient", replay=True)
            stats["markets"][asset] = market
        periods.setdefault(p, {})[str(h)] = stats
    return {"inputs": {name: digest(ROOT / name) for name in FILES}, "periods": periods}


def write(d, folder):
    record = summary(d)
    folder.mkdir(exist_ok=False, parents=True)
    stream = d.to_csv(
        index=False, float_format="%.17g", lineterminator="\n", date_format="%Y-%m-%dT%H:%M:%S%z"
    )
    (folder / DATA).write_bytes(gzip.compress(stream.encode(), mtime=0))
    (folder / "summary.json").write_bytes(encode(record))
    (folder / "SHA256SUMS").write_bytes(checksums(folder))


def checksums(folder):
    return "".join(f"{digest(folder / name)}  {name}\n" for name in (DATA, "summary.json")).encode()


def verify(folder):
    require(checksums(folder) == (folder / "SHA256SUMS").read_bytes(), "pairing digest")
    d = pd.read_csv(folder / DATA, parse_dates=["refit"], float_precision="round_trip")
    record = summary(d)
    match(record, read_json(folder / "summary.json"), "pairing")
    return d, record


def check_replay(actual, expected):
    keys = [*KEYS, *COUNTS]
    require(actual[keys].equals(expected[keys]), "refit groups")
    numbers = ["slope", "split_slope", *LOSSES]
    require(np.allclose(actual[numbers], expected[numbers], rtol=1e-8, atol=1e-9), "refit estimates")
    require(np.array_equal(np.sign(actual.slope), np.sign(expected.slope)), "changed sign")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="task", required=True)
    sub.add_parser("verify")
    refit = sub.add_parser("replay")
    refit.add_argument("--cache", type=Path, default=ROOT / "data_cache/intraday")
    target = refit.add_mutually_exclusive_group(required=True)
    target.add_argument("--check", action="store_true")
    target.add_argument("--out", type=Path, help="new private directory")
    args = parser.parse_args(argv)
    if args.task == "replay" and args.out:
        path = private(args.out)
        write(replay(args.cache), path)
        _, report = verify(path)
    else:
        frame, report = verify(PUBLIC)
        if args.task == "replay":
            fresh = replay(args.cache)
            check_replay(fresh, frame)
            match(summary(fresh), report, "fresh pairing", replay=True)
            print("Minute archives reproduce all weekly estimates.")
    for period, group in report["periods"].items():
        for h, m in group.items():
            print(
                f"{period} {h}h  {m['n']:,} cases  Product vs Reversal {m['product_vs_reversal']:+.4f}%  "
                f"Split vs Product {m['split_vs_product']:+.4f}%  fixed covariance {m['fixed_covariance']:+.4f}%"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
