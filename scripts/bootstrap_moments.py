"""Exact moments of a paired circular block bootstrap, including a random denominator.

Use only the Python standard library. Losses enter as the exact decimals in the public
daily file. Integer multiplicities count all start tuples. Round only for display.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import sys
from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import NamedTuple

EVIDENCE = Path(__file__).resolve().parents[1] / "research/intraday/evidence"
DAILY = "4b54ff3c3b345ac9348d7a4345e3357a89dcdca447e90f4f0d8107456b6ecf0c"
SUMMARY = "97269c2ff2873665b974522734f14bb0615ccc325d457f4446f26215c6685812"
MODELS = ("trailing", "har", "jump", "controls", "rotated", "reversal")
LENGTHS = (14, 3, 7, 28, 56)
LOSS_SCALE = 10**18
Row = tuple[int, ...] | None


class Moments(NamedTuple):
    total: int
    empty: int
    mean: tuple[Fraction, ...]
    variance: tuple[Fraction, ...]


@dataclass
class Bin:
    """All starts with the same number of included dates in the block."""

    ways: int
    sums: list[int]
    squares: list[int]


def blocks(rows: list[Row], size: int, width: int) -> dict[int, Bin]:
    groups: dict[int, Bin] = {}
    circular = rows + rows[:size]
    for start in range(len(rows)):
        present = [row for row in circular[start : start + size] if row is not None]
        k = len(present)
        if k not in groups:
            groups[k] = Bin(0, [0] * width, [0] * width)
        group = groups[k]
        group.ways += 1
        for j, col in enumerate(zip(*present, strict=True)):
            t = sum(col)
            group.sums[j] += t
            group.squares[j] += t * t
    return groups


def extend(counts: dict[int, int], groups: dict[int, Bin]) -> dict[int, int]:
    """Convolve counts of included dates, without expanding individual start tuples."""
    out: dict[int, int] = defaultdict(int)
    for step, group in groups.items():
        for k, count in counts.items():
            out[k + step] += count * group.ways
    return dict(out)


def moments(rows: list[Row], length: int) -> Moments:
    """Columnwise moments of sum / count, conditional on at least one observation.

    Use None for a missing date. Each other row is a tuple of integers in common
    units. Expand the numerator and its square, leaving one or two blocks out.
    The remaining blocks enter those terms only through their combined count.
    """
    n = len(rows)
    width = next((len(r) for r in rows if r is not None), 0)
    if type(length) is not int or not 1 <= length <= n or not width:
        raise ValueError("need observed dates and a block length between one and the calendar length")
    if any(len(r) != width or any(type(x) is not int for x in r) for r in rows if r is not None):
        raise ValueError("expected integer rows on a common calendar")

    q, r = divmod(n, length)
    full = blocks(rows, length, width)
    tail = blocks(rows, r, width) if r else {0: Bin(1, [0] * width, [0] * width)}
    # Count full-block assignments with two, one or no slots set aside.
    # The q=1 case needs no full/full pair. An absent tail has one empty choice.
    omit_two = {0: 1}
    for _ in range(q - 2):
        omit_two = extend(omit_two, full)
    omit_one = extend(omit_two, full) if q > 1 else {0: 1}
    all_full = extend(omit_one, full)
    count = extend(all_full, tail)
    empty, total = count.get(0, 0), sum(count.values())
    valid = total - empty

    # Denominators are between 1 and n. Use exact common units even for tiny tail probabilities.
    scale = math.lcm(*range(1, n + 1))
    unit = [0] + [scale // k for k in range(1, n + 1)]
    square = [v * v for v in unit]
    first, second = [0] * width, [0] * width

    def singles(group, others, copies):
        # Each block contributes to both the first moment and the diagonal of the second.
        for k, b in group.items():
            w = copies * sum(m * unit[k + t] for t, m in others.items())
            w2 = copies * sum(m * square[k + t] for t, m in others.items())
            for j in range(width):
                first[j] += w * b.sums[j]
                second[j] += w2 * b.squares[j]

    def pairs(left, right, others, copies):
        # For ordered pairs of distinct slots the individual sums multiply, even at equal starts.
        weights = {}
        for k, a in left.items():
            for h, b in right.items():
                s = k + h
                if s not in weights:
                    weights[s] = copies * sum(m * square[s + t] for t, m in others.items())
                for j in range(width):
                    second[j] += weights[s] * a.sums[j] * b.sums[j]

    singles(full, extend(omit_one, tail), q)
    if q > 1:
        pairs(full, full, extend(omit_two, tail), q * (q - 1))
    if r:
        singles(tail, all_full, 1)
        pairs(full, tail, omit_one, 2 * q)
    return Moments(
        total,
        empty,
        tuple(Fraction(s, scale * valid) for s in first),
        tuple(Fraction(y * valid - x * x, (scale * valid) ** 2) for x, y in zip(first, second, strict=True)),
    )


def verified(name: str, digest: str) -> bytes:
    raw = (EVIDENCE / name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"unexpected input bytes in {name}")
    return raw


def panel():
    """Read two horizons on the common dated grid. Pin the printed decimals before parsing."""
    daily = verified("daily.csv.gz", DAILY)
    periods = json.loads(verified("summary.json", SUMMARY))["periods"]
    table = list(csv.DictReader(io.StringIO(gzip.decompress(daily).decode("ascii"))))
    for period, summary in periods.items():
        for horizon, section in summary["panels"].items():
            source = [row for row in table if row["period"] == period and row["horizon"] == horizon]
            rows: list[Row] = []
            for row in source:
                if row["included"] == "False":
                    rows.append(None)
                    continue
                scaled = [Fraction(row[name]) * LOSS_SCALE for name in MODELS]
                if any(v.denominator != 1 for v in scaled):
                    raise ValueError("inexact loss representation")
                x = tuple(int(v) for v in scaled)
                rows.append(x + tuple(v - x[-1] for v in x[:-1]))
            yield period, int(horizon), rows, section["contrasts"]


def results():
    for period, horizon, rows, contrasts in panel():
        seen = [v for v in rows if v is not None]
        for length in LENGTHS:
            law = moments(rows, length)
            for j, name in enumerate(MODELS[:-1]):
                contrast = contrasts[name]
                sample = next(b["se"] for b in contrast["blocks"] if b["days"] == length)
                gap = j + len(MODELS)
                observed = Fraction(sum(row[gap] for row in seen), len(seen) * LOSS_SCALE)
                if not math.isclose(float(observed), contrast["delta"], abs_tol=1e-12, rel_tol=0):
                    raise ValueError("different observed contrast")
                # Var(A - B) = Var(A) + Var(B) - 2 Cov(A, B). Pair the dates before differencing.
                a, b, v = (law.variance[i] for i in (j, len(MODELS) - 1, gap))
                sd = math.sqrt(v / LOSS_SCALE**2)
                yield {
                    "period": period,
                    "horizon": horizon,
                    "block": length,
                    "comparator": name,
                    "observed": float(observed),
                    "mean": float(law.mean[gap] / LOSS_SCALE),
                    "sd": sd,
                    "simulated_sd": sample,
                    "relative_error": (sample - sd) / sd,
                    "correlation": float((a + b - v) / 2) / math.sqrt(a * b),
                    "independent_sd": math.sqrt((a + b) / LOSS_SCALE**2),
                    "independent_over_paired": math.sqrt((a + b) / v),
                    "probability_zero_count": Decimal(law.empty) / Decimal(law.total),
                }


def web_summary(records):
    """Release just the 14-day quantities displayed in the explorer."""
    data = {}
    for row in records:
        if row["block"] == 14:
            horizon = data.setdefault(row["period"], {}).setdefault(str(row["horizon"]), {})
            horizon[row["comparator"]] = {
                k: round(row[k], 14) for k in ("sd", "independent_sd", "correlation")
            }
    return data


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", action="store_true", help="show all 100 comparisons in CSV format")
    args = parser.parse_args(argv)
    records = list(results())
    if web_summary(records) != json.loads((EVIDENCE.parent / "bootstrap.json").read_bytes()):
        raise ValueError("explorer moments disagree with public losses")
    if args.csv:
        writer = csv.DictWriter(sys.stdout, fieldnames=records[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
        return
    print("2023-25, 14-day circular blocks. Standard deviations of the bootstrap mean gap")
    print("Hours  Benchmark      Exact SD   9,999 draws   Unpaired SD   Ratio")
    for r in records:
        if r["period"] == "primary" and r["block"] == 14 and r["comparator"] in ("controls", "jump"):
            print(
                f"{r['horizon']:5}  {r['comparator']:9}  {r['sd']:12.9f}  {r['simulated_sd']:12.9f}  "
                f"{r['independent_sd']:12.9f}  {r['independent_over_paired']:6.2f}"
            )
    worst = max(abs(r["relative_error"]) for r in records)
    print(f"Maximum absolute relative deviation of the simulated SD over {len(records)} cells: {worst:.4%}.")
    print(
        "Conditional on at least one included date. Original intervals and tail tests remain simulation-based."
    )


if __name__ == "__main__":
    main()
