"""Recompute the industry study's point estimates and year omissions without dependencies."""

import csv
import gzip
import hashlib
import json
import math
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path
from statistics import fmean

EVIDENCE = Path(__file__).resolve().parents[1] / "research" / "industry" / "evidence"


def read_panels(directory):
    hashes = {}
    for line in (directory / "SHA256SUMS").read_text(encoding="ascii").splitlines():
        digest, name = line.split()
        hashes[name] = digest
    for name in ("daily-loss.csv.gz", "summary.json"):
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != hashes.get(name):
            raise ValueError(f"Checksum mismatch for {name}")

    groups = defaultdict(list)
    with gzip.open(directory / "daily-loss.csv.gz", "rt", encoding="ascii", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["weighting"], int(row["horizon"])
            start, end = date.fromisoformat(row["date"]), date.fromisoformat(row["label_date"])
            rows = groups[key]
            if end <= start or (rows and start <= rows[-1][0]):
                raise ValueError(f"Invalid forecast dates in {key} at {start}")
            losses = {model: float(row[model]) for model in ("own", "peers", "gjr")}
            if not all(math.isfinite(v) and v >= 0 for v in losses.values()):
                raise ValueError(f"Invalid loss in {key} at {start}")
            rows.append((start, end, losses))

    panels = json.loads((directory / "summary.json").read_bytes())["panels"]
    keys = {(p["weighting"], p["horizon"]) for p in panels}
    if len(panels) != 4 or keys != groups.keys() or keys != {
        (w, h) for w in ("value", "equal") for h in (5, 20)
    }:
        raise ValueError("Expected the same four weighting and horizon combinations")
    for panel in panels:
        rows = groups[panel["weighting"], panel["horizon"]]
        if len(rows) != panel["dates"]:
            raise ValueError("Daily and summary counts differ")
        yield panel, rows


def check(actual, expected, label):
    if not math.isclose(actual, expected, rel_tol=0, abs_tol=1e-12):
        raise ValueError(f"{label}: calculated {actual}, published {expected}")


def compare(panel, rows, model):
    """Positive differences mean that using peers reduced forecast loss."""
    baseline = fmean(loss[model] for _, _, loss in rows)
    delta = fmean(loss[model] - loss["peers"] for _, _, loss in rows)
    gain = 100 * delta / baseline
    expected = panel["contrasts"][model]
    check(delta, expected["delta"], "mean difference")
    check(gain, expected["pct"], "percentage gain")

    # A forecast issued in December can mature in January. Exclude either overlap.
    omitted = []
    years = [item["year"] for item in panel["yearly"]]
    if years != sorted({start.year for start, _, _ in rows}):
        raise ValueError("Year coverage differs")
    for item in panel["yearly"]:
        year = item["year"]
        value = fmean(loss[model] - loss["peers"] for start, end, loss in rows
                      if start.year != year and end.year != year)
        check(value, item["omit"][model], f"omitting {year}")
        omitted.append(value)
    return gain, delta, min(omitted), max(omitted)


def main():
    print("Positive gain = lower QLIKE forecast loss with peers. No models are refit.")
    print("Weight  Days  Dates  Baseline    Gain    Mean gap    Gap range omitting one year")
    for panel, rows in read_panels(EVIDENCE):
        for model in ("own", "gjr"):
            gain, delta, low, high = compare(panel, rows, model)
            print(f"{panel['weighting']:6}  {panel['horizon']:4}  {len(rows):5}  {model.upper():8} "
                  f"{gain:+7.2f}%   {delta:+.5f}    [{low:+.5f}, {high:+.5f}]")
    print("Year omissions measure sensitivity. Use the paired tests for uncertainty.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, EOFError, ValueError, KeyError, ZeroDivisionError) as exc:
        sys.exit(f"Industry score check failed: {exc}")
