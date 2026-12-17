"""Replay the QLIKE reserve from sparse records or refit both historical periods from source."""

import argparse
import gzip
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.intraday import STUDY, encode
from src.intraday.replication_sources import acquire
from src.intraday.reserve_study import PERIODS, REPORT, replay, sources, summarize
from src.intraday.verify import match, read_json, require


def verify(cache: Path | None = None, *, download: bool = False):
    pins = sources()
    expected = read_json(REPORT / "summary.json")
    raw = gzip.decompress((REPORT / "events.json.gz").read_bytes())
    evidence = json.loads(raw)
    require(encode(evidence) == raw, "noncanonical reserve events")
    match(summarize(evidence), expected, "reserve evidence")
    if download:
        if cache is None or cache.resolve().is_relative_to(STUDY.resolve()):
            raise ValueError("choose a cache outside the published studies")
        for period in PERIODS.values():
            acquire(period, cache, pins)
    if cache is not None:
        actual = replay(cache)
        match(actual, evidence, "reserve records", replay=True)
        match(summarize(actual), expected, "reserve comparison", replay=True)
    return expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, help="refit using the replication archive directory")
    parser.add_argument("--download", action="store_true", help="retrieve missing pinned archives in --cache")
    args = parser.parse_args()
    if args.download and not args.cache:
        parser.error("pass --cache for a raw refit")
    result = verify(args.cache, download=args.download)
    print(
        "Refitted both periods from source." if args.cache else "Checked published balances and loss totals."
    )
    for name in (*PERIODS, "week", "outside"):
        row = result["pooled"][name]
        print(
            f"{name:10} {row['scored']:7,} scores    Reserve vs Controls {row['gain_pct']['reserve']:+.4f}%"
        )
    print("The planned 2022 test is unresolved. Earlier shows the four-minute sensitivity only.")


if __name__ == "__main__":
    main()
