"""Verify the locked extension or replay both cohorts from the pinned monthly ZIPs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.intraday import ROOT, STUDY
from src.intraday.replication import compare, replay, save, verify
from src.intraday.replication_sources import COHORTS, PUBLIC, acquire, checked_pins


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    offline = commands.add_parser("verify", help="recompute every comparison from daily losses")
    offline.add_argument("--reference", type=Path, default=PUBLIC)
    raw = commands.add_parser("replay", help="fit the frozen models from verified monthly archives")
    raw.add_argument("--cache", type=Path, default=ROOT / "data_cache" / "replication")
    raw.add_argument("--download", action="store_true", help="fetch missing pinned ZIPs from Binance")
    raw.add_argument("--workers", type=int, default=3, choices=range(1, 4), help="download workers only")
    raw.add_argument("--out", type=Path, help="write aggregate results to a new directory")
    raw.add_argument("--check", action="store_true", help="compare with reference (default without --out)")
    args = parser.parse_args(argv)
    if args.command == "verify":
        result = verify(args.reference)
        print(
            "Daily records reproduce the four scored tests and descriptive sensitivity. No raw ZIPs loaded."
        )
    else:
        for path in (args.cache, args.out):
            if path and path.resolve().is_relative_to(STUDY.resolve()):
                parser.error("choose cache and output locations outside the study")
        if args.out and args.out.exists():
            raise FileExistsError(args.out)
        if args.out and args.cache.resolve().is_relative_to(args.out.resolve()):
            parser.error("cache must be outside the new output directory")
        reference = verify()
        pins = checked_pins(PUBLIC / "minutes.json")
        if args.download:
            for cohort in COHORTS.values():
                acquire(cohort, args.cache, pins, args.workers)
        daily, result = replay(args.cache, pins)
        if args.check or not args.out:
            compare(daily, result, reference)
            print("Both raw replays agree with the published summaries, calendars and daily losses.")
        if args.out:
            save(args.out, pins, daily, result)
            print(f"Wrote {args.out}")
    print("Earlier calendar failed the clock check. Its four original decisions remain unresolved.")
    for key, cohort in (
        ("Held-out assets", result["cohorts"]["assets"]),
        ("Earlier, exploratory", result["clock_sensitivity"]),
    ):
        for h, panel in cohort["panels"].items():
            pct = f"{panel['pct']:+.4f}%" if panel["pct"] is not None else "undefined"
            line = f"{key:20s} {h}h  {panel['n']:>7,} cases  {pct}"
            if "tests" in panel:
                tests = panel["tests"]
                line += f"  zero {tests['zero']['decision']}  1% {tests['material']['decision']}"
            print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
