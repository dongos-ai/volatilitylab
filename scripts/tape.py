"""Verify the daily trade and quote evidence or reconstruct it from pinned public sources."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.intraday import ROOT, STUDY, encode
from src.intraday.sources import fetch
from src.intraday.tape import compare_reports, load_report, replay, verify_report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    offline = commands.add_parser("verify", help="reconcile the saved statistics offline")
    raw = commands.add_parser("replay", help="rebuild with Arrow and check or write the result")
    independent = commands.add_parser(
        "audit", help="check daily results from raw files using pandas and SciPy"
    )
    for cmd in (offline, raw, independent):
        cmd.add_argument("--reference", type=Path, default=STUDY / "evidence" / "tape.json")
    for cmd in (raw, independent):
        cmd.add_argument("--cache", type=Path, default=ROOT / "data_cache" / "intraday")
        cmd.add_argument("--workers", type=int, default=1, choices=range(1, 5))
    raw.add_argument("--download", action="store_true", help="fetch missing pinned files from Tardis")
    raw.add_argument("--check", action="store_true", help="compare with reference (default without --out)")
    raw.add_argument(
        "--out", type=Path, help="write a new aggregate file without overwriting any existing file"
    )
    args = parser.parse_args(argv)

    if args.command == "replay":
        if args.out and args.out.exists():
            raise FileExistsError(args.out)
        reference = load_report(args.reference) if args.check or not args.out else None
        if args.download:
            fetch("ticks", args.cache, args.workers)
        saved = replay(args.cache, workers=args.workers)
        verify_report(saved)
        if reference:
            compare_reports(reference, saved)
            print("Raw replay agrees with the reference.")
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with args.out.open("xb") as f:
                f.write(encode(saved))
            print(f"Wrote {args.out}")
    else:
        saved = load_report(args.reference)
        if args.command == "audit":
            from src.intraday.tape_audit import audit

            audit(args.cache, saved, args.workers)
            print("Independent replay agrees with every daily metric and the aggregate comparisons.")
        else:
            print("Daily metrics reconcile with all published aggregates. Raw files were not read.")
    totals = saved["totals"]
    print(
        f"{totals['sessions']} instrument-days, {totals['trades']:,} trades and {totals['quotes']:,} quotes. "
        f"{totals['matched']:,} of {totals['shocks']:,} shocks matched all three boundaries."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
