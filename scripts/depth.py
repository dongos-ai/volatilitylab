"""Verify or replay the held-out pressure and opposing-depth test."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.intraday import ROOT, encode
from src.intraday.depth import replay
from src.intraday.depth_report import report, verify_report
from src.intraday.depth_sources import FOLDER, fetch


def reference(path):
    data = path.read_bytes()
    packet = json.loads(data)
    if data != encode(packet):
        raise ValueError("noncanonical depth report")
    verify_report(packet)
    return packet


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    offline = commands.add_parser("verify", help="Reconcile all saved summaries without raw files")
    raw = commands.add_parser("replay", help="Rebuild the report from the pinned trade and quote feeds")
    independent = commands.add_parser("audit", help="Check the feeds with independent scalar calculations")
    for command in (offline, raw, independent):
        command.add_argument("--reference", type=Path, default=FOLDER / "summary.json")
    for command in (raw, independent):
        command.add_argument("--cache", type=Path, default=ROOT / "data_cache/intraday/depth")
        command.add_argument("--workers", type=int, choices=(1, 2), default=2)
    raw.add_argument("--download", action="store_true", help="Fetch missing files from Tardis")
    raw.add_argument("--check", action="store_true", help="Compare to reference (default without --out)")
    raw.add_argument(
        "--out", type=Path, help="Write a new aggregate packet without replacing an existing one"
    )
    args = parser.parse_args(argv)
    if args.command == "replay":
        if args.out and args.out.exists():
            raise FileExistsError(args.out)
        expected = reference(args.reference) if args.check or not args.out else None
        if args.download:
            fetch(args.cache, args.workers)
        packet = report(replay(args.cache, args.workers))
        verify_report(packet)
        if expected and encode(packet) != encode(expected):
            raise ValueError("replayed depth report differs from reference")
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with args.out.open("xb") as f:
                f.write(encode(packet))
        if expected:
            print("Full replay matches the published packet.")
    else:
        packet = reference(args.reference)
        if args.command == "audit":
            from src.intraday.depth_audit import audit

            audit(args.cache, packet, args.workers)
            print("Independent audit agrees with the daily results.")
        else:
            print("Offline reconciliation passed. Raw inputs were not read.")
    counts = packet["totals"]
    print(
        f"{counts['shocks']:,} shocks, {counts['immediate']:,} immediate books, "
        f"{counts['primary']:,} pairs. Replication screen {packet['decision']}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
