"""Run a single manual observation cycle or check the recorded forecasts offline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.intraday import ROOT, STUDY, live
from src.intraday.record import load, summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("verify", "issue", "score", "reproduce"))
    parser.add_argument("--cache", type=Path, default=ROOT / "data_cache" / "intraday")
    parser.add_argument("--ledger", type=Path, default=STUDY / "forward")
    parser.add_argument("--expected", help="trusted SHA-256 of the current ledger head")
    args = parser.parse_args(argv)
    folder = args.ledger
    events = load(folder, expected=args.expected)
    if args.command in ("verify", "reproduce") and not events:
        raise ValueError("empty prospective record")
    if args.command in ("issue", "score"):
        count = live.update(folder, args.cache)
        print(f"Recorded {count} newly matured horizon(s).")
    if args.command == "issue":
        event = live.publish(folder, args.cache)
        print(f"Forecast for {event['body']['start']} issued at {event['recorded']}.")
        print("Preserve the new record in a public commit before the target begins.")
    if args.command == "reproduce":
        live.reproduce(events, args.cache)
        print("Cached and newly retrieved inputs reproduce all forecasts and observed outcomes.")
    print(json.dumps(summary(load(folder)), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
