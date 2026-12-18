"""Run a single manual observation cycle or check the recorded forecasts offline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.intraday import ROOT, STUDY, live
from src.intraday.record import code_hash, load, summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("verify", "issue", "score", "reproduce"))
    parser.add_argument("--cache", type=Path, default=ROOT / "data_cache" / "intraday")
    parser.add_argument(
        "--ledger",
        type=Path,
        default=STUDY / "forward",
        help="read the published ledger by default. For a new trial use --ledger artifacts/my-record",
    )
    parser.add_argument("--expected", help="trusted SHA-256 of the current ledger head")
    args = parser.parse_args(argv)
    folder = args.ledger.resolve()
    if args.command in ("issue", "score") and folder.is_relative_to((ROOT / "research").resolve()):
        parser.error(
            "the published research tree is read-only. Use --ledger artifacts/my-record for a new trial"
        )
    if args.command != "verify" and args.cache.resolve().is_relative_to((ROOT / "research").resolve()):
        parser.error("keep private market data outside the published research tree")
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
        local = code_hash()
        if any(e["body"]["code_sha256"] != local for e in events if e["type"] == "issue"):
            raise ValueError("estimator differs from the recorded implementation. Use the recorded revision.")
        live.reproduce(events, args.cache)
        print("Cached and newly retrieved inputs reproduce all forecasts and observed outcomes.")
    print(json.dumps(summary(load(folder)), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
