"""Check displayed-size evidence offline or replay it from private hourly forecasts and raw feeds."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.intraday import encode
from src.intraday.quotes import replay
from src.intraday.quotes_audit import verify
from src.intraday.quotes_sources import fetch
from src.intraday.study import private
from src.intraday.verify import match


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("verify", help="check the published aggregates without raw data or network access")
    run = sub.add_parser("replay", help="read all pinned archives and reconstruct the size checks")
    run.add_argument("--cache", type=Path, required=True, help="original intraday minute ZIP cache")
    run.add_argument("--panel", type=Path, required=True, help="panel subdirectory of a run_intraday.py run")
    run.add_argument("--quotes", type=Path, required=True, help="private directory for the 60 quote archives")
    run.add_argument("--download", action="store_true", help="fetch missing quote files only")
    run.add_argument("--workers", type=int, default=2, choices=(1, 2, 3), help="download concurrency")
    run.add_argument("--check", action="store_true", help="compare every aggregate to the published result")
    run.add_argument("--out", type=Path, help="optional new file for the aggregate JSON")
    args = parser.parse_args(argv)
    if args.command == "verify":
        result = verify()
        print("Verified source fingerprints, calendars, transitions, rates and pooled means offline.")
    else:
        cache, quotes, panel = map(private, (args.cache, args.quotes, args.panel))
        if args.download:
            fetch(quotes, args.workers)
        result = verify(replay(cache, quotes, panel))
        if args.check:
            match(result, verify(), "displayed size", replay=True)
            print("Raw replay matches every published aggregate.")
        if args.out:
            out = private(args.out)
            out.parent.mkdir(parents=True, exist_ok=True)
            with out.open("xb") as stream:
                stream.write(encode(result))
    total = result["periods"]["all"]["total"]
    print(f"{total['hours']:,} hours, {total['requests']:,} requests, {total['paired']:,} paired.")
    for size, c in total["capital"].items():
        print(
            f"{int(size):>9,} USDT  {c['rate']:.2%} fit at decision, {c['lost']} lost, {c['gained']} gained"
        )


if __name__ == "__main__":
    main()
