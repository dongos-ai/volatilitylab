"""Reproduce the prior-volume selection and the effect of requiring endpoint coverage."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.intraday import ROOT, universe
from src.intraday.study import private


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="command", required=True)
    cmd.add_parser("verify", help="rebuild the calendar and all contrasts from the public summaries")
    raw = cmd.add_parser("replay", help="rerank the original candidates and recompute the daily scores")
    raw.add_argument("--cache", type=Path, default=ROOT / "data_cache" / "universe")
    raw.add_argument("--download", action="store_true", help="fetch missing inputs against published hashes")
    raw.add_argument("--check", action="store_true", help="compare to the release (default without --out)")
    raw.add_argument("--out", type=Path, help="save aggregates in a new directory outside the public study")
    args = parser.parse_args(argv)
    if args.command == "verify":
        _, packet = universe.verify()
        print("Recomputed calendar, exclusions and endpoint decomposition without reading market data.")
    else:
        out = private(args.out) if args.out else None
        if out and out.exists():
            raise FileExistsError(out)
        day, packet = universe.replay(private(args.cache), args.download)
        if args.check or not out:
            universe.compare(day, packet)
            print("Reproduced the ranking, coverage and daily forecast losses.")
        if out:
            universe.save(out, day, packet)
            universe.verify(out)
    for key in ("all", "endpoint", "other"):
        p = packet[key]
        if p["contrasts"]:
            val = p["contrasts"]["reversal_vs_controls"]["pct"]
            relative = f"{val:+.4f}%" if val is not None else "undefined"
            print(
                f"{key:9} {p['markets']:2} markets {p['rows']:6,} scored market-days  {relative} vs Controls"
            )
        else:
            print(key, "No eligible observations")
    d = packet["decomposition"]
    if d is not None:
        print("Endpoint minus original gap in QLIKE units")
        print(
            f"{d['lost_calendar']:+.8g} from dates, {d['composition']:+.8g} from markets, "
            f"{d['date_weights']:+.8g} from date weights, total {d['total']:+.8g}"
        )


if __name__ == "__main__":
    main()
