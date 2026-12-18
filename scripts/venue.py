"""Compare the October AVAX failure on identical forecast clocks at two spot venues."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.intraday import ROOT, digest, encode
from src.intraday.study import private
from src.intraday.venue import ORDERS, STEPS, STORAGE, replay
from src.intraday.venue_check import verify
from src.intraday.verify import match, read_json, require


def reference():
    path = STORAGE / "summary.json"
    require(digest(path) in STORAGE.with_suffix(".md").read_text(encoding="utf-8"), "venue summary hash")
    result = read_json(path)
    verify(result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("verify", help="check the common support, time split and source substitutions")
    run = commands.add_parser("replay", help="refit from historical trade and minute files")
    run.add_argument(
        "--cache", type=Path, default=ROOT / "data_cache" / "replication", help="Binance minutes"
    )
    run.add_argument(
        "--trades", type=Path, default=ROOT / "data_cache" / "venue", help="Bybit trade months and days"
    )
    run.add_argument(
        "--download", action="store_true", help="fetch missing archives using the published hashes"
    )
    run.add_argument("--check", action="store_true", help="compare to release (default without --out)")
    run.add_argument("--out", type=Path, help="write aggregates to a new private JSON file")
    args = parser.parse_args(argv)
    if args.command == "verify":
        result = reference()
        print("Verified matched forecast clocks, scores by period and all source substitutions.")
    else:
        out = private(args.out) if args.out else None
        if out and out.exists():
            raise FileExistsError(out)
        result = replay(private(args.cache), private(args.trades), download=args.download)
        verify(result)
        if args.check or not out:
            match(result, reference(), "second venue", replay=True)
            print("Reproduced eligible clocks, forecasts and loss substitutions from both venues.")
        if out:
            out.parent.mkdir(parents=True, exist_ok=True)
            with out.open("xb") as f:
                f.write(encode(result))
    print("AVAXUSDT, 12 October 2025 refit. One selected event.")
    for step in STEPS:
        for order in ORDERS:
            p = result["grids"][str(step)][order]
            full = (p["periods"] or {}).get("full")
            details = (
                "unresolved" if not full else " / ".join(f"{full['losses'][k]:.6f}" for k in ("BBB", "YYY"))
            )
            print(
                f"{step:2}m {order:5} {p['n']:4} training {p['n_complete']:3} complete   Binance / Bybit QLIKE {details}"
            )


if __name__ == "__main__":
    main()
