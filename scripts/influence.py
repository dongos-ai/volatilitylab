"""Verify the post hoc AVAX diagnostic or explicitly replay it from the public exchange archives."""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.audit_intraday import profile_fit
from src.intraday import ROOT, STUDY, digest, encode
from src.intraday.influence import (
    REPLICATION,
    SITE,
    SYMBOL,
    TRADE_SHA,
    TRADES,
    replay,
    verify,
)
from src.intraday.replication_sources import COHORTS, checked_pins
from src.intraday.sources import _fetch
from src.intraday.study import private
from src.intraday.verify import match, read_json, require

SOURCE = "https://data.binance.vision/data/spot/daily/trades/AVAXUSDT/"


def download(cache: Path, trades: Path) -> None:
    """Fetch only the one trade archive plus its checksum and the 59 AVAX monthly ZIPs."""
    cache.mkdir(parents=True, exist_ok=True)
    trades.mkdir(parents=True, exist_ok=True)
    for name, limit in ((TRADES + ".CHECKSUM", 512), (TRADES, 32 << 20)):
        path = trades / name
        if path.exists():
            require(path.stat().st_size <= limit, name + " size")
            content = path.read_bytes()
        else:
            with urlopen(SOURCE + name, timeout=60) as response:
                content = response.read(limit + 1)
            require(len(content) <= limit, name + " size")
        if name == TRADES:
            require(hashlib.sha256(content).hexdigest() == TRADE_SHA, "trade archive hash")
        else:
            require(content.decode("ascii").split() == [TRADE_SHA, TRADES], "published checksum")
        if not path.exists():
            with path.open("xb") as f:
                f.write(content)
    cohort = COHORTS["assets"]
    pins = checked_pins(REPLICATION / "minutes.json")
    urls = cohort.urls()
    for name in cohort.files(SYMBOL):
        _fetch(urls[name], cache, pins[name])


def reference() -> dict:
    require(digest(SITE) in (STUDY / "influence.md").read_text(encoding="utf-8"), "public diagnostic hash")
    saved = read_json(SITE)
    verify(saved)
    return saved


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("verify", help="check hashes, seven dates and arithmetic offline")
    raw = commands.add_parser("replay", help="regenerate the aggregates from private caches")
    raw.add_argument("--cache", type=Path, default=ROOT / "data_cache" / "replication")
    raw.add_argument("--trades", type=Path, help="separate trade folder, defaults to --cache")
    raw.add_argument(
        "--download", action="store_true", help="fetch missing AVAX ZIPs and daily trade checksum"
    )
    raw.add_argument("--out", type=Path, help="new JSON file outside the published study")
    raw.add_argument("--check", action="store_true", help="compare with reference (default without --out)")
    args = parser.parse_args(argv)
    if args.command == "verify":
        result = reference()
        print("Public denominator, dates, fit identities and summary hash match. No raw archives opened.")
    else:
        cache, trades = private(args.cache), private(args.trades or args.cache)
        target = private(args.out) if args.out else None
        if target and target.exists():
            raise FileExistsError(target)
        if args.download:
            download(cache, trades)
        result = replay(cache, trades, profile_fit)
        verify(result)
        if args.check or not target:
            match(result, reference(), "influence replay", replay=True)
            print("The trade sequence, minute aggregates, profile fits and QLIKE attribution agree.")
        if target:
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as f:
                f.write(encode(result))
    print("Post hoc AVAX six-hour QLIKE. The held-out test retains every observation.")
    print("Model      Full fit    Omit event    Omit placebo")
    for model, rows in result["models"].items():
        print(
            f"{model:9} {rows['baseline']['loss']:9.4f} {rows['event_removed']['loss']:13.4f} "
            f"{rows['placebo']['loss']:15.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
