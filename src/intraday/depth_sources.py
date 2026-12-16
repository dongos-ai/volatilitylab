"""Independent calendar for the follow-up book test. Only fetch the reserved files."""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

from . import STUDY
from .sources import TAPE, _fetch, key, manifest
from .tape_feed import Session

VENUES = ("binance", "kraken")
ASSET_PAIRS = ("BTC", "ETH")
DATES = tuple(f"{y}-{m:02d}-01" for y in range(2023, 2027) for m in (2, 5, 8, 11))
FOLDER = STUDY / "depth"


def inputs():
    for date, venue, asset in product(DATES, VENUES, ASSET_PAIRS):
        kraken = "XBT" if asset == "BTC" and date < "2026-07-10" else asset
        code = asset + "USDT" if venue == "binance" else kraken + "/USD"
        suffix = date.replace("-", "/") + "/" + code.replace("/", "-") + ".csv.gz"
        urls = tuple(f"{TAPE}{venue}/{kind}/{suffix}" for kind in ("quotes", "trades"))
        yield Session(venue, asset, date, code, key(urls[0]), key(urls[1])), urls


def pins() -> dict[str, str]:
    records = json.loads((FOLDER / "ticks.json").read_bytes())
    required = {key(url) for _, urls in inputs() for url in urls}
    if (
        len(required) != 128
        or not required.isdisjoint(manifest("ticks"))
        or not isinstance(records, dict)
        or set(records) != required
        or any(not isinstance(v, str) or not re.fullmatch("[a-f0-9]{64}", v) for v in records.values())
    ):
        raise ValueError("invalid held-out file set")
    return records


def fetch(cache: Path, workers: int = 2) -> None:
    if workers not in (1, 2):
        raise ValueError("choose one or two workers")
    cache.mkdir(parents=True, exist_ok=True)
    records = pins()
    with ThreadPoolExecutor(workers) as pool:
        urls = [url for _, pair in inputs() for url in pair]
        for i, _ in enumerate(pool.map(lambda url: _fetch(url, cache, records[key(url)]), urls), 1):
            if i % 16 == 0:
                print(f"depth {i}/{len(urls)} verified", flush=True)
