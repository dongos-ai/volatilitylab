"""A separate first-of-month quote sample, disjoint from both earlier event studies."""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

from . import ASSETS, STUDY, digest
from .depth_sources import pins as depth_pins
from .sources import TAPE, _fetch, key, manifest
from .tape_feed import Session

PUBLIC = STUDY / "quotes"
TICKS_SHA256 = "45e6963374802a7077955f6f78438249517b25d7f73364a183984079a81cd58b"
DATES = tuple(f"{y}-{m:02d}-01" for y in range(2023, 2027) for m in (3, 6, 9, 12) if (y, m) < (2026, 12))


def inputs():
    for date, symbol in product(DATES, ASSETS):
        url = f"{TAPE}binance/quotes/{date.replace('-', '/')}/{symbol}.csv.gz"
        yield Session("binance", symbol.removesuffix("USDT"), date, symbol, key(url), ""), url


def pins() -> dict[str, str]:
    records = json.loads((PUBLIC / "ticks.json").read_bytes())
    expected = {session.quotes for session, _ in inputs()}
    if (
        digest(PUBLIC / "ticks.json") != TICKS_SHA256
        or len(expected) != 60
        or not expected.isdisjoint(manifest("ticks"))
        or not expected.isdisjoint(depth_pins())
        or not isinstance(records, dict)
        or records.keys() != expected
        or any(not isinstance(v, str) or not re.fullmatch("[0-9a-f]{64}", v) for v in records.values())
    ):
        raise ValueError("invalid displayed-size sample")
    return records


def fetch(cache: Path, workers: int = 2) -> None:
    if not 1 <= workers <= 3:
        raise ValueError("choose one to three workers")
    cache.mkdir(parents=True, exist_ok=True)
    expected = pins()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        urls = [url for _, url in inputs()]
        for i, _ in enumerate(pool.map(lambda url: _fetch(url, cache, expected[key(url)]), urls), 1):
            if i % 10 == 0:
                print(f"{i}/{len(urls)} quote archives verified", flush=True)
