"""Pinned Bybit spot prints. Derive minute marks without interpreting signed flow."""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import re
import tempfile
import time
from array import array
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

import numpy as np
import pandas as pd

from . import STUDY
from .replication_sources import pin_bytes
from .sources import verify

PUBLIC = STUDY / "venue"
ARCHIVE = "https://public.bybit.com/spot/AVAXUSDT/"
MANIFEST = "c12f3c442d9a5bb0e5534775c9fafd340a4baca63970a16fd90e15d98550531a"
MONTHS = tuple(f"2025-{m:02}" for m in range(4, 11))
DAYS = tuple(f"2025-10-{d}" for d in range(10, 20))
MONTHLY = {m: f"AVAXUSDT-{m}.csv.gz" for m in MONTHS}
DAILY = {d: f"AVAXUSDT_{d}.csv.gz" for d in DAYS}
HEADER = b"id,timestamp,price,volume,side"
PRICE = re.compile(rb"[0-9]+(?:\.[0-9]+)?")
MINUTE = 60_000


def pins() -> dict[str, str]:
    """These hashes identify the files retrieved. The exchange provided no checksums."""
    raw = (PUBLIC / "trades.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != MANIFEST:
        raise ValueError("Bybit manifest digest mismatch")
    data = json.loads(raw)
    if not (
        isinstance(data, dict)
        and set(data) == set(MONTHLY.values()) | set(DAILY.values())
        and all(isinstance(v, str) and re.fullmatch("[a-f0-9]{64}", v) for v in data.values())
        and raw == pin_bytes(data)
    ):
        raise ValueError("unexpected Bybit archive list")
    return data


class _Direct(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise ValueError("unexpected Bybit redirect")


def _download(path: Path, sha: str) -> None:
    """Only direct requests for missing, pinned public files. Publish verified bytes atomically."""
    client = build_opener(ProxyHandler({}), _Direct())
    request = Request(ARCHIVE + path.name, headers={"User-Agent": "VolatilityLab/0.4 research"})
    for attempt in range(4):
        try:
            with client.open(request, timeout=60) as response:
                data = response.read((64 << 20) + 1)
                if response.status != 200 or not 0 < len(data) <= 64 << 20:
                    raise ValueError(f"unexpected response for {path.name}")
                if int(response.headers.get("Content-Length", len(data))) != len(data):
                    raise OSError(f"incomplete download for {path.name}")
            if hashlib.sha256(data).hexdigest() != sha:
                raise ValueError(f"source digest mismatch for {path.name}")
            break
        except OSError as exc:
            if attempt == 3 or isinstance(exc, HTTPError) and exc.code not in (429, 500, 502, 503, 504):
                raise
            time.sleep(2**attempt)
    with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
        tmp.write(data)
        tmp.flush()
        os.link(tmp.name, path)


def prepare(cache: Path, *, download: bool) -> None:
    manifest = pins()
    if download:
        cache.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [
                pool.submit(_download, cache / name, sha)
                for name, sha in manifest.items()
                if not (cache / name).exists()
            ]
            for job in jobs:
                job.result()
    for name, sha in manifest.items():
        verify(cache / name, sha)


def _bounds(period: str) -> tuple[int, int]:
    start = pd.Timestamp(period, tz="UTC")
    end = start + (pd.offsets.MonthBegin() if period in MONTHLY else pd.Timedelta(days=1))
    return start.value // 1_000_000, end.value // 1_000_000


def _records(cache: Path, period: str, manifest: dict, codes: dict[Decimal, int]):
    """Read the two needed fields once, preserving exact price equality across both packages."""
    monthly = period in MONTHLY
    name = MONTHLY[period] if monthly else DAILY[period]
    data = (cache / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != manifest[name]:
        raise ValueError(f"source digest mismatch for {name}")
    start, end = _bounds(period)
    times, labels = array("q"), array("I")
    lookup = {}
    with gzip.GzipFile(fileobj=io.BytesIO(data)) as stream:
        # All seven monthly headers omit the label for the trailing binary field.
        header = HEADER if monthly else HEADER + b",rpi"
        if stream.readline().rstrip(b"\r\n") != header:
            raise ValueError(f"{name}: unexpected header")
        for line, row in enumerate(stream, 2):
            fields = row.rstrip(b"\r\n").split(b",")
            if len(fields) != 6 or fields[-1] not in (b"0", b"1"):
                raise ValueError(f"{name}:{line}: unexpected trade layout")
            stamp, price = fields[1:3]
            if len(stamp) != 13 or not stamp.isdigit() or not start <= int(stamp) < end:
                raise ValueError(f"{name}:{line}: invalid millisecond time")
            if price not in lookup:
                if not PRICE.fullmatch(price):
                    raise ValueError(f"{name}:{line}: invalid price")
                value = Decimal(price.decode("ascii"))
                if not 0 < float(value) < np.inf:
                    raise ValueError(f"{name}:{line}: invalid price")
                # Reserve zero for a minute with no print.
                lookup[price] = codes.setdefault(value, len(codes) + 1)
            times.append(int(stamp))
            labels.append(lookup[price])
    if not times:
        raise ValueError(f"{name}: empty trade archive")
    ticks, prices = np.asarray(times), np.asarray(labels)
    reversals = int(np.count_nonzero(ticks[1:] < ticks[:-1]))
    if reversals:
        order = np.argsort(ticks, kind="stable")
        ticks, prices = ticks[order], prices[order]
    return ticks, prices, reversals


def _marks(ticks: np.ndarray, prices: np.ndarray, start: int, end: int):
    """For each minute take both ends of its last timestamp group, preserving file order."""
    first = np.r_[0, np.flatnonzero(ticks[1:] != ticks[:-1]) + 1]
    last = np.r_[first[1:], len(ticks)] - 1
    minute = (ticks[first] - start) // MINUTE
    terminal = np.r_[minute[1:] != minute[:-1], True]
    values = np.zeros(((end - start) // MINUTE, 2), dtype=prices.dtype)
    values[minute[terminal], 0] = prices[last[terminal]]
    values[minute[terminal], 1] = prices[first[terminal]]
    tied = last > first
    mixed = np.minimum.reduceat(prices, first) != np.maximum.reduceat(prices, first)
    return values, {
        "trades": len(ticks),
        "tied_timestamps": int(tied.sum()),
        "tied_trades": int((last - first + 1)[tied].sum()),
        "tied_minutes": int(tied[terminal].sum()),
        "mixed_minutes": int(mixed[terminal].sum()),
        "changed_minutes": int(np.count_nonzero(values[:, 0] != values[:, 1])),
    }


def _crosscheck(cache, manifest, codes, ticks, prices, marks):
    """The daily files are an overlapping packaging of the October trades."""
    result = {}
    first_ms, _ = _bounds("2025-10")
    for day in DAYS:
        start, end = _bounds(day)
        a, b = np.searchsorted(ticks, [start, end])
        mt, mp = ticks[a:b], prices[a:b]
        dt, dp, reversals = _records(cache, day, manifest, codes)
        monthly = marks[(start - first_ms) // MINUTE : (end - first_ms) // MINUTE]
        daily, _ = _marks(dt, dp, start, end)
        # Sort on (time, exact price code) for the multiset check only. Keep repeats.
        same = np.array_equal(mt, dt) and np.array_equal(
            mp[np.lexsort((mp, mt))], dp[np.lexsort((dp, dt))]
        )
        checks = {
            "same_observations": same,
            "same_last": np.array_equal(monthly[:, 0], daily[:, 0]),
            "same_first": np.array_equal(monthly[:, 1], daily[:, 1]),
        }
        result[day] = {"trades": len(dt), "time_reversals": reversals, **checks}
        if not all(checks.values()):
            raise ValueError(f"Bybit daily/monthly mismatch on {day}: {checks}")
    return result


def read(cache: Path) -> tuple[pd.DataFrame, dict]:
    """All UTC minute starts, with no fill across empty minutes. Daily files add no prints."""
    manifest = pins()
    codes, blocks, stats = {}, [], Counter()
    for month in MONTHS:
        ticks, prices, reversals = _records(cache, month, manifest, codes)
        marks, counts = _marks(ticks, prices, *_bounds(month))
        blocks.append(marks)
        stats.update(counts)
        stats["time_reversals"] += reversals
        if month == "2025-10":
            overlap = _crosscheck(cache, manifest, codes, ticks, prices, marks)
    grid = pd.date_range("2025-04-01", "2025-11-01", inclusive="left", freq="min", tz="UTC")
    lookup = np.array([np.nan, *codes], dtype=float)
    frame = pd.DataFrame(lookup[np.concatenate(blocks)], index=grid, columns=["last", "first"])
    occupied = np.flatnonzero(frame["last"].notna())
    return frame, {
        **stats,
        "unlabelled_fields": stats["trades"],
        "minutes": len(occupied),
        "empty_minutes": len(grid) - len(occupied),
        "longest_gap_minutes": int(np.diff(np.r_[-1, occupied, len(grid)]).max() - 1),
        "first_minute": grid[occupied[0]].isoformat(),
        "last_minute": grid[occupied[-1]].isoformat(),
        "daily": overlap,
    }
