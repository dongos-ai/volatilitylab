"""Verify the historical cache offline. Only --download requests missing public archives."""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from http.client import IncompleteRead
from itertools import batched
from pathlib import Path
from stat import S_ISREG
from typing import NamedTuple
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.intraday import (
    ROOT,
    constraint,
    depth_sources,
    digest,
    hourly_check,
    influence,
    quotes_sources,
    reserve_study,
    sources,
    transaction_check,
    universe_sources,
    venue_sources,
)


class Item(NamedTuple):
    folder: str
    url: str
    sha256: str
    limit: int

    @property
    def path(self):
        return Path(self.folder) / sources.key(self.url)


def bars(folder, pins):
    for name, sha in pins.items():
        if sha is not None:  # Unlisted symbols and months never become new requests.
            symbol, interval, _ = name.split("-", 2)
            yield Item(folder, f"{sources.ARCHIVE}{symbol}/{interval}/{name}", sha, 10 << 20)


def inventory(extensions=False):
    yield from bars("intraday", sources.manifest("minutes"))
    if not extensions:
        return
    yield from bars("replication", reserve_study.sources())
    yield from bars("constraint", constraint.pins(constraint.PUBLIC / "minutes.json"))
    yield from bars("hourly", hourly_check.pins())
    _, daily, minutes = universe_sources._manifests()
    yield from bars("universe", {n: row["sha256"] for n, row in daily.items()})
    yield from bars("universe", minutes)

    trades = {influence.TRADES: influence.TRADE_SHA, **transaction_check.trade_pins()}
    for name, sha in trades.items():
        url = transaction_check.SOURCE + name.split("-")[0] + "/" + name
        if name == influence.TRADES:
            # Provider publishes two spaces before the filename, with no trailing newline.
            checksum = hashlib.sha256(f"{sha}  {name}".encode("ascii")).hexdigest()
            yield Item("replication", url + ".CHECKSUM", checksum, 512)
        yield Item("replication", url, sha, 32 << 20)
    for name, sha in venue_sources.pins().items():
        yield Item("venue", venue_sources.ARCHIVE + name, sha, 64 << 20)

    depth = (url for _, pair in depth_sources.inputs() for url in pair)
    quotes = (url for _, url in quotes_sources.inputs())
    for folder, urls, pins in (
        ("intraday", sources.ticks(), sources.manifest("ticks")),
        ("intraday/depth", depth, depth_sources.pins()),
        ("quotes", quotes, quotes_sources.pins()),
    ):
        for url in urls:
            yield Item(folder, url, pins[sources.key(url)], 512 << 20)


def check_ranking(cache):
    """Repeat the frozen November selection before fetching any later universe minutes."""
    assets, daily, _ = universe_sources._manifests()
    replay = daily.copy()
    for name, row in daily.items():
        if row["sha256"] is not None:
            data = universe_sources._payload(cache / "universe", name, row["sha256"])
            replay[name] = universe_sources._daily(name.removesuffix(universe_sources.DAILY), data)
    if replay != daily or tuple(universe_sources._rank(replay)[:12]) != assets:
        raise ValueError("daily aggregates or selected symbols differ from the frozen universe")


def checked_size(path, item):
    info = path.lstat()
    if not S_ISREG(info.st_mode) or not 0 < info.st_size <= item.limit or digest(path) != item.sha256:
        raise ValueError("unexpected file type, size or SHA-256")
    return info.st_size


def open_archive(url):
    request = Request(url, headers={"User-Agent": "VolatilityLab/0.4 research"})
    if url.startswith(venue_sources.ARCHIVE):
        return build_opener(ProxyHandler({}), venue_sources._Direct()).open(request, timeout=60)
    if url.startswith((sources.ARCHIVE, sources.TAPE, transaction_check.SOURCE)):
        return urlopen(request, timeout=60)
    raise ValueError("unexpected archive provider")


def receive(item, path):
    for attempt in range(4):
        try:
            with open_archive(item.url) as response, path.open("wb") as out:
                if response.status != 200:
                    raise ValueError("unexpected provider response")
                while chunk := response.read(1 << 20):
                    if out.tell() + len(chunk) > item.limit:
                        raise ValueError("archive exceeds size limit")
                    out.write(chunk)
                if not out.tell() or int(response.headers.get("Content-Length", out.tell())) != out.tell():
                    raise OSError("incomplete download")
            return
        except (OSError, IncompleteRead) as exc:
            if attempt == 3 or isinstance(exc, HTTPError) and exc.code not in (429, 500, 502, 503, 504):
                raise
            time.sleep(2**attempt)


def fetch(cache, item):
    path = cache / item.path
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        # Close all handles before checking, linking or deleting the temporary file on Windows.
        with tempfile.TemporaryDirectory(dir=path.parent) as folder:
            part = Path(folder) / "part"
            receive(item, part)
            size = checked_size(part, item)
            os.link(part, path)  # Atomic create only. Never replace a concurrent writer.
            return size
    except (OSError, IncompleteRead, ValueError) as exc:
        # Provider errors may contain signed redirect URLs.
        raise ValueError(f"{item.path} download failed ({type(exc).__name__})") from None


def retrieve(cache, batch):
    if not batch:
        return 0
    total = completed = 0
    with ThreadPoolExecutor(max_workers=2) as pool:
        # Bound the queue as well as the number of concurrent requests on failure.
        for pair in batched(batch, 2):
            total += sum(pool.map(lambda i: fetch(cache, i), pair))
            completed += len(pair)
            if completed % 100 == 0 or completed == len(batch):
                print(f"Fetched and verified {completed}/{len(batch)}", flush=True)
    return total


def preflight(cache, *, extensions=False, download=False):
    cache = cache.resolve()
    if cache.is_relative_to((ROOT / "research").resolve()):
        raise ValueError("choose a private cache outside research/")
    items = list(inventory(extensions))
    counts = Counter(item.folder for item in items)
    print("Expected", len(items), "files.", ", ".join(f"{k} {n}" for k, n in sorted(counts.items())))
    missing, corrupt = [], []
    total = 0
    for item in items:
        path = cache / item.path
        try:
            if not path.parent.resolve().is_relative_to(cache):
                raise ValueError("cache subdirectory outside the cache")
            total += checked_size(path, item)
        except FileNotFoundError:
            missing.append(item)
        except (OSError, ValueError):
            corrupt.append(item)
    print(
        f"Verified {len(items) - len(missing) - len(corrupt)} files ({total:,} bytes). "
        f"Missing {len(missing)}. Corrupt {len(corrupt)}.",
        flush=True,
    )
    if corrupt:
        print("No downloads. Inspect", ", ".join(str(i.path) for i in corrupt[:5]), file=sys.stderr)
        return 1
    if missing and not download:
        print("First missing file", missing[0].path, "- rerun with --download to fetch missing inputs.")
        return 1
    if extensions:
        daily = [
            i for i in missing if i.folder == "universe" and i.path.name.endswith(universe_sources.DAILY)
        ]
        total += retrieve(cache, daily)
        check_ranking(cache)
        missing_daily = set(daily)
        pending = [i for i in missing if i not in missing_daily]
    else:
        pending = missing
    total += retrieve(cache, pending)
    if missing:
        print(f"Verified {len(items)} files ({total:,} bytes). Missing 0. Corrupt 0.")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "data_cache", help="parent of historical caches")
    parser.add_argument("--extensions", action="store_true", help="include all supplementary studies")
    parser.add_argument(
        "--download", action="store_true", help="fetch missing files after checking the cache"
    )
    args = parser.parse_args(argv)
    try:
        return preflight(args.cache, extensions=args.extensions, download=args.download)
    except (OSError, ValueError) as exc:
        print("Cache check failed.", exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
