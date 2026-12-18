"""Download only public, preselected objects. Pin original bytes before any estimation."""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import tempfile
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

from . import ASSETS, PLAN, STUDY, digest

ARCHIVE = "https://data.binance.vision/data/spot/monthly/klines/"
TAPE = "https://datasets.tardis.dev/v1/"
MARKET = "https://data-api.binance.vision/api/v3/"
COLUMNS = [
    "start",
    "open",
    "high",
    "low",
    "close",
    "base",
    "end",
    "quote",
    "trades",
    "buy_base",
    "buy",
    "ignore",
]
BAR_COLUMNS = [c for c in COLUMNS if c not in ("start", "end", "ignore")]


def months():
    for d in pd.date_range(PLAN["first"], PLAN["last_exclusive"], inclusive="left", freq="MS"):
        for s in ASSETS:
            yield f"{ARCHIVE}{s}/1m/{s}-1m-{d:%Y-%m}.zip"


def ticks():
    for year in PLAN["tick_years"]:
        for month in PLAN["tick_months"]:
            for venue in PLAN["venues"]:
                for asset in PLAN["tick_assets"]:
                    old = asset == "BTC" and (year, month) <= (2026, 7)
                    name = asset + "USDT" if venue == "binance" else ("XBT" if old else asset) + "-USD"
                    for channel in ("quotes", "trades"):
                        yield f"{TAPE}{venue}/{channel}/{year}/{month:02}/01/{name}.csv.gz"


def key(url: str) -> str:
    return url.removeprefix(TAPE).replace("/", "_") if url.startswith(TAPE) else url.rsplit("/", 1)[-1]


def verify(path: Path, expected: str) -> None:
    if digest(path) != expected:
        raise ValueError(f"source digest mismatch for {path.name}")


def request(url: str, out, limit: int) -> None:
    """Bound response size, retry transient failures and never log redirected URLs."""
    if not url.startswith((ARCHIVE, TAPE, MARKET)):
        raise ValueError("unexpected provider")
    for attempt in range(4):
        out.seek(0)
        out.truncate()
        try:
            with urlopen(
                Request(url, headers={"User-Agent": "VolatilityLab/0.4 research"}), timeout=60
            ) as response:
                while chunk := response.read(1 << 20):
                    if out.tell() + len(chunk) > limit:
                        raise ValueError("public response exceeds limit")
                    out.write(chunk)
                if not out.tell() or int(response.headers.get("Content-Length", out.tell())) != out.tell():
                    raise OSError("incomplete response")
                return
        except (OSError, HTTPError) as e:
            if isinstance(e, HTTPError) and e.code not in (429, 500, 502, 503, 504):
                raise
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def read_small(url: str, limit: int = 1 << 20) -> bytes:
    buf = io.BytesIO()
    request(url, buf, limit)
    return buf.getvalue()


def _fetch(url: str, cache: Path, expected: str | None) -> tuple[str, str]:
    path = cache / key(url)
    if url.startswith(ARCHIVE) and expected is None:
        sha, remote = read_small(url + ".CHECKSUM", 512).decode("ascii").split()
        if remote.lstrip("*") != path.name or not re.fullmatch("[a-f0-9]{64}", sha):
            raise ValueError("malformed provider checksum")
        expected = sha
    if path.exists():
        if expected is None and not path.with_suffix(".sha256").exists():
            raise ValueError("unverified cache entry")
        verify(path, expected or path.with_suffix(".sha256").read_text().strip())
        return path.name, digest(path)
    with tempfile.NamedTemporaryFile(dir=cache, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            request(url, stream, (512 if url.startswith(TAPE) else 10) << 20)
            stream.flush()
            actual = digest(tmp)
            if expected and actual != expected:
                raise ValueError("provider digest mismatch")
            if url.startswith(TAPE):
                import gzip

                with gzip.open(tmp) as gz:
                    if not gz.readline(250).startswith(b"exchange,symbol,timestamp,local_timestamp,"):
                        raise ValueError("unrecognised tick schema")
                    while gz.read(4 << 20):
                        pass
            os.link(tmp, path)
            if expected is None:
                path.with_suffix(".sha256").write_text(actual + "\n")
            return path.name, actual
        finally:
            tmp.unlink(missing_ok=True)


def manifest(kind: str) -> dict[str, str]:
    if kind not in ("minutes", "ticks"):
        raise ValueError("unknown data panel")
    pins = json.loads((STUDY / (kind + ".json")).read_bytes())
    urls = list(months() if kind == "minutes" else ticks())
    if set(pins) != {key(url) for url in urls} or not all(
        re.fullmatch("[0-9a-f]{64}", x) for x in pins.values()
    ):
        raise ValueError("source manifest does not match the study")
    return pins


def fetch(kind: str, cache: Path, workers: int, *, freeze: Path | None = None) -> dict[str, str]:
    """An explicit first freeze writes new pins. Normal replications only consume checked-in pins."""
    if kind not in ("minutes", "ticks") or not 1 <= workers <= 6:
        raise ValueError("invalid panel or worker count")
    if freeze and freeze.exists():
        raise FileExistsError(freeze)
    pins = manifest(kind) if not freeze else {}
    cache.mkdir(parents=True, exist_ok=True)
    urls = list(months() if kind == "minutes" else ticks())
    records = {}
    errors = []
    with ThreadPoolExecutor(workers) as pool:
        todo = {pool.submit(_fetch, u, cache, pins.get(key(u))): key(u) for u in urls}
        for i, task in enumerate(as_completed(todo), 1):
            try:
                name, sha = task.result()
                records[name] = sha
            except (ValueError, OSError, EOFError) as e:
                errors.append(todo[task])
                print("Failed", todo[task], type(e).__name__, str(e)[:95])
            if i % 16 == 0 or i == len(urls):
                print(f"{kind}  {i}/{len(urls)}  {len(records)} verified", flush=True)
    if errors:
        raise RuntimeError(f"{len(errors)} missing or invalid sources. First failure {errors[0]}")
    if freeze:
        with freeze.open("x", encoding="utf8") as f:
            json.dump(records, f, indent=2, sort_keys=True)
            f.write("\n")
    return records


def validate_bars(frame: pd.DataFrame, scale: int) -> pd.DataFrame:
    """Convert exchange integer times to UTC. Gaps stay visible, including within an hour."""
    if frame.empty or frame.columns.tolist() != COLUMNS:
        raise ValueError("wrong candle schema")
    for c in COLUMNS:
        frame[c] = pd.to_numeric(frame[c], errors="raise")
    if not np.isfinite(frame.to_numpy(dtype=float)).all():
        raise ValueError("nonfinite bar")
    for col in ("start", "end", "trades"):
        if frame[col].dtype.kind not in "iu":
            raise ValueError("noninteger clock or trade count")
    start = frame.start.to_numpy()
    interval = 60_000 * scale
    if (start % interval).any() or (np.diff(start) <= 0).any() or (frame.end != start + interval - 1).any():
        raise ValueError("invalid bar boundaries or non-monotonic archive")
    if (
        (frame.low <= 0)
        | (frame.low > frame.open)
        | (frame.low > frame.close)
        | (frame.high < frame.close)
        | (frame.high < frame.open)
        | (frame.base < 0)
        | (frame.quote < 0)
        | (frame.buy < 0)
        | (frame.buy_base < 0)
        | (frame.trades < 0)
        | (frame.buy_base > frame.base)
        | (frame.buy > frame.quote)
        | ((frame.trades == 0) != (frame.base == 0))
        | ((frame.trades == 0) != (frame.quote == 0))
    ).any():
        raise ValueError("inconsistent price, volume or trade count")
    bars = frame[BAR_COLUMNS].copy()
    bars.index = pd.to_datetime(start, unit="ms" if scale == 1 else "us", utc=True)
    bars.index.name = "minute"
    return bars


def unpack(payload: bytes, name: str) -> pd.DataFrame:
    if not re.fullmatch(r"[A-Z0-9]+-1m-\d{4}-\d{2}\.zip", name):
        raise ValueError("unexpected filename")
    first = pd.Timestamp(name[-11:-4] + "-01", tz="UTC")
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        if z.namelist() != [name[:-4] + ".csv"] or z.infolist()[0].file_size > 32 << 20:
            raise ValueError("unexpected archive members")
        with z.open(z.namelist()[0]) as stream:
            raw = pd.read_csv(stream, header=None, float_precision="round_trip")
    raw.columns = COLUMNS
    # In March 2023 the last candle before an interruption ends early.
    # Reject other clock errors and never use an incomplete bar as a full minute.
    scale = 1000 if first.year >= 2025 else 1
    delta = 60_000 * scale
    short = (raw.end >= raw.start) & (raw.end < raw.start + delta - 1)
    # Quarantine on the bar's own timestamp with no dependency on the next trade.
    outage = pd.Timestamp("2023-03-24T12:39:00Z").value // 1_000_000
    quarantine = short & (raw.start == outage)
    if quarantine.sum() > 1:
        raise ValueError("duplicate abbreviated bar")
    bars = validate_bars(raw.loc[~quarantine].copy(), scale)
    bars.attrs["quarantined"] = int(quarantine.sum())
    if bars.index[0] < first or bars.index[-1] >= first + pd.offsets.MonthBegin():
        raise ValueError("bar outside named month")
    return bars


def load_bars(symbol: str, cache: Path, *, since=None) -> pd.DataFrame:
    if symbol not in ASSETS:
        raise ValueError("unknown symbol")
    frames = []
    for name, expected in sorted(manifest("minutes").items()):
        if not name.startswith(symbol + "-"):
            continue
        if since is not None and name[-11:-4] < since.strftime("%Y-%m"):
            continue
        payload = (cache / name).read_bytes()
        if hashlib.sha256(payload).hexdigest() != expected:
            raise ValueError(f"source digest mismatch for {name}")
        frames.append(unpack(payload, name))
    result = pd.concat(frames, verify_integrity=True)
    result.attrs["quarantined"] = sum(f.attrs["quarantined"] for f in frames)
    return result
