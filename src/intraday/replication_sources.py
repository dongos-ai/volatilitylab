"""Fixed held-out markets. A missing source blocks its whole cohort."""

from __future__ import annotations

import hashlib
import io
import json
import re
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import STUDY
from .sources import ARCHIVE, COLUMNS, _fetch, validate_bars

PUBLIC = STUDY / "replication"
# Exact UTC identities from clock-sensitivity.md. Strict ingestion rejects all four.
CLOCKS = {
    "BTCUSDT": ("14:09:00", "13:47:20.521"),
    "ETHUSDT": ("14:08:00", "13:47:20.528"),
    "XRPUSDT": ("14:08:00", "13:47:21.656"),
    "LTCUSDT": ("14:08:00", "13:47:21.253"),
}


@dataclass(frozen=True)
class Cohort:
    assets: tuple[str, ...]
    history: str
    start: str
    end: str  # exclusive

    def files(self, asset: str) -> list[str]:
        if asset not in self.assets:
            raise ValueError("unregistered asset")
        dates = pd.date_range(self.history, self.end, freq="MS", inclusive="left")
        return [f"{asset}-1m-{d:%Y-%m}.zip" for d in dates]

    def urls(self) -> dict[str, str]:
        return {name: f"{ARCHIVE}{s}/1m/{name}" for s in self.assets for name in self.files(s)}


COHORTS = {
    "assets": Cohort(
        ("ADAUSDT", "BNBUSDT", "DOGEUSDT", "LTCUSDT", "LINKUSDT", "AVAXUSDT", "ATOMUSDT", "TRXUSDT"),
        "2022-01-01",
        "2023-01-01",
        "2026-12-01",
    ),
    "earlier": Cohort(
        ("BTCUSDT", "ETHUSDT", "XRPUSDT", "LTCUSDT"),
        "2019-01-01",
        "2020-01-01",
        "2022-01-01",
    ),
}


def pin_bytes(pins: dict) -> bytes:
    return (json.dumps(pins, sort_keys=True, indent=2) + "\n").encode()


def checked_pins(path: Path) -> dict[str, str]:
    raw = path.read_bytes()
    pins = json.loads(raw)
    expected = {n for cohort in COHORTS.values() for n in cohort.urls()}
    if (
        not isinstance(pins, dict)
        or set(pins) != expected
        or not all(isinstance(x, str) and re.fullmatch("[0-9a-f]{64}", x) for x in pins.values())
    ):
        raise ValueError("replication archive list differs from the plan")
    if raw != pin_bytes(pins):
        raise ValueError("noncanonical replication pins")
    return pins


def acquire(cohort: Cohort, cache: Path, pins: dict | None, workers: int = 3) -> dict:
    """None requests original provider checksums. Normal replay always supplies published pins."""
    if not 1 <= workers <= 3:
        raise ValueError("use one to three workers")
    cache.mkdir(parents=True, exist_ok=True)
    result = {}
    failed = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        tasks = {
            pool.submit(_fetch, url, cache, pins[name] if pins is not None else None): name
            for name, url in cohort.urls().items()
        }
        for i, task in enumerate(as_completed(tasks), 1):
            try:
                name, sha = task.result()
                result[name] = sha
            except (OSError, ValueError, EOFError) as exc:
                failed.append(tasks[task])
                print("Source error", tasks[task], type(exc).__name__, str(exc)[:100], flush=True)
            if i % 32 == 0 or i == len(tasks):
                print(f"{i}/{len(tasks)} archives, {len(result)} verified", flush=True)
    if failed:
        raise RuntimeError(f"{len(failed)} archive failures, beginning with {failed[0]}")
    return result


def _validate_removed(rows: pd.DataFrame) -> None:
    """Apply the same non-clock checks to discarded rows without inventing an end tick."""
    if not np.isfinite(rows.to_numpy(dtype=float)).all() or rows.trades.dtype.kind not in "iu":
        raise ValueError("invalid quarantined observation")
    for r in rows.itertuples(index=False):
        if not (
            0 < r.low <= r.open <= r.high
            and r.low <= r.close <= r.high
            and r.trades >= 0
            and 0 <= r.buy_base <= r.base
            and 0 <= r.buy <= r.quote
            and (r.trades == 0) == (r.base == 0) == (r.quote == 0)
        ):
            raise ValueError("invalid quarantined price, volume or trade count")


def _check_earlier(raw: pd.DataFrame, name: str, invalid: np.ndarray) -> None:
    """Only a fixed December file, matching both bad ticks and the next start, is eligible."""

    def tick(time):
        return pd.Timestamp(f"2020-12-21T{time}Z").value // 1_000_000

    symbol = name.split("-")[0]
    if symbol not in CLOCKS or name != f"{symbol}-1m-2020-12.zip":
        if invalid.any():
            raise ValueError("unexpected invalid clock")
        return
    start, end = map(tick, CLOCKS[symbol])
    if invalid.sum() != 1:
        raise ValueError("missing or additional disputed clock")
    i = int(invalid.argmax())
    if (
        raw.start.iat[i] != start
        or raw.end.iat[i] != end
        or i + 1 >= len(raw)
        or raw.start.iat[i + 1] != tick("18:00:00")
    ):
        raise ValueError("disputed clock identity mismatch")


def unpack(payload: bytes, name: str, *, sensitivity: bool = False) -> pd.DataFrame:
    """Validate every field, then drop precisely the abbreviated rows fixed in the protocol."""
    if not re.fullmatch(r"[A-Z0-9]+-1m-\d{4}-\d{2}\.zip", name):
        raise ValueError("unexpected monthly filename")
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        if z.namelist() != [name[:-4] + ".csv"] or z.infolist()[0].file_size > 32 << 20:
            raise ValueError("unexpected archive members")
        with z.open(z.namelist()[0]) as stream:
            raw = pd.read_csv(stream, header=None, float_precision="round_trip")
    raw.columns = COLUMNS
    first = pd.Timestamp(name[-11:-4] + "-01", tz="UTC")
    scale = 1000 if first.year >= 2025 else 1
    if raw.end.dtype.kind not in "iu" or raw.start.dtype.kind not in "iu":
        raise ValueError("noninteger bar clock")
    if (
        (raw.start % (60_000 * scale)).any()
        or not raw.start.is_monotonic_increasing
        or not raw.start.is_unique
    ):
        raise ValueError("invalid or duplicate bar start")
    starts = pd.to_datetime(raw.start, unit="ms" if scale == 1 else "us", utc=True)
    if starts.iat[0] < first or starts.iat[-1] >= first + pd.offsets.MonthBegin():
        raise ValueError("bar outside named month")
    complete = raw.start + 60_000 * scale - 1
    short = ((raw.end >= raw.start) & (raw.end < complete)).to_numpy()
    invalid = (raw.end < raw.start).to_numpy()
    if sensitivity:
        _check_earlier(raw, name, invalid)
    elif invalid.any():
        raise ValueError("end before start in planned cohort")
    omit = short | invalid
    if omit.any():
        _validate_removed(raw.loc[omit])
    bars = validate_bars(raw.loc[~omit].copy(), scale)
    bars.attrs["quarantined"] = int(short.sum())
    bars.attrs["reversed"] = int(invalid.sum())
    return bars


def load(cohort: Cohort, asset: str, cache: Path, pins: dict, *, sensitivity: bool = False) -> pd.DataFrame:
    frames = []
    for name in cohort.files(asset):
        payload = (cache / name).read_bytes()
        if hashlib.sha256(payload).hexdigest() != pins[name]:
            raise ValueError(f"source digest mismatch for {name}")
        try:
            frames.append(unpack(payload, name, sensitivity=sensitivity))
        except (ValueError, TypeError, zipfile.BadZipFile) as exc:
            raise ValueError(f"{name}: {exc}") from exc
    bars = pd.concat(frames, verify_integrity=True)
    bars.attrs["quarantined"] = sum(f.attrs["quarantined"] for f in frames)
    bars.attrs["reversed"] = sum(f.attrs["reversed"] for f in frames)
    return bars
