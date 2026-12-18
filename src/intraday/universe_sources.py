"""Frozen spot directory, November 2022 ranking and exact-symbol minute archives."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import zipfile
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal, Inexact, localcontext
from pathlib import Path

import pandas as pd

from . import ASSETS, STUDY
from .constraint import ASSETS as CONSTRAINT_ASSETS
from .replication_sources import COHORTS, pin_bytes, unpack
from .sources import ARCHIVE, COLUMNS, _fetch, verify

PUBLIC = STUDY / "universe"
INVENTORY_SHA256 = "3cc883b91c73749626b4145002bf2a6813c6e520da357ebff8d59882cae74241"
MINUTES_SHA256 = "c1427a1a3c6811ba1880d029aae02e73ddee3df28456186f7973df322b8ec20c"
EXCLUDED = frozenset(ASSETS).union(CONSTRAINT_ASSETS, *(c.assets for c in COHORTS.values()))
MONTHS = tuple(pd.date_range("2022-01", "2026-11", freq="MS").strftime("%Y-%m"))
DAILY = "-1d-2022-11.zip"
DAY_MS = 86_400_000
NOVEMBER = pd.Timestamp("2022-11-01", tz="UTC").value // 1_000_000
SYMBOL = re.compile(r"[A-Z0-9]+USDT")
NUMBER = re.compile(r"[0-9]+(?:\.[0-9]+)?")
SHA = re.compile("[a-f0-9]{64}")


def _status(asset: str, valid_days: int) -> str:
    if valid_days < 30:
        return "ineligible"
    return "excluded" if asset in EXCLUDED else "eligible"


def _daily(asset: str, payload: bytes) -> dict:
    """Count full, active UTC days. Never convert the provider's quote amounts to floats."""
    name = asset + DAILY
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        if z.namelist() != [name[:-4] + ".csv"] or z.infolist()[0].file_size > 128 << 10:
            raise ValueError(f"{name}: unexpected archive members")
        text = z.read(z.namelist()[0]).decode("ascii")
    total = Decimal(0)
    previous = NOVEMBER - DAY_MS
    rows = full = valid = 0
    with localcontext() as ctx:
        ctx.prec = 80
        ctx.traps[Inexact] = True
        for row in csv.reader(io.StringIO(text), strict=True):
            if (
                len(row) != len(COLUMNS)
                or not all(NUMBER.fullmatch(x) for x in row)
                or not all(row[i].isdigit() for i in (0, 6, 8))
            ):
                raise ValueError(f"{name}: invalid daily schema")
            start, end, trades = (int(row[i]) for i in (0, 6, 8))
            if not (
                start % DAY_MS == 0
                and previous < start < NOVEMBER + 30 * DAY_MS
                and start <= end < start + DAY_MS
            ):
                raise ValueError(f"{name}: invalid daily clock")
            previous = start
            opening, high, low, close, base, quote, buy_base, buy = (
                Decimal(row[i]) for i in (1, 2, 3, 4, 5, 7, 9, 10)
            )
            if not (
                0 < low <= opening <= high
                and low <= close <= high
                and buy_base <= base
                and buy <= quote
                and (trades == 0) == (base == 0) == (quote == 0)
            ):
                raise ValueError(f"{name}: inconsistent price, volume or trade count")
            complete = end == start + DAY_MS - 1
            rows += 1
            full += int(complete)
            valid += int(complete and trades > 0 and quote > 0)
            total += quote
    if not rows:
        raise ValueError(f"{name}: empty daily file")
    return {
        "days": rows,
        "full_days": full,
        "valid_days": valid,
        "quote_volume": format(total, "f"),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "status": _status(asset, valid),
    }


def _rank(daily: dict) -> list[str]:
    """Reconstruct eligibility, exclusions and the entire ranking from public aggregates."""
    amounts = {}
    for name, row in daily.items():
        asset = name.removesuffix(DAILY)
        if row == {"status": "unlisted", "sha256": None}:
            continue
        if not isinstance(row, dict) or set(row) != {
            "days",
            "full_days",
            "valid_days",
            "quote_volume",
            "sha256",
            "status",
        }:
            raise ValueError(f"{name}: invalid daily record")
        valid, full, days = row["valid_days"], row["full_days"], row["days"]
        total, sha = row["quote_volume"], row["sha256"]
        if not (
            all(type(n) is int for n in (valid, full, days))
            and 0 <= valid <= full <= days <= 30
            and days > 0
            and isinstance(total, str)
            and NUMBER.fullmatch(total)
            and (not valid or Decimal(total) > 0)
            and (valid or full < days or Decimal(total) == 0)
            and isinstance(sha, str)
            and SHA.fullmatch(sha)
            and row["status"] == _status(asset, valid)
        ):
            raise ValueError(f"{name}: invalid eligibility or source digest")
        if row["status"] == "eligible":
            amounts[asset] = Decimal(total)
    return sorted(amounts, key=lambda s: (amounts[s].copy_negate(), s))


def _read(name: str, expected: str) -> dict:
    raw = (PUBLIC / name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"frozen inventory digest mismatch for {name}")
    data = json.loads(raw)
    if not isinstance(data, dict) or raw != pin_bytes(data):
        raise ValueError(f"noncanonical {name}")
    return data


def _selection(snapshot: dict) -> tuple[str, ...]:
    if set(snapshot) != {"snapshot_utc", "symbols", "daily", "excluded", "ranking", "selected"}:
        raise ValueError("wrong directory snapshot fields")
    symbols = snapshot["symbols"]
    daily = snapshot["daily"]
    if not (
        snapshot["snapshot_utc"] == "2026-12-16"
        and isinstance(symbols, list)
        and len(symbols) == 3788
        and all(isinstance(s, str) and s for s in symbols)
        and symbols == sorted(set(symbols))
        and isinstance(daily, dict)
        and set(daily) == {s + DAILY for s in symbols if SYMBOL.fullmatch(s)}
        and len(daily) == 792
        and len(EXCLUDED) == 18
        and snapshot["excluded"] == sorted(EXCLUDED)
    ):
        raise ValueError("wrong directory snapshot, daily coverage or exclusions")
    ranking = _rank(daily)
    if len(ranking) < 12 or snapshot["ranking"] != ranking or snapshot["selected"] != ranking[:12]:
        raise ValueError("wrong eligibility ranking or selected symbols")
    return tuple(ranking[:12])


def _manifests() -> tuple[tuple[str, ...], dict, dict]:
    snapshot = _read("inventory.json", INVENTORY_SHA256)
    assets = _selection(snapshot)
    minutes = _read("minutes.json", MINUTES_SHA256)
    if set(minutes) != {f"{s}-1m-{m}.zip" for s in assets for m in MONTHS} or any(
        sha is not None and not (isinstance(sha, str) and SHA.fullmatch(sha)) for sha in minutes.values()
    ):
        raise ValueError("wrong minute archive coverage or digests")
    return assets, snapshot["daily"], minutes


def inventory() -> tuple[str, ...]:
    """Check both frozen manifests and return the top twelve in selection order."""
    return _manifests()[0]


def _listed(asset: str) -> dict[str, str]:
    assets, _, minutes = _manifests()
    if asset not in assets:
        raise ValueError("asset outside the selected universe")
    return {name: sha for name, sha in minutes.items() if name.startswith(asset + "-") and sha is not None}


def available(asset: str) -> tuple[str, ...]:
    """Listed YYYY-MM values in calendar order. A listed month can still contain gaps."""
    return tuple(name[-11:-4] for name in _listed(asset))


def _payload(cache: Path, name: str, sha: str) -> bytes:
    payload = (cache / name).read_bytes()
    if hashlib.sha256(payload).hexdigest() != sha:
        raise ValueError(f"source digest mismatch for {name}")
    return payload


def _download(cache: Path, pins: dict[str, str]) -> None:
    def fetch(name: str) -> None:
        asset, interval, _ = name.split("-", 2)
        url = f"{ARCHIVE}{asset}/{interval}/{name}"
        try:
            _fetch(url, cache, pins[name])
        except (OSError, EOFError, ValueError) as exc:
            raise ValueError(f"{name}: {exc}") from exc

    cache.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i, _ in enumerate(pool.map(fetch, pins), 1):
            if i % 64 == 0 or i == len(pins):
                print(f"universe {i}/{len(pins)} archives verified", flush=True)


def _compare_day(day: list[str], minutes: list[list[str]]) -> None:
    """Test the ranking inputs against the traded prices and exact sums in the training source."""
    if len(minutes) != 1440 or any(int(row[0]) != int(day[0]) + i * 60_000 for i, row in enumerate(minutes)):
        raise ValueError("incomplete ranking day in the minute file")
    with localcontext() as ctx:
        ctx.prec = 80
        ctx.traps[Inexact] = True
        for j in (5, 7, 8, 9, 10):
            if sum(Decimal(row[j]) for row in minutes) != Decimal(day[j]):
                raise ValueError(f"volume or trade count mismatch in column {j}")
    active = [row for row in minutes if int(row[8])]
    if not active or [Decimal(x) for x in day[1:5]] != [
        Decimal(active[0][1]),
        max(Decimal(row[2]) for row in active),
        min(Decimal(row[3]) for row in active),
        Decimal(active[-1][4]),
    ]:
        raise ValueError("daily prices disagree with traded minutes")


def reconcile(asset: str, cache: Path) -> None:
    """Additional post-fit source check. No imputation or changes to ranking on failure."""
    _, daily, minute = _manifests()
    dname, mname = asset + DAILY, asset + "-1m-2022-11.zip"

    def rows(name: str, sha: str) -> list[list[str]]:
        with zipfile.ZipFile(io.BytesIO(_payload(cache, name, sha))) as z:
            return list(csv.reader(io.StringIO(z.read(name[:-4] + ".csv").decode("ascii")), strict=True))

    days = rows(dname, daily[dname]["sha256"])
    minutes = rows(mname, minute[mname])
    if len(days) != 30 or len(minutes) != len(days) * 1440:
        raise ValueError("incomplete overlap for the selection month")
    for i, day in enumerate(days):
        _compare_day(day, minutes[i * 1440 : (i + 1) * 1440])


def prepare(cache: Path, *, download: bool) -> tuple[str, ...]:
    """Replay daily selection before acquiring any minutes. Never rediscover the universe."""
    assets, daily, minutes = _manifests()
    listed = {name: row["sha256"] for name, row in daily.items() if row["sha256"] is not None}
    if download:
        _download(cache, listed)
    replay = daily.copy()
    for name, sha in listed.items():
        replay[name] = _daily(name.removesuffix(DAILY), _payload(cache, name, sha))
    if replay != daily or tuple(_rank(replay)[:12]) != assets:
        raise ValueError("daily archive aggregates or selected symbols differ from snapshot")
    pins = {name: sha for name, sha in minutes.items() if sha is not None}
    if download:
        _download(cache, pins)
    else:
        for name, sha in pins.items():
            verify(cache / name, sha)
    return assets


def load(asset: str, cache: Path) -> pd.DataFrame:
    """Validate the exact monthly bytes again at use. Leave all absent minutes as gaps."""
    frames = []
    for name, sha in _listed(asset).items():
        payload = _payload(cache, name, sha)
        try:
            frames.append(unpack(payload, name))
        except (ValueError, TypeError, zipfile.BadZipFile) as exc:
            raise ValueError(f"{name}: {exc}") from exc
    if not frames:
        raise ValueError(f"no listed minute archives for {asset}")
    bars = pd.concat(frames, verify_integrity=True)
    bars.attrs["quarantined"] = sum(f.attrs["quarantined"] for f in frames)
    return bars
