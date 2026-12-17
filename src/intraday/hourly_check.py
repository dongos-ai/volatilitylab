"""Reconcile complete exchange hours using exact decimal quantities and integer counts."""

from __future__ import annotations

import calendar
import json
from collections import Counter
from decimal import Context, Decimal, Inexact, localcontext
from itertools import groupby
from pathlib import Path

from . import ASSETS, STUDY, digest
from .reserve_clock import OVERRUNS
from .sources import manifest
from .transaction_check import FIELDS, rows
from .verify import require

TALLY = ("scheduled", "minute_complete", "hour_complete", "paired", "agree")


def pins():
    path = STUDY / "quality" / "hours.json"
    require(digest(path) == "5445c9414aa3cd85849bac95c77fc0baed9097388e756de6ee74eb6355e90993", "hourly pins")
    checks = json.loads(path.read_bytes())
    expected = {n.replace("-1m-", "-1h-") for n in (*manifest("minutes"), *OVERRUNS)}
    require(checks.keys() == expected, "hourly file inventory")
    return checks


def slots(path: Path, width: int):
    year, month = map(int, path.name[-11:-4].split("-"))
    base = calendar.timegm((year, month, 1, 0, 0, 0))
    stop = calendar.monthrange(year, month)[1] * 86400
    scale = 1_000_000 if year >= 2025 else 1000
    previous = -1
    for r in rows(path):
        start, end = int(r[0]), int(r[6])
        offset = start // scale - base
        require(
            start % scale == 0 and previous < offset < stop and offset % width == 0,
            "unaligned or duplicate bar",
        )
        previous = offset
        if end == start + width * scale - 1:
            yield offset // 3600, r


def fields(r):
    return tuple(Decimal(r[k]) if k != 8 else int(r[k]) for k in (1, 2, 3, 4, 5, 7, 8, 9, 10))


def combine(records):
    # Inputs are in strictly increasing UTC minute order. Return open, high, low,
    # close, base and quote volumes, count, and both taker-buy volumes.
    cols = list(zip(*records, strict=True))
    return (cols[0][0], max(cols[1]), min(cols[2]), cols[3][-1], *(sum(col) for col in cols[4:]))


def month_check(minute: Path, hour: Path):
    year, month = map(int, hour.name[-11:-4].split("-"))
    scheduled = calendar.monthrange(year, month)[1] * 24
    raw = {i: fields(row) for i, row in slots(hour, 3600)}
    n = paired = 0
    differences = []
    for i, group in groupby(slots(minute, 60), key=lambda x: x[0]):
        part = [fields(row) for _, row in group]
        if len(part) != 60:
            continue
        n += 1
        if i not in raw:
            continue
        paired += 1
        mismatch = [k for k, v, w in zip(FIELDS, combine(part), raw[i], strict=True) if v != w]
        if mismatch:
            differences.append([i, mismatch])
    return {
        "scheduled": scheduled,
        "minute_complete": n,
        "hour_complete": len(raw),
        "paired": paired,
        "agree": paired - len(differences),
        "differences": differences,
    }


def check(cache: Path, extra: dict):
    names = manifest("minutes")
    hourly = pins()
    results = {}
    with localcontext(Context(prec=50)) as ctx:
        ctx.traps[Inexact] = True
        for name in sorted((*names, *OVERRUNS)):
            minute = cache / ("intraday" if name in names else "replication") / name
            hour = cache / "hourly" / name.replace("-1m-", "-1h-")
            require(
                digest(hour) == hourly[hour.name]
                and digest(minute) == (names if name in names else extra)[name],
                "paired hashes",
            )
            results[name] = month_check(minute, hour)
    return results


def summarize(records):
    require(set(records) == set(manifest("minutes")) | set(OVERRUNS), "paired inventory")
    result = {}
    for name, row in sorted(records.items()):
        market = name.split("-")[0]
        key = market if market in ASSETS else name
        total = result.setdefault(key, Counter())
        days = calendar.monthrange(*map(int, name[-11:-4].split("-")))[1]
        require(set(row) == {*TALLY, "differences"} and row["scheduled"] == 24 * days, "month")
        for col in TALLY:
            require(type(row[col]) is int and 0 <= row[col] <= 24 * days, "hour count")
            total[col] += row[col]
        for col in ("minute_complete", "hour_complete"):
            require(row["paired"] <= row[col], "complete total")
        require(row["minute_complete"] + row["hour_complete"] - row["paired"] <= 24 * days, "paired total")
        require(row["paired"] - row["agree"] == len(row["differences"]), "difference count")
        previous = -1
        for i, kinds in row["differences"]:
            require(type(i) is int and previous < i < 24 * days, "hour order")
            require(kinds and [k for k in FIELDS if k in kinds] == kinds, "field order")
            previous = i
            total.update(kinds)
    return {k: dict(v) for k, v in result.items()}
