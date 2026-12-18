"""Check reported minutes against the pinned records of individual trades, in file order."""

from __future__ import annotations

import csv
import io
import json
import zipfile
from collections import Counter
from decimal import Context, Decimal, Inexact, localcontext
from itertools import groupby
from pathlib import Path
from typing import NamedTuple

from . import STUDY, digest
from .reserve_clock import OVERRUNS, affected
from .verify import require

MINUTE = 60_000
DAY = MINUTE * 1440
FIELDS = ("open", "high", "low", "close", "base", "quote", "trades", "buy_base", "buy_quote")
SOURCE = "https://data.binance.vision/data/spot/daily/trades/"
DAILY = {
    "LINKUSDT-1m-2021-04.zip": "LINKUSDT-trades-2021-04-25.zip",
    "TRXUSDT-1m-2021-04.zip": "TRXUSDT-trades-2021-04-25.zip",
    "TRXUSDT-1m-2021-12.zip": "TRXUSDT-trades-2021-12-24.zip",
}


def trade_pins():
    path = STUDY / "reserve" / "trades.json"
    require(digest(path) == "cd97cf374fb98c9567831a75dad6f0cba5bc74ae7ba813fee053438e44582a28", "trade pins")
    pins = json.loads(path.read_bytes())
    require(set(pins) == set(DAILY.values()) and set(DAILY) == set(OVERRUNS), "matched days")
    return pins


def rows(path: Path):
    with zipfile.ZipFile(path) as z:
        member = path.with_suffix(".csv").name
        require(z.namelist() == [member] and z.getinfo(member).file_size <= 64 << 20, "trade check ZIP")
        with z.open(member) as stream:
            yield from csv.reader(io.TextIOWrapper(stream, encoding="ascii", newline=""))


class Trade(NamedTuple):
    time: int
    price: Decimal
    size: Decimal
    value: Decimal
    taker_buy: bool


def transactions(path: Path, first: int):
    previous = None
    last = first
    for key, price, qty, value, clock, buyer_maker, best_match in rows(path):
        when, number = int(clock), int(key)
        require(
            last <= when < first + DAY and (previous is None or previous + 1 == number), "trade order or ID"
        )
        require(buyer_maker in {"True", "False"} and best_match in {"True", "False"}, "trade flags")
        trade = Trade(when, Decimal(price), Decimal(qty), Decimal(value), buyer_maker == "False")
        require(all(x.is_finite() and x > 0 for x in trade[1:4]), "invalid trade")
        yield trade
        previous, last = number, when


def values(items: list[Trade]):
    prices = [t.price for t in items]
    return (
        prices[0],
        max(prices),
        min(prices),
        prices[-1],
        sum(t.size for t in items),
        sum(t.value for t in items),
        len(items),
        sum(t.size for t in items if t.taker_buy),
        sum(t.value for t in items if t.taker_buy),
    )


def differences(bar, trades):
    if not trades:
        return list(FIELDS) if bar[6] else []
    return [key for key, x, y in zip(FIELDS, bar, values(trades), strict=True) if x != y]


def subset(bar, trades):
    """After seeing a disagreement, check for a contiguous matching part of the minute."""
    n = bar[6]
    if not 0 < n < len(trades):
        return None
    offsets = [i for i in range(len(trades) - n + 1) if values(trades[i : i + n]) == bar]
    if len(offsets) != 1:
        return None
    i = offsets[0]
    tie = any(trades[j - 1].time == trades[j].time for j in (i, i + n) if 0 < j < len(trades))
    return {"offset": i, "tied_boundary": tie}


def reconcile(month: Path, tape: Path):
    name = month.name
    start, stop, _ = OVERRUNS[name]
    day = start // DAY * DAY
    # Check the clock disagreement even when the monetary quantities agree.
    affected(month.read_bytes(), name)
    bars = {}
    for row in rows(month):
        minute = int(row[0])
        if day <= minute < day + DAY:
            bars[minute] = tuple(
                Decimal(row[k]) if k != 8 else int(row[k]) for k in (1, 2, 3, 4, 5, 7, 8, 9, 10)
            )
    mismatches = []
    at_event = []
    observations = {}
    covered = set()
    total = 0
    for key, stream in groupby(transactions(tape, day), lambda t: t.time // MINUTE * MINUTE):
        trades = list(stream)
        total += len(trades)
        require(key in bars, "transaction outside archived bars")
        covered.add(key)
        if start <= key <= stop:
            at_event.extend(t for t in trades if t.time <= stop)
            observations[str((key - start) // MINUTE)] = {
                "n": len(trades),
                "different": differences(bars[key], trades),
            }
            continue
        bad = differences(bars[key], trades)
        if bad:
            mismatches.append(
                {
                    "minute": (key - day) // MINUTE,
                    "reported": bars[key][6],
                    "observed": len(trades),
                    "fields": bad,
                    "subset": subset(bars[key], trades),
                }
            )
    require(covered == set(bars), "unmatched or empty minute in trade check")
    return {
        "trades": total,
        "reported": sum(b[6] for b in bars.values()),
        "scheduled": 1440,
        "observed": len(bars),
        "ordinary": observations,
        "inclusive": {"n": len(at_event), "different": differences(bars[start], at_event)},
        "overrun_trades": sum(t.time >= start + MINUTE for t in at_event),
        "controls": len(bars) - len(observations),
        "mismatches": mismatches,
        "different": dict(Counter(k for row in mismatches for k in row["fields"])),
    }


def check_days(cache: Path, monthly_pins: dict):
    result = {}
    pins = trade_pins()
    with localcontext(Context(prec=50)) as ctx:
        ctx.traps[Inexact] = True
        for name, tape in DAILY.items():
            require(
                digest(cache / name) == monthly_pins[name] and digest(cache / tape) == pins[tape],
                "changed input",
            )
            result[tape] = reconcile(cache / name, cache / tape)
    return result
