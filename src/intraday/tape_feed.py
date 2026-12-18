"""Reduce Tardis spot event streams to strict prior minute snapshots in bounded memory."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .sources import key, ticks

MINUTE_US = 60_000_000
MINUTES = 24 * 60
BLOCK_SIZE = 4 << 20
_HEADER = ("exchange", "symbol", "timestamp", "local_timestamp")
_TRADE = ("id", "side", "price", "amount")
_QUOTE = ("ask_amount", "ask_price", "bid_price", "bid_amount")


@dataclass(frozen=True)
class Session:
    venue: str
    asset: str
    date: str
    symbol: str
    quotes: str
    trades: str

    @property
    def start_us(self) -> int:
        return pd.Timestamp(self.date, tz="UTC").value // 1000


def sessions():
    """Derive the venue's exact feed symbol from each pinned pair of archive names."""
    for url in ticks():
        name = key(url)
        venue, kind, y, m, d, pair = name.removesuffix(".csv.gz").split("_")
        if kind == "quotes":
            symbol = pair.replace("-", "/")
            asset = pair.removesuffix("USDT").removesuffix("-USD")
            yield Session(
                venue,
                "BTC" if asset == "XBT" else asset,
                f"{y}-{m}-{d}",
                symbol,
                name,
                name.replace("_quotes_", "_trades_"),
            )


@dataclass
class Trades:
    close: np.ndarray
    value: np.ndarray
    buy: np.ndarray
    counts: dict[str, int]


@dataclass
class Quotes:
    # At b = 0..1440, use the final raw message with local_timestamp < b minutes.
    # The four columns are bid price, bid size, ask price and ask size.
    level: np.ndarray
    age: np.ndarray
    ofi: np.ndarray
    counts: dict[str, int]


def _batches(path: Path, day: Session, fields: tuple[str, ...], block_size: int):
    import pyarrow as pa
    from pyarrow import csv

    names = _HEADER + fields
    types = {n: pa.string() for n in ("exchange", "symbol", "id", "side")}
    types.update(dict.fromkeys(("timestamp", "local_timestamp"), pa.int64()))
    options = csv.ConvertOptions(column_types={n: types.get(n, pa.float64()) for n in names})
    start = day.start_us
    prev = -1
    with csv.open_csv(
        str(path),
        read_options=csv.ReadOptions(block_size=block_size, use_threads=False),
        convert_options=options,
    ) as stream:
        if tuple(stream.schema.names) != names:
            raise ValueError("unexpected Tardis schema")
        for batch in stream:
            if not batch.num_rows:
                continue
            for field, expected in (("exchange", day.venue), ("symbol", day.symbol)):
                if batch.column(field).unique().to_pylist() != [expected]:
                    raise ValueError("mixed or incorrect exchange or symbol")
            if any(batch.column(n).null_count for n in ("timestamp", "local_timestamp")):
                raise ValueError("missing clock")
            if (batch.column("timestamp").to_numpy() <= 0).any():
                raise ValueError("invalid exchange timestamp")
            stamps = batch.column("local_timestamp").to_numpy()
            if stamps.min() < start or stamps.max() >= start + MINUTES * MINUTE_US:
                raise ValueError("unexpected arrival day")
            clock = stamps - start
            diffs = np.diff(clock, prepend=prev)
            if (diffs < 0).any():
                raise ValueError("reversed receiver clock")
            prev = clock[-1]
            minute = clock // MINUTE_US
            # A minute split across chunks is updated by the later chunk, including exact ties.
            last = np.r_[minute[1:] != minute[:-1], True]
            yield batch, clock, minute, last, int((diffs == 0).sum())
    if prev < 0:
        raise ValueError("empty event feed")


def read_trades(path: Path, day: Session, *, block_size: int = BLOCK_SIZE) -> Trades:
    """Sum quote-currency turnover in receipt order. An empty minute has no closing price."""
    import pyarrow.compute as pc

    close = np.full(MINUTES, np.nan)
    value = np.zeros(MINUTES)
    buy = np.zeros(MINUTES)
    counts = {"trades": 0, "trade_ties": 0}
    for batch, _, minute, last, ties in _batches(path, day, _TRADE, block_size):
        if not set(batch.column("side").unique().to_pylist()) <= {"buy", "sell"}:
            raise ValueError("unknown taker side")
        price = batch.column("price").to_numpy(zero_copy_only=False)
        amount = batch.column("amount").to_numpy(zero_copy_only=False)
        cash = price * amount
        if not np.isfinite(cash).all() or (price <= 0).any() or (amount <= 0).any() or (cash <= 0).any():
            raise ValueError("nonpositive or nonfinite trade")
        close[minute[last]] = price[last]
        np.add.at(value, minute, cash)
        taker = pc.equal(batch.column("side"), "buy").to_numpy(zero_copy_only=False)
        np.add.at(buy, minute[taker], cash[taker])
        counts["trades"] += batch.num_rows
        counts["trade_ties"] += ties
    if not np.isfinite(value).all():
        raise ValueError("invalid aggregate turnover")
    counts["empty_minutes"] = int(np.isnan(close).sum())
    return Trades(close, value, buy, counts)


def _contributions(book: np.ndarray, previous: np.ndarray) -> np.ndarray:
    """Net order flow at the best two prices, including depletion when a level disappears."""
    lag = np.vstack([previous, book[:-1]])
    bid, bid_size, ask, ask_size = book.T
    old_bid, old_bid_size, old_ask, old_ask_size = lag.T
    flow = (
        (bid >= old_bid) * bid_size
        - (bid <= old_bid) * old_bid_size
        - (ask <= old_ask) * ask_size
        + (ask >= old_ask) * old_ask_size
    )
    # Every invalid row has all four fields set to NaN and invalidates the next transition too.
    return flow


def read_quotes(path: Path, day: Session, *, block_size: int = BLOCK_SIZE) -> Quotes:
    """Keep invalid states until superseded, including when crossing an Arrow block boundary."""
    latest = np.full(MINUTES + 1, -1, dtype=np.int64)
    levels = np.full((MINUTES + 1, 4), np.nan)
    previous = np.full(4, np.nan)
    flow = np.zeros(MINUTES)
    observed = np.zeros(MINUTES, dtype=bool)
    counts = dict.fromkeys(("quotes", "quote_ties", "malformed", "locked", "crossed"), 0)
    for batch, clock, minute, last, ties in _batches(path, day, _QUOTE, block_size):
        q = np.column_stack(
            [
                batch.column(k).to_numpy(zero_copy_only=False)
                for k in ("bid_price", "bid_amount", "ask_price", "ask_amount")
            ]
        )
        ok = np.isfinite(q).all(axis=1) & (q > 0).all(axis=1)
        locked = ok & (q[:, 2] == q[:, 0])
        crossed = ok & (q[:, 2] < q[:, 0])
        counts["quotes"] += len(q)
        counts["quote_ties"] += ties
        counts["malformed"] += int((~ok).sum())
        counts["locked"] += int(locked.sum())
        counts["crossed"] += int(crossed.sum())
        q[~ok | locked | crossed] = np.nan
        contribution = _contributions(q, previous)
        previous = q[-1].copy()
        valid = np.isfinite(contribution)
        observed[minute[valid]] = True
        np.add.at(flow, minute[valid], contribution[valid])
        target = minute[last] + 1
        latest[target] = clock[last]
        levels[target] = q[last]
    flow[~observed] = np.nan
    boundaries = np.arange(MINUTES + 1)
    prior = np.maximum.accumulate(np.where(latest >= 0, boundaries, 0))
    stamp = latest[prior]
    age = np.where(stamp >= 0, boundaries * MINUTE_US - stamp, np.inf)
    if (age <= 0).any():
        raise ValueError("quote from the current or future minute")
    return Quotes(levels[prior], age, flow, counts)
