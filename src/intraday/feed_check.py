"""Compare two minute reconstructions against Binance's spot archive. Offline, counts only."""

from __future__ import annotations

import hashlib
import io
import re
import zipfile
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import numpy as np
import pyarrow as pa
from pyarrow import csv

from .sources import manifest

MINUTE = 60_000_000
DAY = 1440 * MINUTE
OHLC = ("open", "high", "low", "close")
PRICE = pa.decimal128(18, 8)
TICK = ("exchange", "symbol", "timestamp", "local_timestamp", "id", "side", "price", "amount")
BAR = ("start", *OHLC, "volume", "end", "quote", "count", "buy", "buy_quote", "ignore")
TAPE = re.compile(r"binance_trades_(\d{4})_(\d{2})_(\d{2})_((?:BTC|ETH)USDT)\.csv\.gz")


def checked(path, pin):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError("input checksum mismatch")
    return raw


def numbers(column):
    if column.null_count:
        raise ValueError("missing numeric field")
    if column.type == PRICE:
        # Preserve the eight decimal places exactly as integer units, without binary rounding.
        column = column.cast(pa.decimal64(18, 8)).view(pa.int64())
    return column.to_numpy()


def trades(raw, symbol, midnight):
    columns = {k: pa.int64() for k in ("timestamp", "local_timestamp", "id")}
    columns.update(price=PRICE, exchange=pa.string(), symbol=pa.string())
    opts = csv.ConvertOptions(column_types=columns, include_columns=list(columns))
    pieces = []
    with pa.CompressedInputStream(pa.BufferReader(raw), "gzip") as stream:
        if stream.read(len(",".join(TICK)) + 1) != (",".join(TICK) + "\n").encode():
            raise ValueError("unexpected tape header")
        read = csv.ReadOptions(column_names=TICK, block_size=4 << 20, use_threads=False)
        for batch in csv.open_csv(stream, read_options=read, convert_options=opts):
            for key, expected in (("exchange", "binance"), ("symbol", symbol)):
                if batch.column(key).unique().to_pylist() != [expected]:
                    raise ValueError("wrong trade venue or symbol")
            pieces.append(
                tuple(numbers(batch.column(k)) for k in ("timestamp", "local_timestamp", "id", "price"))
            )
    if not pieces:
        raise ValueError("empty tape")
    ex, rx, ids, px = (np.concatenate(v) for v in zip(*pieces, strict=True))
    if (ex <= 0).any() or (ids < 0).any() or (px <= 0).any():
        raise ValueError("bad trade field")
    ex -= midnight
    rx -= midnight
    if rx.min() < 0 or rx.max() >= DAY or (np.diff(rx) < 0).any():
        raise ValueError("tape is not an ordered receiver UTC day")
    return ex, rx, ids, px


def archive(raw, name, midnight, year):
    types = {k: pa.int64() for k in ("start", "end", "count")}
    types.update(dict.fromkeys(OHLC, PRICE))
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        if z.namelist() != [name[:-4] + ".csv"] or z.infolist()[0].file_size > 32 << 20:
            raise ValueError("unexpected minute archive")
        with z.open(z.namelist()[0]) as stream:
            rows = csv.read_csv(
                stream,
                read_options=csv.ReadOptions(column_names=BAR, use_threads=False),
                convert_options=csv.ConvertOptions(column_types=types, include_columns=list(types)),
            )
    start, end, count, *prices = (numbers(rows[k].combine_chunks()) for k in types)
    opened, high, low, closed = prices
    if ((low <= 0) | (np.minimum(opened, closed) < low) | (np.maximum(opened, closed) > high)).any():
        raise ValueError("invalid OHLC")
    factor = 1 if year >= 2025 else 1000  # native timestamp unit in microseconds
    width = MINUTE // factor
    if (start % width).any() or (np.diff(start) <= 0).any() or (count < 0).any():
        raise ValueError("invalid or repeated bar")
    minute = (start - midnight // factor) // width
    take = (minute >= 0) & (minute < 1440) & (end == start + width - 1)
    out = np.full((1440, 5), -1, np.int64)
    out[minute[take]] = np.column_stack([count, *prices])[take]
    return out


def reconstruct(clock, price, ids=None):
    """Half-open microsecond buckets. Exchange ties use trade ID, arrival ties keep file order."""
    reversed_time = (np.diff(clock) < 0).any()
    if ids is None and reversed_time:
        raise ValueError("receiver timestamps out of order")
    if ids is not None and (reversed_time or (np.diff(ids) < 0).any()):
        order = np.lexsort((ids, clock))
        clock, price = clock[order], price[order]
    # Both arrays are now ordered. Exclude, never clip, the neighbouring UTC dates.
    lo, hi = np.searchsorted(clock, [0, DAY])
    price = price[lo:hi]
    count = np.bincount(clock[lo:hi] // MINUTE, minlength=1440)
    out = np.full((1440, 5), -1, np.int64)
    out[:, 0] = count
    present = count > 0
    if present.any():
        stop = count.cumsum()[present]
        first = stop - count[present]
        out[present, 1] = price[first]
        out[present, 2] = np.maximum.reduceat(price, first)
        out[present, 3] = np.minimum.reduceat(price, first)
        out[present, 4] = price[stop - 1]
    return out


def diagnostics(ex, rx, ids, counts):
    delta = np.diff(ids)
    ordered = np.diff(np.sort(ids)) if (delta < 0).any() else delta
    bucket = ex // MINUTE
    shifts = rx // MINUTE - bucket
    # If one ID means one raw trade, cumulative bar counts imply a minute for each ID.
    # Anchor the first observed in-day ID only when the opening minute is complete.
    eligible = (delta > 0).all() and (np.diff(ex) >= 0).all() and (counts >= 0).all()
    eligible = eligible and 0 < counts[0] == (bucket == 0).sum()
    tested = disagreed = 0
    if eligible:
        i, j = np.searchsorted(ex, [0, DAY])
        implied = np.searchsorted(counts.cumsum(), ids[i:j] - ids[i], side="right")
        tested, disagreed = j - i, (implied != bucket[i:j]).sum()
    return {
        "days": 1,
        "messages": len(ids),
        "id_reversals": (delta < 0).sum(),
        "id_duplicates": (ordered == 0).sum(),
        "id_holes": (ordered > 1).sum(),
        "ids_missing": (ordered[ordered > 1] - 1).sum(),
        "days_with_holes": int((ordered > 1).any()),
        "holes_crossing_minutes": ((delta > 1) & (np.diff(bucket) != 0)).sum(),
        "rank_days": int(eligible),
        "rank_tested": tested,
        "rank_disagreements": disagreed,
        "exchange_reversals": (np.diff(ex) < 0).sum(),
        "exchange_ties": (np.diff(ex) == 0).sum(),
        "receiver_ties": (np.diff(rx) == 0).sum(),
        "exchange_before_day": (ex < 0).sum(),
        "exchange_after_day": (ex >= DAY).sum(),
        "exchange_on_boundary": (ex % MINUTE == 0).sum(),
        "receiver_on_boundary": (rx % MINUTE == 0).sum(),
        "exchange_sub_ms": (ex % 1000 != 0).sum(),
        "crossed_minute": (shifts != 0).sum(),
        "received_earlier_minute": (shifts < 0).sum(),
        "crossed_multiple": (np.abs(shifts) > 1).sum(),
    }


def compare(rebuilt, official):
    n, m = rebuilt[:, 0], official[:, 0]
    comparable = (n > 0) & (m > 0)
    same = rebuilt[:, 1:] == official[:, 1:]
    complete = comparable & same.all(axis=1)
    return dict(
        minutes=len(n),
        archive_unavailable=(m < 0).sum(),
        archive_zero=(m == 0).sum(),
        tape_empty=(n == 0).sum(),
        both_empty=((n == 0) & (m == 0)).sum(),
        empty_but_reported=((n == 0) & (m > 0)).sum(),
        trades_but_zero=((n > 0) & (m == 0)).sum(),
        messages=n.sum(),
        reported=m[m >= 0].sum(),
        count_equal=(n == m).sum(),
        count_lower=(n < m).sum(),
        count_higher=((m >= 0) & (n > m)).sum(),
        shortfall=np.maximum(m - n, 0).sum(),
        excess=np.maximum(n[m >= 0] - m[m >= 0], 0).sum(),
        price_comparable=comparable.sum(),
        ohlc_equal=complete.sum(),
        all_equal=(complete & (n == m)).sum(),
        **{k + "_equal": (comparable & same[:, j]).sum() for j, k in enumerate(OHLC)},
    )


def run(cache: Path):
    ticks, months = manifest("ticks"), manifest("minutes")
    jobs = [name for name in sorted(ticks) if TAPE.fullmatch(name)]
    if len(jobs) != 32:
        raise ValueError("expected all 32 pinned sessions")
    totals = defaultdict(Counter)
    for name in jobs:
        year, month, day, symbol = TAPE.fullmatch(name).groups()
        midnight = (date(int(year), int(month), int(day)) - date(1970, 1, 1)).days * DAY
        bar = f"{symbol}-1m-{year}-{month}.zip"
        tape_bytes, bar_bytes = checked(cache / name, ticks[name]), checked(cache / bar, months[bar])
        reference = archive(bar_bytes, bar, midnight, int(year))
        ex, rx, ids, px = trades(tape_bytes, symbol, midnight)
        totals["diagnostics"].update(diagnostics(ex, rx, ids, reference[:, 0]))
        for key, clock, tie in (("exchange", ex, ids), ("receiver", rx, None)):
            rows = reconstruct(clock, px, tie)
            for group, section in (("interior", slice(1, -1)), ("first", [0]), ("last", [-1])):
                totals[key + "_" + group].update(compare(rows[section], reference[section]))
        del ex, rx, ids, px, tape_bytes
    return {k: {m: int(v) for m, v in row.items()} for k, row in totals.items()}
