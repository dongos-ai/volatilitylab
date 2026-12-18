"""An alternate streaming parser, clock join and scalar reconstruction from gzipped rows."""

import gzip
from copy import deepcopy

import numpy as np
import pytest

from src.intraday import STUDY
from src.intraday.tape import analyse, load_report
from src.intraday.tape_audit import audit, compare_day, reconcile
from src.intraday.tape_feed import read_quotes, read_trades, sessions


def fixture(tmp_path):
    day = next(sessions())
    trade_path, quote_path = tmp_path / day.trades, tmp_path / day.quotes
    rng = np.random.default_rng(1213)
    with gzip.open(trade_path, "wt") as trades, gzip.open(quote_path, "wt") as quotes:
        trades.write("exchange,symbol,timestamp,local_timestamp,id,side,price,amount\n")
        quotes.write("exchange,symbol,timestamp,local_timestamp,ask_amount,ask_price,bid_price,bid_amount\n")
        price = 10_000
        for i in range(500):
            t = day.start_us + i * 60_000_000
            price += int(rng.normal(0, 20))
            for j, side in enumerate(["buy", "sell"]):
                prefix = f"binance,BTCUSDT,{t - 55},{t}"
                trades.write(f"{prefix},{2 * i + j},{side},{price + j},{rng.integers(1, 20)}\n")
            for offset in [0, 59_000_000, 59_900_000, 59_900_000]:
                if offset > 59_000_000 and i % 6 == 0:
                    continue
                width = -1 if i % 77 == 0 else rng.integers(1, 4)
                bid_size = "" if i % 43 == 0 else rng.integers(1, 4)
                quotes.write(f"binance,BTCUSDT,{t},{t + offset},{i + 1},{price + width},{price},{bid_size}\n")
    result = analyse(day, read_trades(trade_path, day), read_quotes(quote_path, day))
    return result, trade_path, quote_path


def test_reproduction_from_source_including_chunk_ties_invalid_and_stale(tmp_path):
    row, trades, quotes = fixture(tmp_path)
    assert row["primary"]["n"] > row["fresh"]["n"] >= 8
    assert row["audit"]["crossed"] > 0
    assert row["audit"]["malformed"] > 0
    for n in (109, 8192):
        compare_day(row, trades, quotes, chunk_rows=n)
    for section, key in [
        ("audit", "trade_ties"),
        ("primary", "rho_depth"),
        ("fresh", "trade_undo"),
        ("relaxed", "ofi_agree"),
        ("disjoint", "depth_after_delta_pct"),
    ]:
        broken = deepcopy(row)
        broken[section][key] += 0.1
        with pytest.raises(ValueError, match=key):
            compare_day(broken, trades, quotes)


def test_alternative_aggregate_reconstruction_and_mutations():
    packet = load_report(STUDY / "evidence" / "tape.json")
    reconcile(packet)
    for path in (
        ("totals", "trades"),
        ("venues", "binance", "totals", "hours"),
        ("venues", "kraken", "primary", "days_spread"),
        ("venues", "binance", "disjoint", "spread_after_delta_bps"),
        ("venues", "kraken", "fresh", "rho_midpoint"),
        ("venues", "kraken", "relaxed", "ofi_n"),
        ("paired", "rho_depth", "delta"),
        ("paired", "rho_reversal", "omit_range", 0),
        ("paired", "rho_spread", "dates"),
    ):
        broken = deepcopy(packet)
        section = broken
        for key in path[:-1]:
            section = section[key]
        section[path[-1]] += 1
        with pytest.raises(ValueError, match="aggregate mismatch"):
            reconcile(broken)


def test_duplicate_asset_day_cannot_satisfy_raw_source_coverage(tmp_path):
    packet = load_report(STUDY / "evidence" / "tape.json")
    packet["days"][0] = packet["days"][1]
    with pytest.raises(ValueError, match="each source exactly once"):
        audit(tmp_path, packet)
