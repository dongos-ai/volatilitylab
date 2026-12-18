"""Adversarial checks for receiver-time trade and quote reduction."""

from __future__ import annotations

import gzip

import numpy as np
import pandas as pd
import pytest

from src.intraday.tape_feed import MINUTE_US, read_quotes, read_trades, sessions

DAY = next(sessions())
T = DAY.start_us
M = MINUTE_US
QHEADER = "exchange,symbol,timestamp,local_timestamp,ask_amount,ask_price,bid_price,bid_amount\n"
THEADER = "exchange,symbol,timestamp,local_timestamp,id,side,price,amount\n"


def archive(path, header, lines):
    with gzip.open(path, "wt") as f:
        f.write(header)
        for elapsed, data in lines:
            f.write(f"binance,BTCUSDT,{T + elapsed - 100},{T + elapsed},{data}\n")
    return path


def test_manifest_and_session_clock():
    days = list(sessions())
    assert len(set(days)) == 64
    assert T == 1672531200000000
    assert DAY.trades == "binance_trades_2023_01_01_BTCUSDT.csv.gz"
    assert DAY.quotes == "binance_quotes_2023_01_01_BTCUSDT.csv.gz"
    assert days[-2].symbol == "BTC/USD"
    assert days[-2].asset == "BTC"
    assert all(d.symbol == "XBT/USD" for d in days[:-4] if d.asset == "BTC" and d.venue == "kraken")


def test_trades_use_taker_side_and_strict_half_open_minutes(tmp_path):
    records = [(0, "1,buy,103,3"), (M - 1, "2,sell,101,5"), (M - 1, "3,buy,100,2"), (M, "4,sell,111,4")]
    tape = read_trades(archive(tmp_path / "test.csv.gz", THEADER, records), DAY, block_size=240)
    assert tape.counts["trades"] == 4
    assert tape.counts["trade_ties"] == 1
    np.testing.assert_array_equal(tape.close[:2], [100, 111])
    assert np.isnan(tape.close[2:]).all()
    np.testing.assert_array_equal(tape.value[:3], [1014, 444, 0])
    np.testing.assert_array_equal(tape.buy[:3], [509, 0, 0])


@pytest.mark.parametrize(
    "bad", ["1,buy,-1,2", "1,buy,120,inf", "1,buy,120,-3", "1,unknown,120,4", "1,buy,nan,2"]
)
def test_reject_bad_trades(tmp_path, bad):
    with pytest.raises(ValueError):
        read_trades(archive(tmp_path / "test.csv.gz", THEADER, [(0, bad)]), DAY)


@pytest.mark.parametrize("elapsed", [[1, 0], [-1], [1440 * M]])
def test_reject_cross_day_and_reversed_times(tmp_path, elapsed):
    with pytest.raises(ValueError):
        read_quotes(archive(tmp_path / "test.csv.gz", QHEADER, [(t, "1,11,10,2") for t in elapsed]), DAY)


def test_schema_and_market_are_checked(tmp_path):
    path = archive(tmp_path / "test.csv.gz", QHEADER, [(M, "1,11,10,2")])
    with pytest.raises(ValueError):
        read_trades(path, DAY)
    with pytest.raises(ValueError):
        read_quotes(path, list(sessions())[1])


def test_invalid_quote_supersedes_previous_state_and_boundaries_are_strict(tmp_path):
    rows = [
        (M - 1, "1,11,10,2"),
        (M - 1, "1,11,10,3"),
        (M, "1,19,12,8"),
        (2 * M - 11, "1,9,10,3"),
        (3 * M - 5, "2,10,10,3"),
        (4 * M - 2, ",11,10,3"),
        (5 * M - 6, "2,11,10,-2"),
        (6 * M - 2, "2,11,10,1"),
    ]
    book = read_quotes(archive(tmp_path / "test.csv.gz", QHEADER, rows), DAY, block_size=240)
    assert book.counts["quotes"] == len(rows)
    assert book.counts["crossed"] == 1
    assert book.counts["locked"] == 1
    assert book.counts["malformed"] == 2
    assert book.counts["quote_ties"] == 1
    assert np.isinf(book.age[0])
    assert book.age[1] == 1
    np.testing.assert_array_equal(book.level[1], [10, 3, 11, 1])
    assert np.isnan(book.level[2:6]).all()
    assert book.age[6] == 2
    assert book.age[7] == M + 2
    assert np.isnan(book.ofi[4:6]).all()


def test_all_six_order_flow_branches_including_depletion(tmp_path):
    # First update is not a transition. Then bid falls, ask rises,
    # both sizes change at a tie, and both price levels improve.
    rows = [
        (0, "800,150.10,150,900"),
        (M, "800,150.10,149.90,10"),
        (2 * M, "5,150.20,149.90,10"),
        (3 * M, "6,150.20,149.90,8"),
        (4 * M, "10,150.10,150,11"),
    ]
    path = archive(tmp_path / "test.csv.gz", QHEADER, rows)
    book = read_quotes(path, DAY, block_size=222)
    assert np.isnan(book.ofi[0])
    np.testing.assert_array_equal(book.ofi[1:5], [-900, 800, -3, 1])
    assert np.isnan(book.ofi[5:]).all()


def test_chunk_sizes_and_previous_quote_match_independent_scalar_lookup(tmp_path):
    rng = np.random.default_rng(109)
    times = np.sort(rng.integers(0, 1440 * M, 1901))
    data = [(int(t), f"{i + 1},11,10,{i + 2}") for i, t in enumerate(times)]
    path = archive(tmp_path / "test.csv.gz", QHEADER, data)
    a, b = (read_quotes(path, DAY, block_size=block) for block in (701, 2**20))
    for x, y in ((a.level, b.level), (a.age, b.age), (a.ofi, b.ofi)):
        np.testing.assert_array_equal(x, y)
    assert a.counts == b.counts
    loc = pd.merge_asof(
        pd.DataFrame({"time": np.arange(1441) * M}),
        pd.DataFrame({"time": times, "index": np.arange(len(times))}),
        direction="backward",
        allow_exact_matches=False,
    )
    np.testing.assert_array_equal(a.level[:, 3], loc["index"] + 1)
