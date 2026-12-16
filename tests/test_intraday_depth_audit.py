"""Held-out book study. Alternate raw parser, paired support and public evidence checks."""

import gzip
import json
from copy import deepcopy

import numpy as np
import pytest

from scripts.depth import main, reference
from src.intraday import depth_sources
from src.intraday.depth import events, match
from src.intraday.depth_audit import compare_day, reconcile
from src.intraday.depth_sources import FOLDER, inputs, pins
from src.intraday.tape_feed import read_quotes, read_trades


def test_independent_event_join_with_missing_or_late_quotes_and_tied_trades(tmp_path):
    day, _ = next(inputs())
    tp, qp = tmp_path / day.trades, tmp_path / day.quotes
    rng = np.random.default_rng(903)
    with gzip.open(tp, "wt") as trades, gzip.open(qp, "wt") as quotes:
        trades.write("exchange,symbol,timestamp,local_timestamp,id,side,price,amount\n")
        quotes.write("exchange,symbol,timestamp,local_timestamp,ask_amount,ask_price,bid_price,bid_amount\n")
        price = 10_000
        for minute in range(1440):
            t = day.start_us + minute * 60_000_000
            price += int(rng.normal(0, 30))
            if minute != 494:
                for side in ("buy", "sell"):
                    trades.write(
                        f"binance,BTCUSDT,{t},{t},{minute}{side},{side},{price},{rng.integers(1, 7)}\n"
                    )
            time = t + (57_000_000 if minute % 13 == 0 else 59_900_000)
            amount = "" if minute % 83 == 0 else rng.integers(1, 8)
            quotes.write(f"binance,BTCUSDT,{t},{time},{amount},{price + 1},{price},{rng.integers(1, 8)}\n")
    t, q = read_trades(tp, day), read_quotes(qp, day)
    row = {"date": day.date, "trades": 2878, "quotes": 1440, "empty_minutes": 1, **match(events(t), q)}
    assert row["primary"]["up"]["now"] is not None
    assert row["post"]["up"]["n"] < row["primary"]["up"]["n"]
    compare_day(row, tp, qp, chunk_rows=279)
    row["primary"]["up"]["now"] += 0.01
    with pytest.raises(ValueError, match="now"):
        compare_day(row, tp, qp)


def test_alternate_calendar_pairing_detects_changed_venue_or_selection_contrasts():
    packet = reference(FOLDER / "summary.json")
    reconcile(packet)
    for route in [
        ("venues", "kraken", "primary", "mean", "lag"),
        ("venues", "binance", "disjoint", "included_pairs"),
        ("venues", "kraken", "post_minus_primary", "difference", "omit_range", "now", 0),
        ("binance_minus_kraken", "primary", "difference", "mean", "contrast"),
    ]:
        target = broken = deepcopy(packet)
        for key in route[:-1]:
            target = target[key]
        target[route[-1]] += 1
        with pytest.raises(ValueError, match="aggregate mismatch"):
            reconcile(broken)


def test_manifest_cannot_substitute_or_drop_a_reserved_source(tmp_path, monkeypatch):
    saved = pins()
    monkeypatch.setattr(depth_sources, "FOLDER", tmp_path)
    path = tmp_path / "ticks.json"
    for extra in (False, True):
        broken = saved.copy()
        value = broken.pop(next(iter(saved)))
        if extra:
            broken["binance_quotes_2023_01_01_BTCUSDT.csv.gz"] = value
        path.write_text(json.dumps(broken))
        with pytest.raises(ValueError, match="file set"):
            pins()


def test_offline_check_and_replay_refuse_corrupt_inputs(tmp_path):
    assert main(["verify"]) == 0
    path = tmp_path / "packet.json"
    path.write_bytes(b'{"format":1,' + (FOLDER / "summary.json").read_bytes()[1:])
    with pytest.raises(ValueError, match="noncanonical"):
        main(["verify", "--reference", str(path)])
    day, _ = next(inputs())
    (tmp_path / day.trades).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="digest"):
        main(["replay", "--cache", str(tmp_path), "--workers", "1", "--out", str(tmp_path / "new.json")])
    assert not (tmp_path / "new.json").exists()
