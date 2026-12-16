"""Independent inventory, timing and paired size checks on small books."""

import gzip

import numpy as np
import pandas as pd
import pytest

from scripts import quotes as cli
from src.intraday import MODELS, PLAN, encode, quotes_sources
from src.intraday.economics import _schedule
from src.intraday.features import HOUR
from src.intraday.quotes import (
    CAPITAL,
    Position,
    observe,
    position,
    size,
    status,
    summarize,
)
from src.intraday.quotes_audit import verify
from src.intraday.quotes_sources import inputs, pins
from src.intraday.tape_feed import MINUTE_US, Quotes, read_quotes


def book(initial=(98, 100, 100, 100), later=(198, 100, 200, 100), age=(1, 1)):
    return Quotes(np.array([initial, later], float), np.array(age, float), np.array([]), {})


def solve(pos, bid, ask, c):
    """Carry cash and units to the quote. Bisect feasible trades until the weight agrees."""
    mid = (bid + ask) / 2
    shares, cash = pos.weight / pos.price, 1 - pos.weight
    multiplier = c / (cash + shares * mid)
    shares, cash = shares * multiplier, cash * multiplier
    low, high = -shares, cash / ask
    for _ in range(72):
        q = (low + high) / 2
        risky = (shares + q) * mid
        after = cash - q * (ask if q > 0 else bid)
        if risky < pos.target * (risky + after):
            low = q
        else:
            high = q
    return (low + high) / 2


@pytest.mark.parametrize("capital", CAPITAL)
def test_size_against_independent_cash_and_unit_bisection(capital):
    rng = np.random.default_rng(384)
    for _ in range(100):
        px = 10.0 ** rng.uniform(-1, 5)
        bid, ask = sorted(px * rng.uniform(0.8, 1.2, 2))
        old, target = [float(rng.choice([0, 1, rng.random()])) for _ in range(2)]
        pos = Position(px, old, target)
        actual = size(pos, bid, ask, capital)
        expected = solve(pos, bid, ask, capital)
        assert abs(actual - expected) * ask < capital * 1e-12
    assert size(Position(1, 0, 1e-12), 98, 100, capital) == 0
    assert size(Position(1, 0, 1.01e-12), 98, 100, capital) > 0


def test_previous_tradable_mark_and_forecast_do_not_see_open_or_later_signal():
    grid = pd.date_range("2023-03-01", periods=5, freq="h", tz="UTC")
    bars = pd.DataFrame({"open": [90.0, 500.0, 777.0, 100.0, 95.0], "trades": [1, 0, 1, 1, 1]}, index=grid)
    signals = (PLAN["target_vol"] / np.array([0.2, 0.4, 0.8, 0.6])) ** 2
    forecasts = pd.DataFrame(dict.fromkeys(MODELS, signals), index=grid[:-1] - HOUR).assign(state="ordinary")

    def at_two():
        schedule = _schedule(bars, forecasts, grid[0], grid[-1])
        return position(schedule, forecasts, grid[2])

    before = at_two()
    assert before.price == 90 and before.weight == pytest.approx(0.2) and before.target == pytest.approx(0.8)
    forecasts.loc[grid[2], list(MODELS)] = 100
    bars.loc[grid[2], "open"] = 9000.0
    assert at_two() == before
    bars.drop(index=grid[2], inplace=True)
    assert at_two() == before
    forecasts.loc[grid[1], list(MODELS)] = np.nan
    assert at_two().missing_signal and at_two().target == 0


def test_strict_clock_at_both_cutoffs_and_invalid_tied_quote(tmp_path):
    day, _ = next(inputs())
    at = day.start_us + 60 * MINUTE_US
    path = tmp_path / day.quotes
    with gzip.open(path, "wt") as stream:
        stream.write("exchange,symbol,timestamp,local_timestamp,ask_amount,ask_price,bid_price,bid_amount\n")
        for timestamp, ask in [
            (at - 2_000_000, 100),
            (at, 101),
            (at + MINUTE_US - 1, 102),
            (at + MINUTE_US - 1, 98),
            (at + MINUTE_US, 104),
        ]:
            stream.write(f"binance,{day.symbol},{timestamp},{timestamp},100,{ask},98,1\n")
    feed = read_quotes(path, day, block_size=200)
    r = observe(Position(1, 0, 1), feed, 60, None)
    assert r.fit == (True, False, False)
    assert r.delayed == "invalid" and r.delayed_fit == ()
    assert feed.counts["quote_ties"] == 1 and status(feed, 59) == "missing"


def test_paired_transitions_keep_original_quantity_even_if_delayed_price_doubles():
    rows = []
    for earlier, later in ((100, 100), (100, 99), (99, 100), (99, 99)):
        feed = book((98, 1, 100, earlier), (198, 1, 200, later))
        r = observe(Position(1, 0, 1), feed, 0, 95)
        assert r.fit[0] == (earlier == 100) and r.delayed_fit[0] == (later == 100)
        assert r.opening_bp == pytest.approx(5 / 95 * 10_000)
        assert r.delayed_bp == pytest.approx(101 / 99 * 10_000)
        rows.append(r)
    rows.append(observe(Position(1, 0, 1), book(age=(1, 2_000_001)), 0, None))
    rows.append(observe(Position(1, 0, 1), book(age=(np.inf, 1)), 0, None))
    rows.append(observe(Position(1, 1, 1), book(), 0, None))
    g = summarize(rows)
    assert (g["hours"], g["requests"], g["paired"], g["no_change"]) == (7, 5, 4, 1)
    assert g["requested_delay"]["stale"] == g["decision"]["missing"] == 1
    fit = g["capital"]["10000"]
    assert all(fit[k] == 1 for k in ("both", "neither", "lost", "gained"))
    assert fit["rate"] == 3 / 5 and fit["paired_rate"] == fit["delayed_rate"] == 0.5
    assert g["prices_bp"]["opening"]["n"] == 4 and g["prices_bp"]["decision"]["n"] == 5
    assert g["capital"]["1000000"]["fit"] == 0


def test_sell_uses_bid_and_signs_adverse_price_positive():
    feed = book((99, 100, 101, 1), (102, 100, 104, 1))
    r = observe(Position(150, 1, 0), feed, 0, 100)
    assert r.direction == -1 and r.fit[0] and r.delayed_fit[0]
    assert (r.decision_bp, r.delayed_bp, r.opening_bp) == (100, -200, 100)
    assert observe(Position(150, 1, 0), feed, 0, 98).opening_bp < 0
    with pytest.raises(ValueError):
        observe(Position(1, 1, 0), book(age=(0, 1)), 0, None)


def test_public_partition_and_empty_denominators():
    assert len(pins()) == 60
    group = verify()["periods"]["all"]["total"]
    assert (group["hours"], group["requests"], group["paired"]) == (1380, 1283, 1273)
    empty = summarize([observe(Position(1, 0, 0), book(), 0, None)])
    assert empty["capital"]["10000"]["rate"] is None and empty["prices_bp"]["opening"]["mean"] is None


def test_replay_only_downloads_by_explicit_request(tmp_path, monkeypatch):
    downloads = []
    monkeypatch.setattr(cli, "fetch", lambda where, workers: downloads.append((where, workers)))
    monkeypatch.setattr(cli, "replay", lambda *args: verify())
    options = ["replay", "--cache", "unused", "--panel", "unused", "--quotes", str(tmp_path), "--check"]
    cli.main(options)
    assert not downloads
    cli.main([*options, "--download", "--workers", "3"])
    assert downloads == [(tmp_path.resolve(), 3)]
    with pytest.raises(ValueError):
        quotes_sources.fetch(tmp_path, workers=4)


def test_reject_an_altered_file_hash_even_if_sample_keys_still_match(tmp_path, monkeypatch):
    original = pins()
    original[next(iter(original))] = "0" * 64
    (tmp_path / "ticks.json").write_bytes(encode(original))
    monkeypatch.setattr(quotes_sources, "PUBLIC", tmp_path)
    with pytest.raises(ValueError):
        pins()


@pytest.mark.parametrize(
    "path",
    [
        "decision.stale",
        "paired",
        "buys",
        "capital.100000.fit",
        "capital.100000.lost",
        "capital.10000.paired_rate",
        "prices_bp.opening.n",
        "prices_bp.move.mean",
        "prices_bp.decision.mean",
        "prices_bp.delayed.adverse",
    ],
)
def test_offline_verifier_rejects_corruption(path):
    packet = verify()
    row = packet["periods"]["primary"]["markets"]["BTCUSDT"]
    *keys, final = path.split(".")
    for key in keys:
        row = row[key]
    row[final] += 1
    with pytest.raises(ValueError):
        verify(packet)
