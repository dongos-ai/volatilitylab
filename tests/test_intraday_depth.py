"""Hand-calculated examples for the depth timing and selection rules."""

from copy import deepcopy

import numpy as np
import pytest

from src.intraday import encode
from src.intraday.depth import events, match
from src.intraday.depth_report import report, verify_report
from src.intraday.depth_sources import inputs, pins
from src.intraday.sources import manifest
from src.intraday.tape_feed import Quotes, Trades


def _trades():
    return Trades(np.full(1440, 100.0), np.full(1440, 10.0), np.full(1440, 2.0), {})


def _quotes():
    levels = np.tile([10.0, 2.0, 20.0, 1.0], (1441, 1))
    return Quotes(levels, np.full(1441, 2_000_000.0), np.zeros(1440), {})


def test_different_calendar_and_kraken_ticker_change():
    reserved = list(inputs())
    assert len(reserved) == 64 and len(pins()) == 128
    assert set(pins()).isdisjoint(manifest("ticks"))
    assert {d.date[5:7] for d, _ in reserved} == {"02", "05", "08", "11"}
    assert reserved[-10][0].symbol == "XBT/USD"
    assert reserved[-6][0].symbol == "BTC/USD"


def test_cutoff_has_trailing_scale_and_never_uses_the_future():
    t = _trades()
    t.close[60] = 110
    t.close[61] = 100
    t.close[1434:] = [90, 100, 110, 120, 130, 100]
    shots = events(t)
    np.testing.assert_allclose(shots[0], [61, -1, 0.6 / (1 + 1 / np.sqrt(60))])
    np.testing.assert_allclose(shots[-1], [1434, -1, 0.6])
    t.close[62:] = np.nan
    t.value[62:] = 1e20
    np.testing.assert_allclose(events(t), shots[:1])
    t.close[0] = np.nan
    assert not len(events(t))


def test_complete_history_pressure_zero_and_isolated_flat_minute():
    t = _trades()
    assert not len(events(t))
    t.close[61:] = 110
    np.testing.assert_array_equal(events(t), [[61, 1, 0]])
    t.buy[61] = 9
    np.testing.assert_allclose(events(t), [[61, 1, 0.8]])
    t.close[35] = np.nan
    assert not len(events(t))


def _example():
    index = np.arange(16) * 20 + 100
    sign = np.tile([1, -1], 8)
    p = np.repeat(np.arange(8), 2) / 10
    book = _quotes()
    # Thin ask on up-moves, thin bid on down-moves. Invert the picture at the placebo boundary.
    book.level[index, 3] = np.exp(-sign * p)
    book.level[index - 5, 3] = np.exp(sign * p)
    return np.column_stack((index, sign, p)), book


def test_equal_signed_effects_for_opposite_moves_and_no_future_book_selection():
    moves, book = _example()
    full = match(moves, book)
    assert (
        full["primary"]["up"] == full["primary"]["down"] == {"n": 8, "reason": None, "now": -1.0, "lag": 1.0}
    )
    assert full["primary"] == full["disjoint"] == full["post"]
    # An update at the boundary is ineligible. One microsecond past the cap is stale.
    book.age[101] += 1
    book.age[126] = 0
    subset = match(moves, book)
    assert subset["primary"] == full["primary"]
    assert subset["post"]["up"]["n"] == subset["post"]["down"]["n"] == 7
    assert subset["post"]["up"]["reason"] == "few"
    book.level[95] = np.nan
    assert match(moves, book)["primary"]["up"]["n"] == 7


def test_zero_variation_and_disjoint_before_sign_and_quote_selection():
    moves, book = _example()
    moves[:, 2] = 0
    assert match(moves, book)["primary"]["down"]["reason"] == "constant_pressure"
    # Sufficient pressure variation, but no placebo variation.
    moves, book = _example()
    book.level[moves[:, 0].astype(int) - 5, 3] = 1.0
    assert match(moves, book)["primary"]["down"]["reason"] == "constant_lag"
    moves = np.array([[70, -1, 0.4], [75, 1, 0.1], [76, -1, 0.9]])
    book.level[70] = np.nan
    chosen = match(moves, book)
    assert chosen["spaced"] == 2 and chosen["spaced_immediate"] == 1
    assert chosen["disjoint"]["up"]["n"] == 0
    assert chosen["disjoint"]["down"]["n"] == 1


def _rows():
    counts = match(*_example())
    return [
        {
            "venue": day.venue,
            "asset": day.asset,
            "date": day.date,
            "trades": 1440,
            "quotes": 2000,
            "empty_minutes": 0,
            **deepcopy(counts),
        }
        for day, _ in inputs()
    ]


def _omit(row):
    for mode in ("primary", "post", "disjoint"):
        row[mode]["up"].update(reason="constant_lag", lag=None, now=None)


def test_means_weight_sides_then_assets_then_dates_and_pair_before_subtraction():
    rows = _rows()
    _omit(rows[0])  # First Binance date now has only ETH.
    for mode in ("primary", "post", "disjoint"):
        rows[1][mode]["up"]["now"] = 1.0
    packet = report(rows)
    verify_report(packet)
    result = packet["venues"]["binance"]["primary"]
    assert result["mean"]["now"] == -15 / 16
    assert result["by_asset"]["BTC"]["dates"] == 15
    assert result["by_side"]["up"]["mean"]["now"] == -14 / 16
    assert result["omit_range"]["now"] == pytest.approx([-1, -14 / 15])
    paired = packet["binance_minus_kraken"]["primary"]["difference"]
    assert paired["sessions"] == 31 and paired["mean"]["now"] == 1 / 16
    assert packet["decision"] == "passed"


def test_negative_now_can_still_fail_timing_and_support_takes_priority():
    rows = _rows()
    for row in rows:
        for mode in ("primary", "post", "disjoint"):
            for side in ("up", "down"):
                row[mode][side].update(now=-0.4, lag=-0.5)
    packet = report(rows)
    verify_report(packet)
    assert packet["decision"] == "failed"
    for row in rows:
        if row["venue"] == "kraken" and row["asset"] == "ETH":
            _omit(row)
    packet = report(rows)
    verify_report(packet)
    assert packet["decision"] == "insufficient"
    assert packet["venues"]["kraken"]["primary"]["dates"] == 16
    for row in rows:
        _omit(row)
    packet = report(rows)
    verify_report(packet)
    assert packet["binance_minus_kraken"]["primary"]["difference"]["mean"] is None


def test_mutated_support_recomputed_totals_and_cli(tmp_path):
    from scripts.depth import main

    data = report(_rows())
    path = tmp_path / "fixture.json"
    path.write_bytes(encode(data))
    assert main(["verify", "--reference", str(path)]) == 0
    with pytest.raises(FileExistsError):
        main(["replay", "--out", str(path)])
    with pytest.raises(SystemExit):
        main(["verify", "--download"])
    for field in ("decision", "source_sha256", "code_sha256", "totals", "plan_sha256"):
        with pytest.raises(ValueError):
            verify_report({**data, field: "incorrect"})
    for key, value in [("n", 11), ("now", 1.3), ("lag", None), ("n", True), ("reason", "few")]:
        rows = _rows()
        rows[0]["post"]["up"][key] = value
        with pytest.raises(ValueError):
            verify_report(report(rows))
    with pytest.raises(ValueError):
        verify_report(report(_rows()[1:]))
