"""Independent event calculations and invariants on the public tape report."""

from __future__ import annotations

import itertools
import math
from copy import deepcopy

import numpy as np
import pytest
from scipy.stats import spearmanr

from src.intraday.tape import (
    analyse,
    measure,
    paired,
    replay_day,
    report,
    shocks,
    verify_report,
)
from src.intraday.tape_feed import Quotes, Trades, sessions


def inputs():
    rng = np.random.default_rng(11)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.0005, 1440)))
    size = rng.uniform(20.0, 100.0, 1440)
    trades = Trades(
        close, size, size * rng.uniform(size=1440), {"trades": 2790, "trade_ties": 3, "empty_minutes": 0}
    )
    mid = np.r_[100.0, close] * np.exp(rng.normal(0, 0.00004, 1441))
    w = rng.uniform(0.0001, 0.003, 1441)
    levels = np.column_stack([mid - w, 1 + rng.random(1441), mid + w, 2 + rng.random(1441)])
    levels[0] = np.nan
    age = np.r_[np.inf, rng.integers(20_000, 390_000, 1440)]
    flow = rng.normal(size=1440)
    book = Quotes(
        levels, age, flow, {"quotes": 1802, "quote_ties": 1, "malformed": 0, "locked": 0, "crossed": 0}
    )
    return trades, book


def literal(t):
    """Recreate the shock pressure and clipping rule without the feature module."""
    out = []
    for hour in range(1, 24):
        base = hour * 60
        close = t.close[base - 1 : base + 60]
        if not np.isfinite(close).all():
            continue
        r = [math.log(q / p) for p, q in itertools.pairwise(close)]
        v = math.fsum(x * x for x in r)
        avg = math.fsum(t.value[base : base + 60]) / 60
        for i in range(55):
            if r[i] ** 2 <= 4 * v / 60:
                continue
            k = base + i
            align = max(0, math.copysign(1, r[i]) * (2 * t.buy[k] / t.value[k] - 1))
            p = align * abs(r[i]) / (abs(r[i]) + math.sqrt(v / 60) * t.value[k] / avg)
            a = max(0, min(1, -math.fsum(r[i + 1 : i + 6]) / r[i]))
            out.append([k, r[i], p, a])
    return np.array(out)


def test_event_features_match_literal_formulas_and_no_empty_minutes_or_hours():
    t, _ = inputs()
    t.close[60 * 4 + 59] = np.nan
    measured, hours = shocks(t)
    assert hours == 21
    np.testing.assert_allclose(measured, literal(t), rtol=1e-12, atol=1e-14)
    assert not np.isin(measured[:, 0] // 60, [0, 4, 5]).any()
    assert (measured[:, 0] % 60 < 55).all()
    assert 0 <= measured[:, 2:].min() <= measured[:, 2:].max() <= 1


def test_tied_ranks_and_book_side_across_the_full_event_window():
    t, b = inputs()
    event = literal(t)
    measured = measure(event, b, "primary")
    index = event[:, 0].astype(int)
    up = event[:, 1] > 0
    pre, post, later = (b.level[index + k] for k in (0, 1, 6))

    def depth(m):
        return np.where(up, m[:, 2] * m[:, 3], m[:, 0] * m[:, 1])

    def spread(m):
        return 20000 * (m[:, 2] - m[:, 0]) / (m[:, 2] + m[:, 0])

    assert measured["n"] == len(event)
    assert measured["depth_quote"] == pytest.approx(np.median(depth(pre)))
    assert measured["rho_depth"] == pytest.approx(spearmanr(event[:, 2], depth(pre)).statistic)
    assert measured["rho_spread"] == pytest.approx(
        spearmanr(event[:, 2], np.round(pre[:, 2] - pre[:, 0], 8)).statistic
    )
    assert measured["rho_reversal"] == pytest.approx(spearmanr(event[:, 2], event[:, 3]).statistic)
    assert measured["spread_after_delta_bps"] == pytest.approx(np.median(spread(later) - spread(pre)))
    assert measured["depth_shock_delta_pct"] == pytest.approx(np.median(100 * (depth(post) / depth(pre) - 1)))
    rev = np.clip(-np.log((later[:, 0] + later[:, 2]) / (post[:, 0] + post[:, 2])) / event[:, 1], 0, 1)
    assert measured["rho_midpoint"] == pytest.approx(spearmanr(event[:, 2], rev).statistic)
    assert measured["ofi_n"] == len(event)
    assert measured["ofi_agree"] == int((b.ofi[index] * event[:, 1] > 0).sum())


def test_flat_tick_width_has_no_rank_signal_and_thin_days_are_not_zero():
    _, b = inputs()
    event = np.array([[i * 10, 0.1, 0.01 * i, 0.2] for i in range(1, 11)])
    b.level[:, 2] = b.level[:, 0] + 0.01
    assert measure(event, b, "primary")["rho_spread"] is None
    assert measure(event[:7], b, "primary")["rho_depth"] is None
    assert measure(event[:0], b, "primary")["spread_bps"] is None


def test_staleness_and_nonoverlap_are_chosen_before_quotation_quality():
    _, b = inputs()
    event = np.array([[i, 0.3, 0.2, 0.1] for i in (60, 62, 66, 72, 78)])
    b.age[60] = 3e6
    b.age[73] = 2e6
    b.age[84] = 1e7 + 1
    assert measure(event, b, "fresh")["n"] == 2
    assert measure(event, b, "primary")["n"] == 3
    assert measure(event, b, "relaxed")["n"] == 4
    # 62 is too close to 60, even though that first event is stale.
    assert measure(event, b, "disjoint")["n"] == 2


def test_paired_contrast_restricts_to_the_same_asset_day_then_averages_dates():
    rows = []
    for venue, values in [("binance", [0.7, 0.6, -0.4, None]), ("kraken", [0.2, 0.1, -0.6, 0.2])]:
        for i, v in enumerate(values):
            rows.append(
                {"venue": venue, "date": str(i // 2), "asset": str(i % 2), "primary": {"rho_depth": v}}
            )
    result = paired(rows, "rho_depth")
    assert result["pairs"] == 3 and result["dates"] == 2
    assert result["delta"] == pytest.approx(0.35)
    assert result["omit_range"] == pytest.approx([0.2, 0.5])


def test_every_summary_requires_full_reconciliation():
    t, b = inputs()
    row = analyse(next(sessions()), t, b)
    rows = [{**row, "venue": s.venue, "asset": s.asset, "date": s.date} for s in sessions()]
    result = report(rows)
    verify_report(result)
    assert result["totals"]["trades"] == 64 * 2790
    assert result["venues"]["kraken"]["primary"]["sessions"] == 32
    for case in ("day", "count", "invalid", "summary", "nan", "source", "extra", "asset"):
        broken = deepcopy(result)
        first = broken["days"][0]
        if case == "day":
            broken["days"].pop()
        if case == "count":
            first["audit"]["stale"] += 1
        if case == "invalid":
            first["primary"]["rho_spread"] = 1.2
        if case == "summary":
            broken["totals"]["matched"] -= 1
        if case == "nan":
            first["relaxed"]["rho_depth"] = math.nan
        if case == "source":
            broken["ticks_sha256"] = "f" * 64
        if case == "extra":
            first["raw"] = [123]
        if case == "asset":
            first["asset"] = "DOGE"
        with pytest.raises(ValueError):
            verify_report(broken)


def test_raw_hash_checked_before_parsing(tmp_path):
    d = next(sessions())
    (tmp_path / d.quotes).write_bytes(b"spoiled")
    (tmp_path / d.trades).write_bytes(b"spoiled")
    with pytest.raises(ValueError, match="digest"):
        replay_day(d, tmp_path)


@pytest.mark.parametrize("final,interim,expected", [(110, 107, 0), (100, 108, 1)])
def test_exact_price_recovery_preserves_zero_and_one_rank_ties(final, interim, expected):
    t, _ = inputs()
    t.close[:] = 100
    t.close[60:65] = [110, 107, interim, 110, 110]
    t.close[65:] = final
    event, _ = shocks(t)
    assert event[0, 0] == 60
    assert event[0, 3] == expected


def test_cli_offline_check_uses_one_canonical_record_and_requires_opt_in_to_download(tmp_path):
    from scripts.tape import main
    from src.intraday import encode

    t, b = inputs()
    row = analyse(next(sessions()), t, b)
    result = report([{**row, "venue": s.venue, "asset": s.asset, "date": s.date} for s in sessions()])
    path = tmp_path / "evidence.json"
    path.write_bytes(encode(result))
    assert main(["verify", "--reference", str(path)]) == 0
    with pytest.raises(SystemExit):
        main(["verify", "--download"])
    with pytest.raises(FileExistsError):
        main(["replay", "--cache", str(tmp_path), "--out", str(path)])
    path.write_bytes(b'{"format":1,' + encode(result)[1:])
    with pytest.raises(ValueError, match="canonical"):
        main(["verify", "--reference", str(path)])


def test_raw_comparison_distinguishes_floating_roundoff_from_a_different_observation():
    from src.intraday.tape import compare_reports

    t, b = inputs()
    row = analyse(next(sessions()), t, b)
    result = report([{**row, "venue": s.venue, "asset": s.asset, "date": s.date} for s in sessions()])
    altered = deepcopy(result["days"])
    altered[0]["disjoint"]["rho_depth"] += 1e-10
    compare_reports(result, report(altered))
    altered[0]["disjoint"]["rho_depth"] += 1e-5
    with pytest.raises(ValueError, match="rho_depth"):
        compare_reports(result, report(altered))
    altered = deepcopy(result["days"])
    altered[0]["disjoint"]["ofi_agree"] -= 1
    with pytest.raises(ValueError, match="ofi_agree"):
        compare_reports(result, report(altered))
    bad = report(result["days"])
    bad["age_us"]["primary"] += 1
    with pytest.raises(ValueError):
        verify_report(bad)


def test_recomputed_totals_cannot_hide_impossible_selection_or_incomplete_coverage():
    t, b = inputs()
    row = analyse(next(sessions()), t, b)
    data = [{**row, "venue": s.venue, "asset": s.asset, "date": s.date} for s in sessions()]
    for group, key, difference in [
        ("fresh", "rho_spread", 0.001),  # same set as primary
        ("audit", "hours", -1),  # no empty trade minutes
        ("disjoint", "ofi_agree", row["primary"]["ofi_agree"]),  # exceeds parent
    ]:
        broken = deepcopy(data)
        broken[0][group][key] += difference
        with pytest.raises(ValueError):
            verify_report(report(broken))


def test_one_trade_carries_no_usable_hour_and_no_correlation():
    t, b = inputs()
    t.close[1:] = np.nan
    t.counts.update(trades=1, trade_ties=0, empty_minutes=1439)
    row = analyse(next(sessions()), t, b)
    result = report([{**row, "venue": s.venue, "asset": s.asset, "date": s.date} for s in sessions()])
    verify_report(result)
    assert result["totals"]["hours"] == 0
    assert result["paired"]["rho_depth"] == {"pairs": 0, "dates": 0, "delta": None, "omit_range": None}
    assert result["venues"]["kraken"]["primary"]["rho_reversal"] is None
