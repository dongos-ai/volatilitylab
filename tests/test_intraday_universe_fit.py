"""Endpoint selection is retrospective. It cannot alter estimation or the paired date grid."""

import numpy as np
import pandas as pd
import pytest

from scripts import audit_intraday
from src.intraday import encode
from src.intraday import universe_fit as u
from src.intraday.constraint_model import forecast
from src.intraday.features import COLUMNS, HOUR, MINUTE
from src.intraday.walk import ANCHOR, predict, scores


def candles(start, end):
    t = pd.date_range(start, end, freq="min", inclusive="left")
    rng = np.random.default_rng(43)
    quote = rng.uniform(1e3, 1e5, len(t))
    close = 100 * np.exp(rng.normal(0, 0.0005, len(t)).cumsum())
    return pd.DataFrame(
        {"close": close, "quote": quote, "buy": quote * rng.random(len(t)), "trades": 1}, index=t
    )


def hourly(start, end):
    t = pd.date_range(start, end, freq="h")
    values = np.random.default_rng(112).uniform(0.05, 0.95, (len(t), len(COLUMNS)))
    table = pd.DataFrame(values, index=t, columns=COLUMNS)
    table[["rv", "bipower"]] /= 8760
    table["rv5"] = np.nan  # No alternative-outcome requirement.
    return table.reindex(u.HOURS)


def test_market_without_minutes_keeps_every_week_and_every_date():
    day, stats = u.evaluate(pd.DataFrame())
    expected = pd.date_range("2023-01-01", "2026-11-30", tz="UTC", name="date")
    pd.testing.assert_index_equal(day.index, expected)
    assert list(day) == ["included", "har", "controls", "reversal", "rotated", "restricted"]
    assert not day.included.any() and day.iloc[:, 1:].isna().all().all()
    assert stats["included"] == stats["fitted"] == stats["minutes"] == 0
    assert stats["scheduled"] == stats["unavailable"] == 206
    assert stats["train_counts"] == [0] * 206
    assert stats["excluded"] == {"boundary": 1, "features": 1429, "fit": 0, "target": 0}
    assert stats["gaps"] == [[0, 2_584_800]]
    assert stats["first_minute"] is stats["last_minute"] is None
    assert stats["max_kkt"] is stats["max_profile_error"] is None
    assert stats["endpoint"] is False
    encode(stats)


def test_missing_last_close_invalidates_both_hours_and_gaps_keep_calendar_offsets():
    first, stop = ANCHOR - MINUTE, ANCHOR + 4 * HOUR
    missing = ANCHOR + HOUR - MINUTE
    bars = candles(first, stop).drop(missing)
    bars.attrs["quarantined"] = 1
    table, stats = u._history(bars)
    assert table.rv.dropna().index.tolist() == [ANCHOR + 3 * HOUR, stop]
    offset = (first - u.START) // MINUTE
    assert stats["gaps"] == [[0, offset], [offset + 60, offset + 61], [offset + 241, 2_584_800]]
    assert stats["minutes"] == 240 and stats["quarantined"] == 1
    assert stats["first_minute"] == first.isoformat()
    assert stats["last_minute"] == (stop - MINUTE).isoformat()


def test_late_entry_requires_2880_mature_rows_and_a_full_day_at_both_cutoffs():
    refit = pd.Timestamp("2026-11-22", tz="UTC")
    # One prior close, 168 feature hours, one embargo hour, six label hours and 2879 more starts.
    first = refit - (168 + 1 + 6 + 2879) * HOUR - MINUTE
    bars = candles(first, u.END)
    bars.loc[u.END - MINUTE, ["trades", "quote", "buy"]] = 0
    bars.loc[u.END - MINUTE, "close"] = bars.close.iloc[-2]
    day, q = u.evaluate(bars)
    assert q["train_counts"][-3:] == [2712, 2880, 3048]
    assert q["fitted"] == 2 and q["unavailable"] == 204
    assert q["endpoint"] is True and q["zero_trades"] == 1
    assert q["max_kkt"] <= 1e-8 and q["max_profile_error"] < 1e-6
    assert q["included"] == day.included.sum() == 7
    # Midnight on refit day still needs the previous week's fit.
    assert day.included.iloc[-9:].tolist() == [0] + [1] * 7 + [0]
    assert day.iloc[:, 1:].notna().all(axis=1).equals(day.included.astype(bool))
    assert day.loc[day.included == 0].iloc[:, 1:].isna().all().all()
    assert q["included"] + sum(q["excluded"].values()) == 1430
    encode(q)

    no_endpoint, absent = u.evaluate(bars.iloc[:-1])
    assert absent["endpoint"] is False
    assert absent["train_counts"] == q["train_counts"]
    pd.testing.assert_frame_equal(day, no_endpoint, check_exact=True)

    late, fewer = u.evaluate(bars.iloc[1:])
    assert fewer["train_counts"][-2:] == [2879, 3047]
    assert fewer["fitted"] == 1 and not late.included.any()


def test_complete_windows_match_frozen_estimators_and_ignore_unseen_returns():
    first = ANCHOR - HOUR
    stop = ANCHOR + 3 * 24 * HOUR - HOUR
    table = hourly(ANCHOR - 5000 * HOUR, stop + 7 * HOUR)
    frame, stats = u._forecast(table)
    original, _ = predict(table.loc[: stop + 7 * HOUR], 6, first)
    restricted, _ = forecast(table, first, stop)
    assert stats["train_counts"][:2] == [4320, 4320]
    assert u.REFITS[0] == pd.Timestamp("2022-12-25", tz="UTC")
    keys = list(u.METHODS)
    reference = original.loc[restricted.index, ["y", *keys[:-1]]].copy()
    reference["restricted"] = restricted.restricted
    np.testing.assert_allclose(frame.loc[reference.index, list(reference)], reference, rtol=1e-11)
    day, _ = u._daily(frame)
    means = scores(reference.y.to_numpy()[:, None], reference[keys].to_numpy()).reshape(3, 24, 5).mean(1)
    np.testing.assert_allclose(day.iloc[:3, 1:], means, rtol=1e-11)

    table.loc[ANCHOR + HOUR, "rv"] = np.nan
    changed, revised = u._forecast(table)
    assert revised["train_counts"][:2] == stats["train_counts"][:2]
    assert np.isnan(changed.y.iloc[0]) and np.isfinite(frame.y.iloc[0])
    pd.testing.assert_frame_equal(frame.loc[:ANCHOR, keys], changed.loc[:ANCHOR, keys], check_exact=True)
    # Only one of the six labels overlapping the last hour has ended at refit time.
    table.loc[ANCHOR, "rv"] = np.nan
    _, revised = u._forecast(table)
    assert revised["train_counts"][1] == 4319
    table.loc[ANCHOR - 5 * HOUR, "rv"] = np.nan
    _, revised = u._forecast(table)
    assert revised["train_counts"][1] == 4314


def test_profile_disagreement_stops_even_if_the_fit_has_no_future_outcome(monkeypatch):
    refit = u.REFITS[-1]
    table = hourly(refit - 3100 * HOUR, refit)
    monkeypatch.setattr(audit_intraday, "profile_fit", lambda x, y: (10, np.zeros(x.shape[1])))
    with pytest.raises(ValueError, match="profiled log forecast agreement"):
        u._forecast(table)


def test_no_old_fit_after_disappearance_and_reentry():
    last = u.REFITS[-1]
    table = hourly(last - 6500 * HOUR, u.END)
    table.loc[last - 2100 * HOUR : last - 300 * HOUR] = np.nan
    frame, stats = u._forecast(table)
    assert stats["fitted"] > 0 and stats["train_counts"][-1] < 2880
    returned = frame.loc[last:]
    assert returned.features.all() and not returned.fit.any()
    assert returned[list(u.METHODS)].isna().all().all()


def test_date_level_exclusion_priority_never_scores_partial_hours():
    frame = pd.DataFrame(1.0, columns=[*u.METHODS, "y"], index=u.CUTOFFS)
    frame["features"] = frame["fit"] = True
    frame.loc[u.CUTOFFS[[0, 24, 48]], "y"] = np.nan
    frame.loc[u.CUTOFFS[[1, 25]], "fit"] = False
    frame.loc[u.CUTOFFS[[23, -1]], "features"] = False
    frame.loc[u.CUTOFFS[72], "y"] = 2.0
    day, stats = u._daily(frame)
    assert stats["excluded"] == {"boundary": 1, "features": 1, "fit": 1, "target": 1}
    assert stats["included"] == 1426
    assert day.iloc[[0, 1, 2, -1], 1:].isna().all().all()
    np.testing.assert_allclose(day.iloc[3, 1:], (1 - np.log(2)) / 24)
    frame.loc[u.CUTOFFS[72], "har"] = np.nan
    with pytest.raises(ValueError, match="QLIKE"):
        u._daily(frame)
