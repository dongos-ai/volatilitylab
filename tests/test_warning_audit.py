"""Known clocks and alert changes for the independent, prices-only audit."""

import numpy as np
import pandas as pd
import pytest

from scripts import audit_intraday as solver
from scripts import audit_warning as audit

FIT = 4608


def test_minute_gap_breaks_both_adjacent_returns_without_closing_the_clock():
    close = np.ones(60 * 390)
    close[60 * 195 - 1] = np.nan
    v = audit.hourly(close)
    assert np.flatnonzero(np.isnan(v)).tolist() == [0, 1, 195, 196]
    assert len(v) == 391 and v[194] == v[197] == 0


@pytest.mark.parametrize("lag,warning", [(7, False), (6, True)])
def test_exact_maturity_and_strict_training_maximum(lag, warning):
    # The spike first appears in a weekly input at FIT-lag. Its target ends seven hours later.
    v = np.ones(FIT + 7)
    v[FIT - lag] = 8
    mask = audit.indicators(v, FIT)
    # Position zero forecasts the Sunday midnight target using the previous fit.
    assert mask["levels"][0]
    assert bool(mask["levels"][1]) == warning
    assert (mask["levels"][1:] == warning).all()


def test_daily_rolloff_can_warn_without_a_new_weekly_high_or_a_known_target():
    v = np.ones(FIT + 3)
    v[FIT - 24] = 8
    v[FIT + 1 :] = np.nan
    masks = audit.indicators(v, FIT)
    # The last scheduled forecast has no future observations. Its daily window excludes the spike.
    assert masks["available"].tolist() == [True, True]
    assert masks["gap"].tolist() == [False, True]
    assert masks["levels"].tolist() == [True, False]


def test_daily_low_does_not_trigger_a_warning_with_an_incomplete_week():
    v = np.ones(FIT + 4)
    v[FIT] = 0
    assert audit.indicators(v, FIT)["levels"][1]
    v[FIT - 80] = np.nan
    assert not any(m.any() for m in audit.indicators(v, FIT).values())


@pytest.mark.parametrize("key", ["available", "gap", "levels"])
def test_public_spans_are_half_open_and_every_changed_indicator_is_rejected(key):
    masks = {k: np.array([True, False, True, True]) for k in ("available", "gap", "levels")}
    runs = [[0, 1], [2, 4]]
    record = {"available": runs, "gap": {"runs": runs}, "levels": {"runs": runs}}
    audit.compare("TEST", masks, record)
    masks[key][2] = False
    with pytest.raises(ValueError, match=key + " indicators"):
        audit.compare("TEST", masks, record)


@pytest.mark.parametrize("spans", [[[0, 2], [1, 3]], [[-1, 2]], [[0, 4]], [[False, 3]]])
def test_bad_spans_do_not_silently_clip_or_merge(spans):
    with pytest.raises(ValueError, match="available span"):
        audit.compare("TEST", {"available": np.ones(3, bool)}, {"available": spans})


def test_contributions_use_target_starts_and_ignore_unscored_warnings():
    starts = pd.to_datetime(
        [
            "2025-09-30 23:00",
            "2025-10-11 23:00",
            "2025-10-12 00:00",
            "2025-10-18 23:00",
            "2025-10-19 00:00",
            "2025-12-31 23:00",
            "2026-01-01 00:00",
            "2026-01-01 01:00",
        ],
        utc=True,
    )
    diff = pd.Series([1, 2, -4, 8, -16, np.nan, 32, 64], index=starts)
    warned = np.array([True] * 7 + [False])
    parts = {
        "before": {"wins": 1, "saved": 1, "cost": 0},
        "other": {"wins": 1, "saved": 2, "cost": 16},
        "week": {"wins": 1, "saved": 8, "cost": 4},
        "later": {"wins": 1, "saved": 32, "cost": 0},
    }
    errors = solver.Comparisons()
    audit.compare_parts(diff, warned, parts, "test", errors)
    assert errors.metrics["warning_sums"]["n"] == 8
    parts["week"]["wins"] = 2
    with pytest.raises(ValueError, match="week wins"):
        audit.compare_parts(diff, warned, parts, "test", errors)
    parts["week"]["wins"] = 1
    # Keeping net contributions constant must not conceal compensating changes.
    parts["week"].update(saved=10, cost=6)
    with pytest.raises(ValueError, match="week losses"):
        audit.compare_parts(diff, warned, parts, "test", errors)


def test_independent_calendar_excludes_every_market_and_horizon_for_one_gap():
    index = pd.date_range("2025-10-12", periods=48, freq="h", tz="UTC")
    losses = pd.DataFrame(1.0, columns=solver.MODELS, index=index)
    losses.loc[index[:24], "trailing"] = 0.5
    frames, flags, episodes, rows = {}, {}, {}, []
    for symbol in ("A", "B"):
        frames[symbol] = {}
        for h in (1, 6):
            # Only the second market's one-hour panel has a gap.
            frames[symbol][h] = (np.array([True, not (symbol == "B" and h == 1)]), losses)
            for day, valid in enumerate((True, False)):
                values = losses.iloc[0].to_dict() if valid else dict.fromkeys(losses.columns, np.nan)
                rows.append(
                    dict(asset=symbol, horizon=h, date=f"2025-10-{12 + day}", included=int(valid), **values)
                )
        flags[symbol], episodes[symbol] = {}, {}
        for key in ("gap", "levels"):
            flags[symbol][key] = np.ones(len(index), bool)
            parts = {p: {"saved": 0, "cost": 0, "wins": 0} for p in ("before", "week", "other", "later")}
            parts["week"] = {"saved": 12, "cost": 0, "wins": 24}
            episodes[symbol][key] = {"parts": parts}
    daily = pd.DataFrame(rows)
    errors = solver.Comparisons()
    assert audit.reconcile(frames, flags, episodes, daily, errors) == 1
    assert errors.metrics["market_days"]["n"] == 2 * 2 * 6
    daily.loc[1, "included"] = 1
    with pytest.raises(ValueError, match="balanced dates"):
        audit.reconcile(frames, flags, episodes, daily, errors)
    daily.loc[1, "included"] = 0
    daily.loc[2, "jump"] = 1.1
    with pytest.raises(ValueError, match="6h QLIKE"):
        audit.reconcile(frames, flags, episodes, daily, errors)
