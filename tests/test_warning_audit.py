"""Known clocks and alert changes for the independent, prices-only audit."""

import numpy as np
import pytest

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
