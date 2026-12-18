"""Standalone regression checks for the independent reserve audit."""

import hashlib
import zipfile

import numpy as np
import pandas as pd
import pytest

from scripts.audit_reserve import (
    HOUR,
    Overrun,
    audit,
    check_scope,
    clock_mask,
    estimate,
    read_bars,
    reserve,
)


@pytest.mark.parametrize("slots", [7, 8])
def test_delayed_maturity_and_no_refund(slots):
    c = np.ones(20)
    c[1] = np.nan
    y = np.ones_like(c)
    y[0] = np.nan
    t = 2 * c
    issued = np.isfinite(c)
    base = reserve(y, c, t, issued, slots)
    assert base[slots] == 1
    assert base[slots + 1] == base[0]
    y[0] = 20
    changed = reserve(y, c, t, issued, slots)
    np.testing.assert_array_equal(changed[:slots], base[:slots])
    assert changed[slots] == 2


@pytest.mark.parametrize("end", [-1, 0, 50000, 59999, 60000])
def test_history_clock(tmp_path, end):
    month = pd.Timestamp("2021-05-01", tz="UTC")
    path = tmp_path / "TEST-1m-2021-05.zip"
    start = int(month.timestamp()) * 1000
    row = f"{start},0,0,0,25,0,{start + end},3,1,0,2,0"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(path.with_suffix(".csv").name, row)
    pin = hashlib.sha256(path.read_bytes()).hexdigest()
    if not 0 <= end <= 59999:
        with pytest.raises(ValueError, match="clock"):
            read_bars(path, pin, month)
        return
    minutes, values = read_bars(path, pin, month)
    assert len(minutes) == int(end == 59999)
    assert values.shape == (len(minutes), 3)


def test_weekly_anchor_and_last_mature_cutoff():
    # Synthetic Friday start, with the first refit on Sunday at 00:00 UTC.
    start = pd.Timestamp("2027-01-01", tz="UTC")
    stop = start + 5 * 24 * HOUR
    clock = pd.date_range(start - 5300 * HOUR, stop, freq="h", inclusive="right")
    sunday = start + 48 * HOUR
    f = clock.get_loc(sunday)
    x = np.zeros((len(clock), 16))
    rv = np.ones(len(clock)) / 8760
    x[f - 7, 3] = 2
    x[f - 6, 3] = 10
    x[f - 4327, 3] = 20
    x[f - 1 : f + 2, 3] = [3, 2, 3]
    frame = estimate(clock, rv, x, start, stop, audit.Comparisons())
    # Sunday at midnight uses the preceding fit with limit 20. The 01:00 forecast sees 2, but not 10 or 20.
    assert frame.gap.loc[sunday : sunday + 2 * HOUR].tolist() == [False, False, True]
    assert frame.index[0] == start and frame.index[-1] == stop - 6 * HOUR
    rv[f + 1] = 10
    updated = estimate(clock, rv, x, start, stop, audit.Comparisons())
    pd.testing.assert_frame_equal(frame.drop(columns="y"), updated.drop(columns="y"))
    assert not updated.y.equals(frame.y)


def test_supplement_requires_exact_clock_match_and_drops_next_start():
    month = pd.Timestamp("2021-12-01", tz="UTC")
    name = "TRXUSDT-1m-2021-12.zip"
    first = int(pd.Timestamp("2021-12-24 04:59", tz="UTC").timestamp()) * 1000
    starts = first + 60000 * np.arange(-1, 3)
    d = pd.DataFrame({0: starts, 6: starts + [59999, 61217, 59999, 59999]})
    with pytest.raises(Overrun):
        clock_mask(name, month, d)
    assert clock_mask(name, month, d, sensitivity=True).tolist() == [True, False, False, True]
    with pytest.raises(Overrun):
        clock_mask("wrong.zip", month, d, sensitivity=True)
    with pytest.raises(ValueError, match="identity"):
        clock_mask(name, month, d.drop(index=2), sensitivity=True)
    d.loc[1, 6] -= 1
    with pytest.raises(ValueError, match="identity"):
        clock_mask(name, month, d, sensitivity=True)
    d.loc[1, 6] = first + 59999
    with pytest.raises(ValueError, match="count"):
        clock_mask(name, month, d, sensitivity=True)


def test_sensitivity_cannot_replace_unresolved_result():
    valid = {"earlier_status": "unresolved", "earlier_scope": "four_minute_sensitivity"}
    check_scope(valid)
    for wrong in ({"earlier_status": "passed"}, {"earlier_scope": "original"}):
        with pytest.raises(ValueError, match="status"):
            check_scope(valid | wrong)
