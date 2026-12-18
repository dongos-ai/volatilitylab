"""Membership and weighting effects can be checked without any prices."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.intraday import universe as u
from src.intraday import universe_calendar as cal


def test_decompose_lost_dates_market_mix_and_date_weights():
    # With A observable at the endpoint, B disappears. Their daily gaps are
    # (2,-1), (4,missing), (missing,-2). Every term is nonzero.
    rows = []
    for date, values in zip(
        ("2023-01-01", "2024-12-31", "2025-10-10"), ((2, -1), (4, None), (None, -2)), strict=True
    ):
        for asset, value in zip(("A", "B"), values, strict=True):
            if value is None:
                rows.append([date, asset, 0, *[np.nan] * 5])
            else:
                rows.append([date, asset, 1, 6, 5, 5 - value, 3, 4])
    active = pd.DataFrame(rows, columns=u.COLUMNS)
    p = u.analyze(active, {"A": True, "B": False})
    assert p["all"]["cases"] == 96
    assert p["endpoint"]["markets"] == p["other"]["markets"] == 1
    assert p["omit"]["B"] == p["endpoint"]
    assert p["all"]["contrasts"]["reversal_vs_controls"] == {"delta": 0.75, "pct": 15.0}
    assert p["all"]["contrasts"]["restricted_vs_har"]["pct"] == pytest.approx(100 / 3)
    assert p["all"]["contrasts"]["rotated_vs_controls"]["pct"] == 40
    assert p["omit_event"]["contrasts"]["reversal_vs_controls"]["delta"] == pytest.approx(5 / 3)
    assert p["years"]["2026"]["contrasts"] is None
    assert p["decomposition"] == pytest.approx(
        {
            "shared_dates": 2,
            "lost_dates": 1,
            "all": 3 / 4,
            "all_shared": 5 / 3,
            "endpoint_reweighted": 8 / 3,
            "endpoint": 3,
            "lost_calendar": 5 / 3 - 3 / 4,
            "composition": 1,
            "date_weights": 1 / 3,
            "total": 9 / 4,
        }
    )


def test_empty_endpoint_no_imputation_and_undefined_relative_gain():
    frame = pd.DataFrame([["2023-01-01", "B", 1, 0.0, 0.0, 0.0, 0.0, 0.0]], columns=u.COLUMNS)
    p = u.analyze(frame, {"A": True, "B": False})
    assert p["endpoint"]["means"] is p["decomposition"] is None
    assert p["all"]["contrasts"]["reversal_vs_controls"] == {"delta": 0.0, "pct": None}
    same = u.analyze(frame, {"A": True, "B": True})
    assert same["decomposition"]["total"] == 0


def test_rebuild_eligibility_from_literal_minutes_with_boundary_gaps():
    missing = np.zeros(cal.LENGTH, dtype=np.int32)
    # Several disjoint runs include a long outage and a missing prior close.
    gaps = [
        [0, 1],
        [300000, 302019],
        [540559, 540560],
        [888003, 1188006],
        [cal.LENGTH - 23000, cal.LENGTH - 22999],
        [cal.LENGTH - 1, cal.LENGTH],
    ]
    for i, j in gaps:
        missing[i:j] = 1
    complete = missing.reshape(-1, 60).sum(axis=1) == 0
    complete &= np.r_[False, missing[59:-1:60] == 0]
    # This reference uses consecutive complete-hour windows and explicit maturity clocks.
    valid = pd.Series(np.r_[False, complete], index=pd.date_range(cal.FIRST, cal.STOP, freq="h"))
    features = valid.rolling(168).sum().eq(168)
    target = valid.rolling(6).sum().eq(6).shift(-7, fill_value=False)
    mature = valid.index[features & target] + pd.Timedelta(hours=7)
    codes, mask = cal.calendar(gaps)
    counts = []
    fitted = pd.Series(False, index=valid.index)
    for date in pd.date_range(pd.Timestamp("2022-12-25", tz="UTC"), cal.STOP, freq="7D"):
        n = int(((mature <= date) & (mature > date - pd.Timedelta(days=180))).sum())
        counts.append(n)
        if n >= 2880:
            fitted.loc[date : date + pd.Timedelta(hours=167)] = True
    cutoffs = pd.date_range(cal.START, cal.STOP, inclusive="left", freq="h") - pd.Timedelta(hours=1)
    reference = (features & target & fitted).reindex(cutoffs).to_numpy().reshape(-1, 24).all(axis=1)
    np.testing.assert_array_equal(mask, reference)
    assert codes["train_counts"] == counts
    assert codes["minutes"] == int((missing == 0).sum())
    assert codes["endpoint"] is False and sum(codes["excluded"].values()) + codes["included"] == 1430


def calendar_packet():
    row, valid = cal.calendar([])
    row.update(gaps=[], boundary_fits=21, max_kkt=1e-10, max_profile_error=1e-9, quarantined=0, zero_trades=4)
    day = pd.DataFrame(
        {
            "date": cal.DATES.strftime("%Y-%m-%d"),
            "asset": "A",
            "included": valid.astype(int),
            **{m: np.where(valid, 0.2, np.nan) for m in u.MODELS},
        }
    )
    months = tuple(pd.date_range(cal.FIRST, cal.STOP, freq="MS", inclusive="left").strftime("%Y-%m"))
    return day, row, months


@pytest.mark.parametrize(
    "gaps",
    [
        [[-1, 3]],
        [[1, 1]],
        [[0, 4], [4, 5]],
        [[2, 5], [4, 7]],
        [[8, 9], [2, 5]],
        [[False, 1]],
        [[3, cal.LENGTH + 1]],
    ],
)
def test_reject_bad_gap_runs(gaps):
    with pytest.raises(ValueError, match="gap|integer"):
        cal.calendar(gaps)


@pytest.mark.parametrize(
    "damage",
    [
        "inclusion",
        "date",
        "market",
        "asset",
        "training",
        "gaps",
        "months",
        "kkt",
        "zeros",
        "quarantined",
        "negative",
        "omitted",
        "endpoint",
        "profile",
        "empty",
        "late",
        "fit",
        "swapped",
    ],
)
def test_reject_fabricated_daily_rows_or_metadata(damage):
    day, row, months = calendar_packet()
    u.validate(day, {"A": row}, ("A",), {"A": months})
    if damage == "inclusion":
        day.loc[5, "included"] = 0
    if damage == "date":
        day.loc[0, "date"] = "2022-01-01"
    if damage == "market":
        day.loc[0, "asset"] = "B"
    if damage == "asset":
        day = day.iloc[1:]
    if damage == "training":
        row["train_counts"][0] -= 1
    if damage == "gaps":
        row["gaps"] = [[1000, 2000]]
    if damage == "months":
        months = months[:-1]
    if damage == "kkt":
        row["max_kkt"] = 1e-5
    if damage == "zeros":
        row["zero_trades"] = cal.LENGTH + 1
    if damage == "quarantined":
        row["quarantined"] = 1
    if damage == "negative":
        day.loc[0, "har"] = -0.1
    if damage == "omitted":
        day.loc[len(day) - 1, "har"] = 0.0
    if damage == "endpoint":
        row["endpoint"] = False
    if damage == "profile":
        row["max_profile_error"] = float("nan")
    if damage == "empty":
        day.loc[10, "controls"] = np.nan
    if damage == "late":
        row["last_minute"] = "2026-11-30T23:58:00+00:00"
    if damage == "fit":
        row["boundary_fits"] = row["fitted"] + 1
    if damage == "swapped":
        day = day.iloc[::-1]
    with pytest.raises(ValueError):
        u.validate(day, {"A": row}, ("A",), {"A": months})
