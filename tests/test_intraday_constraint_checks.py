"""Post hoc checks on numerical agreement, information support, and concentration."""

import json
import shutil

import numpy as np
import pandas as pd
import pytest

from src.intraday import constraint as c
from src.intraday import digest, encode
from src.intraday.constraint_model import PROFILE_TOLERANCE, check

HOUR = pd.Timedelta(hours=1)
MINUTE = pd.Timedelta(minutes=1)


def packet():
    return json.loads((c.PUBLIC / "summary.json").read_bytes())


def test_model_evaluator_and_cli_pins():
    pins = packet()["inputs"]
    for path in (
        "scripts/constraint.py",
        "src/intraday/constraint.py",
        "src/intraday/constraint_model.py",
        "src/intraday/evaluate.py",
        "src/evaluation/paired.py",
    ):
        assert pins[path] == digest(c.ROOT / path)


def test_profile_audit_is_a_separate_strict_limit():
    rec = packet()["fits"]["DOTUSDT"]["2024-01-07"]
    check({**rec, "profile_error": float(np.nextafter(PROFILE_TOLERANCE, 0))})
    for bad in (-1e-12, PROFILE_TOLERANCE, 1e6):
        with pytest.raises(ValueError, match="profiled"):
            check({**rec, "profile_error": bad})


@pytest.mark.parametrize(
    ("date", "n"),
    [
        ("2023-01-08", 2880),  # Gap-free training history.
        ("2023-03-26", 4320),  # Part of the feature history must contain the gap.
        ("2023-04-02", 3900),  # Too many affected rows for a single gap date.
        ("2023-09-24", 4320),  # The leading edge of the training window still uses March.
    ],
)
def test_resealed_train_count_contradicts_available_minutes(tmp_path, date, n):
    p = packet()
    p["fits"]["BCHUSDT"][date]["n"] = n
    copied = shutil.copytree(c.PUBLIC, tmp_path / "copy")
    (copied / "summary.json").write_bytes(encode(p))
    (copied / "SHA256SUMS").write_bytes(c.checksums(copied))
    with pytest.raises(ValueError, match="training count"):
        c.verify(copied)


def test_resealed_profile_error_fails_even_if_all_maxima_are_consistent(tmp_path):
    p = packet()
    p["fits"]["BCHUSDT"]["2023-01-08"]["profile_error"] = 1e6
    primary = p["periods"]["primary"]
    for stats in (p["kkt"], primary["kkt"], primary["by_market"]["BCHUSDT"]["kkt"]):
        stats["max_profile_error"] = 1e6
    copied = shutil.copytree(c.PUBLIC, tmp_path / "copy")
    (copied / "summary.json").write_bytes(encode(p))
    (copied / "SHA256SUMS").write_bytes(c.checksums(copied))
    with pytest.raises(ValueError, match="profiled"):
        c.verify(copied)


def observed_rows(refit, missing):
    """Construct minute availability and require complete returns, then full windows."""
    first = max(pd.Timestamp("2022-01-01", tz="UTC"), refit - 4600 * HOUR)
    times = pd.date_range(first, refit, freq="min", inclusive="left")
    close = ~times.isin(missing)
    returns = close & np.r_[False, close[:-1]]
    complete = returns.reshape(-1, 60).all(axis=1)
    hours = pd.Series(complete, index=times[59::60] + MINUTE)
    valid = hours.rolling(168).sum().eq(168) & hours.rolling(6).sum().shift(-7).eq(6)
    return int(valid.loc[refit - 4326 * HOUR : refit - 7 * HOUR].sum())


@pytest.mark.parametrize("date", ["2023-03-26", "2023-04-02", "2023-09-24"])
def test_partial_date_gaps_preserve_uncertainty_and_include_edge_minute_cases(date):
    refit = pd.Timestamp(date, tz="UTC")
    day = pd.Timestamp("2023-03-24", tz="UTC")
    lo, hi = c.training_bounds(refit, {"2023-03-24": 81})
    actual = []
    for first in (0, 59, 759, 1359):
        gap = pd.date_range(day + first * MINUTE, periods=81, freq="min")
        actual.append(observed_rows(refit, gap))
    assert lo <= min(actual) < max(actual) <= hi


def test_warmup_and_missing_prior_marks_even_without_a_gap():
    early = pd.Timestamp("2022-06-30", tz="UTC")
    count = observed_rows(early, [])
    assert count < 4320
    assert c.training_bounds(early, {}) == (count, count)
    assert c.training_bounds(pd.Timestamp("2022-12-25", tz="UTC"), {}) == (4320, 4320)


def test_wholly_missing_day_leaves_no_timing_ambiguity():
    refit = pd.Timestamp("2023-04-02", tz="UTC")
    count = observed_rows(refit, pd.date_range("2023-03-24", periods=1440, freq="min", tz="UTC"))
    assert c.training_bounds(refit, {"2023-03-24": 1440}) == (count, count)


def test_post_hoc_activity_and_stress_omission_on_matched_dates():
    rows = c.read_day(c.PUBLIC).query("included == 1")
    early = rows[rows.date < "2025-10-01"]
    changed = early[early.controls != early.restricted]
    assert len(changed) == 738 and changed.date.nunique() == 386
    ledger = packet()["fits"]
    active = 0
    for row in early.itertuples():
        for hour, weight in ((0, 1), (1, 23)):
            t = pd.Timestamp(row.date) + (hour - 1) * HOUR
            weekly = t - pd.Timedelta(days=(t.dayofweek + 1) % 7)
            active += weight * (ledger[row.asset][str(weekly.date())]["controls"] < 0)
    assert active == 17328
    stress = rows[rows.date >= "2025-10-01"]
    rest = stress[~stress.date.between("2025-10-12", "2025-10-18")]
    assert len(rest) == 418 * 6
    assert 100 * (1 - rest.restricted.sum() / rest.controls.sum()) == pytest.approx(-0.324586, abs=1e-6)
    gains = (rest.controls - rest.restricted).groupby(rest.asset).sum()
    assert gains[gains > 0].index.tolist() == ["NEARUSDT"]
