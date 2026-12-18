"""Plausible ancillary errors can survive a checksum refresh or a paired-difference check."""

from copy import deepcopy
from pathlib import Path
from shutil import copytree

import numpy as np
import pytest

from src.intraday import encode
from src.intraday.study import REFERENCE
from src.intraday.verify import (
    _panel,
    _weekly_fit,
    checksums,
    read_daily,
    read_json,
    verify,
    verify_summary,
)


@pytest.fixture(scope="module")
def public():
    return read_json(REFERENCE / "summary.json"), read_daily(REFERENCE / "daily.csv.gz")


def test_resealed_negative_stale_losses_preserve_all_relative_gains(tmp_path: Path, public):
    target = copytree(REFERENCE, tmp_path / "resealed")
    summary = deepcopy(public[0])
    stale = summary["periods"]["primary"]["panels"]["1"]["stale"]
    stale["loss"] = {k: x - 1000 for k, x in stale["loss"].items()}
    for name, gain in stale["gains"].items():
        assert stale["loss"][name] - stale["loss"]["reversal"] == pytest.approx(gain, abs=1e-12)
    (target / "summary.json").write_bytes(encode(summary))
    (target / "SHA256SUMS").write_bytes(checksums(target))
    with pytest.raises(ValueError, match="stale loss"):
        verify(target, controls=False)


@pytest.mark.parametrize(
    "changes",
    [
        {"trades": 10},  # fewer trades than nonempty minutes
        {"zero_trades": -1},
        {"flat_returns": 10**10},
        {"max_abs_return_bp": -1.0},
        {"max_abs_return_bp": 0.0},  # would require all observed returns to be flat
        {"short_minutes": True},
        {"short_minutes": 2},  # only one specific partial minute can be quarantined
        {"valid_hours": 42500},  # 81 absent minutes cannot invalidate 580 hours
        {"valid_hours": 43078},  # 81 missing minutes and the very first hour
        {"missing_by_day": {"2023-03-24": 81.0}},
        {"missing_by_day": {"2023-03-24": 80, "2027-03-24": 1}},
        {"missing_by_day": {"2023-03-24": 82, "2023-03-25": -1}},
    ],
)
def test_source_counts_must_be_possible(public, changes):
    summary, daily = public
    altered = deepcopy(summary)
    altered["data"]["BTCUSDT"].update(changes)
    with pytest.raises(ValueError, match="source"):
        verify_summary(altered, daily)


def test_gap_moved_to_another_excluded_day_conflicts_with_the_168_hour_history(public):
    summary, daily = public
    altered = deepcopy(summary)
    missing = altered["data"]["SOLUSDT"]["missing_by_day"]
    missing["2023-02-15"] = missing.pop("2023-02-14")
    # The 15th itself is excluded, but a gap there must also exclude the 22nd.
    with pytest.raises(ValueError, match="incomplete source date"):
        verify_summary(altered, daily)


def test_interpolated_quantiles_allow_a_sign_change_between_the_two_neighbours():
    # For an even number of estimates either sign of the median can correspond
    # to exactly half the slopes being negative, including a median of zero.
    for estimates in ([-3, -2, 1, 3], [-3, -1, 2, 3], [-3, -1, 1, 3], [0] * 11):
        low, middle, high = np.quantile(estimates, [0.1, 0.5, 0.9]).tolist()
        _weekly_fit(
            {
                "count": len(estimates),
                "negative": sum(x < 0 for x in estimates),
                "q10": low,
                "median": middle,
                "q90": high,
                "max_gradient": 0.0,
            },
            len(estimates),
        )


@pytest.mark.parametrize(
    "changes",
    [
        {"negative": 0},
        {"negative": 15},  # q10 uses indices 15 and 16
        {"negative": 79},  # median is index 78 and is positive
        {"negative": 42.0},
        {"count": 157.0},
        {"q90": float("inf")},
        {"max_gradient": 1e-9},  # the optimizer only accepts strictly smaller residuals
    ],
)
def test_fit_count_must_agree_with_quantiles_and_solver(public, changes):
    summary, _ = public
    fit = summary["periods"]["primary"]["panels"]["1"]["coefficients"]["BTCUSDT"]
    with pytest.raises(ValueError):
        _weekly_fit({**fit, **changes}, 157)


def test_reported_error_metrics_require_real_numbers(public):
    summary, d = public
    panel = summary["periods"]["primary"]["panels"]["1"]
    daily = d[(d.period == "primary") & d.included & (d.horizon == 1)].set_index("date")
    for group, value in [("mae_pp", True), ("variance_ratio", float("inf"))]:
        changed = deepcopy(panel)
        changed[group]["reversal"] = value
        with pytest.raises(ValueError, match=group):
            _panel(changed, daily[list(panel["means"])], 1, panel["contrasts"], 157)
