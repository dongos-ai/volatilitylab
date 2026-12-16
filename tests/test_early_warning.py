"""Known-at-cutoff decisions must not depend on later losses or balanced date inclusion."""

import json

import numpy as np
import pandas as pd
import pytest

from src.intraday import early_warning as w
from src.intraday.features import HOUR


def panel():
    t = pd.date_range(end=w.FIT + 169 * HOUR, periods=4600, freq="h", tz="UTC")
    x = pd.DataFrame({"log_168": 0.0, "log_24": 0.0, "other": 0.0}, index=t)
    y = pd.Series(1.0, index=t)
    return x, y


def test_only_completed_training_rows_and_labels_count():
    x, y = panel()
    # Exclude the old left endpoint, unavailable features, a gap and an immature label.
    x.loc[w.FIT - pd.to_timedelta([4327, 11, 10, 6], unit="h"), "log_168"] = 20
    x.loc[w.FIT - 11 * HOUR, "other"] = np.nan
    y.loc[w.FIT - 10 * HOUR] = np.nan
    x.loc[w.FIT - 7 * HOUR, "log_168"] = 2
    t = x.index[x.index >= w.FIT]
    x.loc[t[:4], "log_168"] = [2.0, 2.1, 5.0, 3.0]
    # The first record just ties. A new in-week high must not update this week's threshold.
    r = w.flags(x, y, t)
    assert r.gap.head(4).tolist() == [False, True, True, True]
    assert r.levels.head(4).tolist() == r.gap.head(4).tolist()
    x.loc[t[168], "log_168"] = 6
    assert not w.flags(x, y, t).gap.iloc[168]  # FIT-6h is now mature
    x.loc[w.FIT - 4326 * HOUR, "log_168"] = 9
    assert not w.flags(x, y, t).gap.iloc[:4].any()


def test_gap_can_be_outside_its_range_with_both_levels_inside_and_vice_versa():
    x, y = panel()
    x.loc[w.FIT - 8 * HOUR, ["log_168", "log_24"]] = [2, 2]
    t = x.index[x.index >= w.FIT]
    x.loc[t[0], ["log_168", "log_24"]] = [1, 0]
    x.loc[t[1], ["log_168", "log_24"]] = [3, 4]
    x.loc[t[2], "log_24"] = -1
    x.loc[t[3], ["log_168", "other"]] = [15, np.nan]
    z = w.flags(x, y, t)
    assert z.gap.head(4).tolist() == [True, False, True, False]
    assert z.levels.head(4).tolist() == [False, True, True, False]
    assert z.available.head(4).tolist() == [True, True, True, False]
    y.loc[w.FIT - 6 * HOUR :] = np.nan
    pd.testing.assert_frame_equal(z.iloc[:168], w.flags(x, y, t).iloc[:168])


def test_missing_clock_and_short_history_are_rejected():
    x, y = panel()
    t = x.index[x.index >= w.FIT]
    with pytest.raises(ValueError):
        w.flags(x.drop(x.index[4]), y.drop(y.index[4]), t)
    with pytest.raises(ValueError):
        w.flags(x, y.iloc[1:], t)
    with pytest.raises(ValueError):
        w.flags(x.iloc[-200:], y.iloc[-200:], t)
    with pytest.raises(ValueError):
        w.flags(x, y * np.nan, t)


def test_maximal_runs_never_cross_gaps():
    for a in ([], [0], [1], [1, 0, 1], [0, 1, 1, 0], [1, 1, 0, 1, 1, 0, 1]):
        mask = np.array(a, dtype=bool)
        np.testing.assert_array_equal(w.expand(w.runs(mask), len(mask)), mask)
    assert w.runs(np.array([1, 1, 0, 1], dtype=bool)) == [[0, 2], [3, 4]]
    for bad in ([[0, 1], [1, 2]], [[-1, 1]], [[2, 2]], [[2, 5]], [[0, False]], [[1, 4], [2, 3]]):
        with pytest.raises(ValueError):
            w.expand(bad, 4)


def test_missing_outcome_still_counts_as_warning_but_never_as_a_win():
    frame = pd.DataFrame(
        {"available": True, "gap": False, "levels": False, "controls": 1.0, "trailing": 1.0},
        index=w.STARTS - HOUR,
    )
    frame.loc[frame.index[:4], "gap"] = True
    frame.loc[frame.index[:4], "trailing"] = [0.5, 3.0, 1.0, np.nan]
    result = w.partition(frame)
    assert result["gap"]["runs"] == [[0, 4]]
    assert result["gap"]["parts"]["before"] == {"wins": 1, "saved": 0.5, "cost": 2.0}
    assert result["levels"]["runs"] == []


def test_pooled_means_cover_all_scored_cases_for_both_calendars():
    from scripts.early_warning import verify

    report = verify()
    whole = report["periods"]["all"]
    omit = report["periods"]["without_week"]
    assert whole["available"] == 273200
    assert whole["n"] == 272832
    assert whole["n"] - omit["n"] == 8 * 24 * 7
    assert (whole["gap"]["alerts"], whole["levels"]["alerts"]) == (2041, 7659)
    for group, sample, improving in [("markets", whole, (8, 4)), ("markets_without_week", omit, (2, 0))]:
        markets = list(report[group].values())
        assert len(markets) == 8
        assert sum(m["n"] for m in markets) == sample["n"]
        for rule, wins in zip(w.RULES, improving, strict=True):
            assert sum(m[rule]["gain_pct"] > 0 for m in markets) == wins
            pooled = sample[rule]
            assert pooled["scored"] == pooled["alerts"]
            total = sum(m[rule]["switched"] * m["n"] for m in markets)
            assert pooled["switched"] == pytest.approx(total / sample["n"])
            assert pooled["gain_pct"] == pytest.approx(100 * (1 - total / sample["n"] / sample["controls"]))
            assert (pooled["switched"] < sample["controls"]) == (sample is whole)
    assert report["periods"]["without_avax"]["gap"]["gain_pct"] > 0
    assert omit["gap"]["wins"] == 666
    assert omit["gap"]["scored"] == 1188
    assert report["avax"]["gap"]["run_start"] == (w.FIT - 2 * HOUR).isoformat()
    assert report["avax"]["levels"]["run_start"] == (w.FIT - 26 * HOUR).isoformat()


@pytest.mark.parametrize(
    "change,reason",
    [
        ("saved", "impossible sum"),
        ("wins", "warning wins"),
        ("runs", "alert without forecast"),
    ],
)
def test_corrupt_contributions_and_unavailable_forecasts_are_rejected(change, reason):
    packet = json.loads((w.REPORT / "episodes.json").read_bytes())
    example = packet[w.SYMBOL]
    if change == "runs":
        unavailable = example["available"][0][1]
        example["gap"]["runs"] = [[unavailable, unavailable + 1]]
    else:
        example["gap"]["parts"]["week"][change] = 1e15 if change == "saved" else 169
    with pytest.raises(ValueError, match=reason):
        w.summarize(packet)
