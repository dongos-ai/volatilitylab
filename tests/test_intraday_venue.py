"""Check traded-price clocks, common support, eight substitutions and their numerical certificate."""

import copy

import numpy as np
import pandas as pd
import pytest

from src.intraday import ANNUAL, PLAN, venue
from src.intraday.features import COLUMNS, HAR, HOUR, design, targets
from src.intraday.venue_check import check_result, support
from src.intraday.walk import scores
from src.models.variance import VarianceFit


def history(seed):
    rng = np.random.default_rng(seed)
    v = pd.Series(np.exp(rng.normal(-10, 0.9, len(venue.HOURS))), index=venue.HOURS)
    v.at[venue.SHOCK] = 0.03
    return v


@pytest.mark.parametrize("step", [1, 5, 15])
def test_last_trade_within_bucket_and_no_extension_across_empty_or_unobserved_intervals(step):
    prices = np.full(5 * step, np.nan)
    present = np.full(prices.shape, True)
    prices[0], prices[step * 2 - 1], prices[step * 3], prices[-1] = 2, 3, 4, 5
    present[step * 3 + step - 1] = False
    np.testing.assert_equal(venue.marks(prices, present, step), [2, 3, np.nan, np.nan, 5])
    prices[0] = 0
    with pytest.raises(ValueError, match="prints"):
        venue.marks(prices, present, step)


def test_missing_boundary_or_missing_print_loses_both_hours():
    values = np.full(len(venue.MINUTES), 2.0)
    full = np.ones(len(values), bool)
    values[115:120] = np.nan
    # A single absent provider minute invalidates a five minute bucket even with other prints.
    full[4 * 60 + 5] = False
    values[5 * 60 : 6 * 60] = 4
    v, meta = venue.variation(values, full, 5)
    assert meta["invalid_hours"] == [[0, 3], [4, 5]]
    assert v.iloc[3] == 0
    assert v.iloc[5] == pytest.approx(np.log(2) ** 2)
    assert v.iloc[6] == pytest.approx(np.log(2) ** 2)
    assert meta["observed"] == len(values) // 5 - 2


def test_identical_full_grid_har_and_independent_corner_reconstruction():
    a, b = history(86), history(685)
    outcome = venue.measure({"B": a, "Y": b})
    assert outcome["n"] == 4320 and outcome["n_complete"] == 168 and outcome["n_event"] == 6
    frame = pd.DataFrame(0.0, index=venue.HOURS, columns=COLUMNS)
    frame["rv"] = a
    pd.testing.assert_frame_equal(venue.predictors(a), design(frame)[list(HAR)])
    target = targets(frame, 6)
    assert target.at[venue.FIT] == pytest.approx(
        a.loc[venue.FIT + 2 * HOUR : venue.FIT + 7 * HOUR].mean() * ANNUAL
    )
    # Use the ordinary estimator and Bybit features, but score against Binance.
    x = design(frame)[list(HAR)]
    fit = VarianceFit.train(x.loc[venue.TRAIN].values, target.loc[venue.TRAIN].values, PLAN["alpha"])
    frame["rv"] = b
    pred = fit.variance(design(frame).loc[venue.TEST, list(HAR)].values)
    expected = scores(target.loc[venue.TEST], pred)
    assert outcome["periods"]["full"]["losses"]["BYB"] == pytest.approx(expected.mean(), abs=1e-12)
    assert outcome["periods"]["exposed"]["losses"]["BYB"] == pytest.approx(expected[:142].mean())
    assert outcome["periods"]["after"]["losses"]["BYB"] == pytest.approx(expected[142:].mean())


def test_future_venue_gap_cannot_change_fits_or_embargoed_inputs():
    a, b = history(12), history(742)
    before = venue.measure({"B": a, "Y": b})
    b.loc[venue.FIT + HOUR :] = np.nan
    after = venue.measure({"B": a, "Y": b})
    assert before["fits"] == after["fits"]
    assert before["event_shares"] == after["event_shares"]
    assert after["feature_rows"] == [[0, 1]]
    assert after["complete_rows"] == [] and all(v is None for v in after["periods"].values())
    check_result(dict(after, Y={}), b.notna().to_numpy())


def test_common_training_and_forecast_rows_come_from_distinct_clocks():
    a, b = history(7), history(9)
    b.loc[venue.SHOCK] = np.nan
    # This hour is known at the fit but ruins all six event labels and most of the test features.
    outcome = venue.measure({"B": a, "Y": b})
    assert outcome["n_event"] == 0 and outcome["event_shares"] is None
    assert outcome["periods"]["exposed"] is None
    assert outcome["complete_rows"] == [[142, 168]]
    assert outcome["periods"]["full"] == outcome["periods"]["after"]
    check_result(dict(outcome, Y={}), b.notna().to_numpy())
    b.iloc[::150] = np.nan
    result = venue.measure({"B": a, "Y": b})
    assert result["n"] == 0 and result["fits"] is None and result["periods"] is None


def test_minimum_matched_training_and_no_extrapolation_of_stale_fit():
    valid = venue.HOURS >= venue.TRAIN[-2880] - 167 * HOUR
    expected, _ = support(valid)
    assert expected["n"] == 2880 and expected["training"] == [[1440, 4320]]
    b = history(209).where(valid)
    assert venue.measure({"B": history(100), "Y": b})["fits"] is not None
    b.iloc[valid.argmax()] = np.nan
    outcome = venue.measure({"B": history(100), "Y": b})
    assert outcome["n"] == 2879 and outcome["fits"] is None and outcome["n_complete"] == 168


def test_profile_failure_blocks_foreign_evaluation(monkeypatch):
    from scripts import audit_intraday

    monkeypatch.setattr(audit_intraday, "profile_fit", lambda x, y: (0.0, np.zeros(x.shape[1])))
    with pytest.raises(ValueError, match="independent venue fit"):
        venue.measure({"B": history(1), "Y": history(4)})


def test_offline_clock_and_arithmetic_detect_changes():
    values = {"B": history(10), "Y": history(140)}
    original = {"Y": {}, **venue.measure(values)}
    valid = np.ones(len(venue.HOURS), bool)
    check_result(original, valid)
    for path in [
        ("n",),
        ("training", 0, 0),
        ("event_shares", "Y"),
        ("fits", "B", "gradient"),
        ("periods", "full", "trailing", "Y"),
        ("periods", "after", "losses", "BBY"),
        ("periods", "exposed", "change", "features", "max"),
    ]:
        row = copy.deepcopy(original)
        node = row
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] += 1
        with pytest.raises(ValueError):
            check_result(row, valid)
    valid[venue.HOURS.get_loc(venue.FIT)] = False
    with pytest.raises(ValueError, match="support"):
        check_result(original, valid)


def test_distribution_verifier_rejects_mutated_clocks_and_missing_daily_cross_checks():
    from scripts.venue import reference
    from src.intraday.venue_check import verify

    report = reference()
    for path, value in [
        (("grids", "1", "last", "Y", "longest_run"), 168),
        (("grids", "5", "changed"), 999999),
        (("grids", "5", "B", "event_rv"), 0.1),
        (("grids", "5", "first", "Y", "observed"), 0),
        (("grids", "1", "first", "fits"), {}),
        (("grids", "15", "last", "periods", "after", "n"), 27),
        (("bybit", "daily", "2025-10-11", "same_observations"), False),
        (("bybit", "minutes"), 0),
    ]:
        changed = copy.deepcopy(report)
        node = changed
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = value
        with pytest.raises(ValueError):
            verify(changed)
