"""The public sparse replay agrees with dense loss arithmetic and cannot spend future credits."""

import gzip
import json
import math
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from scripts import reserve
from src.intraday import reserve_study as study
from src.intraday.replication_sources import Cohort


def example():
    period = Cohort(("TEST",), "2020-01-01", "2022-01-01", "2022-01-03")
    starts = study.schedule(period)
    clock = starts - pd.Timedelta(hours=1)
    frame = pd.DataFrame({"controls": 1.0, "trailing": 4.0, "har": 2.0, "y": 1.0}, index=clock)
    flag = np.ones(len(frame), bool)
    frame.loc[clock[0], "y"] = np.nan
    frame.loc[clock[6], "y"] = 25.0
    frame.loc[clock[11], ["controls", "trailing", "har"]] = np.nan
    frame.loc[clock[5], "trailing"] = 0.5
    flag[[3, 11]] = False
    return starts, study.record(period, frame, flag)


def test_sparse_ledger_debits_unobserved_warnings_and_retains_ordinary_hours():
    starts, d = example()
    row = study.inspect(starts, d)
    assert row["issued"] == 42 and row["scored"] == 41
    assert row["alerts"] == 41 and row["unobserved_alerts"] == 1
    assert row["upward"] == 40 == row["full"] + row["partial"] + row["unfunded"]
    assert row["loss"]["controls"] == pytest.approx(24 - math.log(25))
    assert row["loss"]["har"] == pytest.approx((12.5 - 1 - math.log(12.5)) + 40 * (math.log(2) - 0.5))
    assert 0 <= row["peak"] <= math.log(2)
    ratios = {i: (r, a, b) for i, r, _, a, b in d["events"]}
    assert ratios[5][0] < 0 and ratios[5][1:] == (0, 0)
    assert ratios[7][1] == ratios[8][2] == 0
    assert ratios[13][1] == ratios[14][2] == math.log(4)


def test_reject_corrupt_event_or_out_of_order_settlement():
    starts, d = example()
    for i, key, bad in [
        (0, 2, 1.0),
        (0, 3, 0.2),
        (0, 4, 0.2),
        (1, 0, 0),
        (1, 1, False),
        (1, 2, None),
        (1, 2, -1.0),
        (1, 2, float("inf")),
        (1, 3, -1.0),
        (1, 3, 1.0),
        (1, 4, 1.0),
    ]:
        mutated = deepcopy(d)
        mutated["events"][i][key] = bad
        with pytest.raises(ValueError):
            study.inspect(starts, mutated)
    with pytest.raises(ValueError):
        study.inspect(starts, {**d, "scored": [[0, len(starts)]]})


def test_high_precision_check_rejects_unfunded_or_unrequested_change():
    c, t = np.ones(16), np.full(16, 3.0)
    y = np.full(16, np.nan)
    a = np.ones(16, dtype=bool)
    a[0] = False
    g = study.protect(c, t, a, y)
    study.audit_issued(c, t, a, y, g, 7)
    for i in (0, 1, 8):
        bad = g.copy()
        bad[i] = np.nextafter(g[i], np.inf)
        with pytest.raises(ValueError):
            study.audit_issued(c, t, a, y, bad, 7)


def test_trivial_rule_cannot_clear_either_benchmark_on_a_tie():
    row = {"scored": 2, "loss": dict.fromkeys(study.LOSS, 1.0)}
    assert study.totals([row])["beats_both"] is False
    for key in ("controls", "har"):
        altered = deepcopy(row)
        altered["loss"][key] = 2.0
        assert study.totals([altered])["beats_both"] is False


def test_every_alert_record_and_policy_reconciles_with_locked_study(monkeypatch):
    def forbid(*args, **kwargs):
        pytest.fail("default verification must stay offline")

    monkeypatch.setattr(reserve, "acquire", forbid)
    monkeypatch.setattr(reserve, "replay", forbid)
    r = reserve.verify()
    assert len(study.sources()) == 700
    assert r["earlier_status"] == "unresolved" and r["beats_both_in_both_periods"] is None
    assert r["earlier_scope"] == "four_minute_sensitivity"
    assert r["pooled"]["original"]["scored"] == 273104
    assert r["pooled"]["week"]["scored"] == 1344
    for period in study.PERIODS:
        for row in r["periods"][period].values():
            assert row["peak"] <= math.log(2) and row["late_peak"] <= math.log(2)
            assert 0 < row["scored"] <= row["issued"]
    with pytest.raises(ValueError, match="cache"):
        reserve.verify(download=True)


def test_missing_published_issue_and_changed_gap_mask_are_detected():
    d = json.loads(gzip.decompress((study.REPORT / "events.json.gz").read_bytes()))
    asset = study.COHORT.assets[0]
    d["original"][asset]["events"].pop()
    with pytest.raises(ValueError, match="changed Gap warnings"):
        study.summarize(d)
    del d["earlier"][asset]
    with pytest.raises(ValueError, match="reserve markets"):
        study.summarize(d)
