"""The sampling diagnostic changes one measurement and leaves the evaluation labels untouched."""

import numpy as np
import pandas as pd
import pytest

from scripts import sampling as cli
from src.intraday import ANNUAL
from src.intraday import sampling as s
from src.intraday.features import COLUMNS, HOUR
from src.intraday.sampling_check import verify


def test_only_six_labels_and_four_lags_can_change():
    idx = pd.date_range(s.case.FIT - 4700 * HOUR, s.case.FIT + 180 * HOUR, freq="h")
    rng = np.random.default_rng(4819)
    table = pd.DataFrame(
        rng.uniform(0.0002, 0.0008, size=(len(idx), len(COLUMNS))), index=idx, columns=COLUMNS
    )
    original = table.copy()
    packet = {"p5": 0.02, "p50": 0.1, "p95": 0.3, "mean": 0.2}
    train, features, labels = s.components(table, packet)
    pd.testing.assert_frame_equal(table, original)
    assert len(train) == 4320 and train[-1] + 7 * HOUR == s.case.FIT
    affected = pd.date_range(s.EVENT - 6 * HOUR, periods=6, freq="h")
    base = labels[None]
    for key, value in packet.items():
        change = labels[key] - base
        assert change[change.abs() > 0].index.equals(affected)
        np.testing.assert_allclose(change.loc[affected], (value - table.at[s.END, "rv"]) * ANNUAL / 6)
        pd.testing.assert_series_equal(labels[key].loc[s.EMIT], base.loc[s.EMIT])
        diff = features[key] - features[None]
        assert list(diff.columns[diff.abs().sum() > 0]) == s.LOGS
        for h in [1, 6, 24, 168]:
            column = diff[f"log_{h}"]
            assert column[column.abs() > 0].index.equals(pd.date_range(s.END, periods=h, freq="h"))
            assert len(column.loc[s.EMIT][column.loc[s.EMIT].abs() > 0]) == (142 if h == 168 else 0)
    assert s.ARMS["labels"] == ("mean", None) and s.ARMS["predictors"] == (None, "mean")


def test_reference_exposure_and_unmodified_baselines():
    p = cli.reference()
    assert len(p["hours"]) == 24
    assert len(p["refits"]) == 7
    assert sum(len(rows) for rows in p["refits"].values()) == 28
    for step in s.STEPS:
        obs = p["hours"][21]["steps"][str(step)]
        assert obs["mean"] == pytest.approx(obs["kernel"], rel=1e-12)
        assert obs["p95"] < obs["ordinary"]
        assert obs["above_us"] == (472651 if step == 60 else 3561)


@pytest.mark.parametrize(
    "damage",
    [
        "extra",
        "method",
        "model",
        "inputs",
        "quality",
        "clock",
        "count",
        "tail",
        "rank",
        "negative",
        "wide",
        "mean",
        "reference",
        "label",
        "bound",
        "split",
    ],
)
def test_reject_inconsistent_aggregate_packet(damage):
    p = cli.reference()
    q = p["hours"][21]["steps"]["60"]
    fit = p["refits"]["both"]["controls"]
    if damage == "extra":
        p["raw"] = 1
    if damage == "method":
        del p["refits"]["p5"]
    if damage == "model":
        del p["refits"]["labels"]["har"]
    if damage == "inputs":
        p["inputs"]["src/intraday/phase.py"] = "0" * 64
    if damage == "quality":
        p["post_hoc"] = False
    if damage == "clock":
        p["hours"][0]["utc"] = p["hours"][1]["utc"]
    if damage == "count":
        p["hours"][21]["trades"] -= 1
    if damage == "tail":
        q["above_us"] = 20_000_000
    if damage == "rank":
        q["percentiles"][77] = q["p100"]
    if damage == "negative":
        q["intervals"] = -1
    if damage == "wide":
        q["mean"] = q["kernel"] = q["p100"]
    if damage == "mean":
        q["mean"] += 1e-5
    if damage == "reference":
        p["refits"]["ordinary"]["har"]["slope_168"] -= 0.02
    if damage == "label":
        fit["loss"] = True
    if damage == "bound":
        p["refits"]["both"]["restricted"]["slope_168"] = -0.01
    if damage == "split":
        fit["last"] *= 2
    with pytest.raises(ValueError):
        verify(p)


def test_refuse_inconsistent_opening_or_kernel(monkeypatch):
    assert s.measure([0], [2.0], 1.0, 60, np.log(2) ** 2)["intervals"] == 1
    with pytest.raises(ValueError, match="regular marks"):
        s.measure([0], [2.0], 1.0, 60, 1.0)
    monkeypatch.setattr(s, "mean_square", lambda *args, **kw: 0.9)
    with pytest.raises(ValueError, match="kernel"):
        s.measure([0], [2.0], 1.0, 60, np.log(2) ** 2)
