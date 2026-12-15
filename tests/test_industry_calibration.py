"""Earlier-era inference and accounting checks, using a small simulated ledger."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.evaluation.losses import qlike
from src.evaluation.paired import holm
from src.industry.audit import write_packet
from src.industry.calibration import CalibrationPlan, Era, calibrate, verify_era
from src.industry.source import Study
from tests.test_industry_scoring import scores_fixture


def sample():
    frame, base = scores_fixture()
    raw = frame[frame.weighting == "value"].copy()
    dates = pd.DatetimeIndex(sorted(raw.date.unique()))
    plan = replace(CalibrationPlan.load(Study.load()), windows=(63, 42, 21), warmup=84)
    era = Era("earlier", "2017-03-10", dates[84].date().isoformat(), "2019-07-31")
    return raw, replace(plan, base_protocol=base.digest), base, era


def test_earlier_family_scores_only_after_warmup_and_records_every_variant(tmp_path) -> None:
    frame, plan, base, era = sample()
    summary, daily = calibrate(frame, base, plan, era)
    assert len(summary["panels"]) == 2
    assert len(daily) == (605 + 590 - 2 * plan.warmup)
    assert set(daily) == {
        "date",
        "label_date",
        "horizon",
        "weighting",
        "har_ridge",
        "gjr",
        *(f"{m}_{w}" for m in plan.models for w in plan.windows),
    }
    cells = [p["contrasts"]["har_ridge"] for p in summary["panels"]]
    np.testing.assert_allclose([c["adjusted_p"] for c in cells], holm([c["tests"][0]["p"] for c in cells]))
    for panel in summary["panels"]:
        assert panel["start"] == era.test_start
        assert len(panel["industry"]) == 2
        assert len(panel["yearly"]) == 3
        assert set(panel["contrasts"]) == {"har_ridge"}
        assert len(panel["metrics"]) == 8
        scale = panel["scale"]
        assert scale["raw_gap"] == pytest.approx(scale["removable_gap"] + scale["residual_gap"])
        assert scale["raw_gap"] == pytest.approx(
            panel["metrics"]["har_ridge"]["qlike"] - panel["metrics"]["gjr"]["qlike"]
        )
        h = panel["horizon"]
        member = frame[(frame.horizon == h) & (frame.industry == "A")].reset_index(drop=True)
        scales = [
            np.mean(
                (member.actual.iloc[t - h - 62 : t - h + 1] / member.har_ridge.iloc[t - h - 62 : t - h + 1])
                ** 2
            )
            for t in range(plan.warmup, len(member))
        ]
        scored = member.iloc[plan.warmup :]
        pred = scored.har_ridge * np.sqrt(scales)
        assert panel["industry"][0]["qlike"]["har_ridge_63"] == pytest.approx(qlike(scored.actual, pred))
    write_packet(tmp_path, summary, daily)
    assert verify_era(tmp_path, base, plan, era) == summary
    summary["panels"][0]["scale"]["residual_gap"] += 0.01
    write_packet(tmp_path, summary, daily)
    with pytest.raises(ValueError, match="scale"):
        verify_era(tmp_path, base, plan, era)


def test_recent_replay_is_descriptive_only_and_wrong_warmup_is_fatal(tmp_path) -> None:
    frame, plan, base, era = sample()
    recent = replace(era, name="recent")
    summary, daily = calibrate(frame, base, plan, recent)
    assert all(p["contrasts"]["har_ridge"]["adjusted_p"] is None for p in summary["panels"])
    write_packet(tmp_path, summary, daily)
    assert verify_era(tmp_path, base, plan, recent) == summary
    for malformed in (frame.iloc[1:], pd.concat([frame, frame.iloc[:1]]), frame.assign(actual=-1)):
        with pytest.raises(ValueError):
            calibrate(malformed, base, plan, era)
    with pytest.raises(ValueError, match="warm"):
        calibrate(frame, base, replace(plan, warmup=42), era)
    with pytest.raises(ValueError, match="base"):
        CalibrationPlan.load(replace(Study.load(), seed=1))


def test_reference_scores_agree_at_each_date_and_reject_changes(tmp_path) -> None:
    from src.industry.audit import read_packet
    from src.industry.calibration import DESIGN, match_recent
    from src.industry.source import PROTOCOL

    base = Study.load()
    plan = CalibrationPlan.load(base)
    recent = plan.eras[1]
    reference = PROTOCOL.parent / "evidence"
    spec = plan.scoring_plan(base, recent)
    folder = DESIGN.parent / "evidence" / "recent"
    _, daily = read_packet(folder, spec)
    match_recent(daily, base, plan, reference)
    with pytest.raises(ValueError, match="dates"):
        match_recent(daily.iloc[1:], base, plan, reference)
    with pytest.raises(ValueError, match="gjr"):
        match_recent(daily.assign(gjr=daily.gjr + 0.001), base, plan, reference)
    with pytest.raises(ValueError, match="base"):
        plan.scoring_plan(replace(base, alpha=1), recent)


def test_followup_commands_verify_and_reject_changed_reference(tmp_path, capsys) -> None:
    from scripts.run_industry import main

    assert main(["verify"]) == 0
    text = capsys.readouterr().out
    assert "0.0062" in text and "0.2763" in text
    assert "earlier" in text and "recent" in text
    assert main(["calibrate", "--archive", str(tmp_path / "missing.zip"), "--out", str(tmp_path)]) == 2
    assert "--download" in capsys.readouterr().err


def test_era_refit_uses_separate_data_and_protects_local_ledgers(tmp_path) -> None:
    from unittest.mock import patch

    from src.industry.calibration import run_era
    from tests.test_industry_walk import example_panel

    data, base = example_panel()
    era = Era("earlier", "2001-01-01", data.index[610].date().isoformat(), data.index[-1].date().isoformat())
    plan = replace(
        CalibrationPlan.load(Study.load()), windows=(21, 14, 7), warmup=42, base_protocol=base.digest
    )
    out = tmp_path / "run"
    with patch("src.industry.calibration.load_archive", return_value={"value": data}):
        report = run_era(out, tmp_path / "mock.zip", base, plan, era, jobs=1, download=False)
    assert verify_era(out / "public", base, plan, era) == report
    raw = pd.read_parquet(out / "forecasts.parquet")
    assert raw.date.min() == data.index[568]
    assert report["panels"][0]["start"] == era.test_start
    assert report["panels"][1]["dates"] == 70
    assert (out / "refits.parquet").is_file()
    assert not (out / "public" / "forecasts.parquet").exists()
