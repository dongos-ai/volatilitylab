"""The deliberately direct cross-check never delegates resampling to the main estimator."""

import numpy as np
import pandas as pd
import pytest

from scripts.check_inference import audit_scale_path, check_family, direct_means
from src.evaluation.paired import circular_means


@pytest.mark.parametrize("n,b", [(21, 1), (43, 42), (44, 22), (45, 45), (46, 11)])
def test_direct_indices_and_prefix_aggregation_match(n, b):
    x = np.random.default_rng(68).normal(size=(n, 3))
    np.testing.assert_allclose(direct_means(x, b, 303, 41), circular_means(x, b, 303, 41), atol=1e-14)


def test_ordered_holm_replay_handles_ties_and_detects_a_changed_conclusion():
    check_family([(0.3, 0.3), (0.01, 0.04), (0.01, 0.04), (0.08, 0.16)])
    with pytest.raises(AssertionError):
        check_family([(0.3, 0.3), (0.01, 0.01), (0.01, 0.04), (0.08, 0.16)])


def test_reference_path_uses_raw_ratios_and_respects_first_available_label():
    sample = pd.DataFrame({"actual": [1.0, 2.0, 1.0, 1.0, 2.0, 3.0, 2.0], "m": [1.0] * 7})
    result = audit_scale_path(sample, "m", 2, 3, 4)
    q = np.array([2.0, 2.0, 2.0])
    target = np.array([2.0, 3.0, 2.0])
    ratio = target**2 / q
    np.testing.assert_allclose(result[:, 0], ratio - np.log(ratio) - 1)
    np.testing.assert_allclose(result[:, 1], abs(target - np.sqrt(q)) * 100)
    np.testing.assert_allclose(result[:, 2], target**2)
    np.testing.assert_allclose(result[:, 3], q)


def test_replay_published_experiments_and_profile_both_paths(monkeypatch, capsys):
    import sys

    from scripts.check_inference import main

    monkeypatch.setattr(sys, "argv", ["check_inference.py", "--benchmark", "1"])
    main()
    output = capsys.readouterr().out
    assert "48 comparisons" in output
    assert "Maximum absolute error" in output
    assert "direct_means median" in output and "circular_means median" in output


@pytest.fixture
def small_ledger(monkeypatch, tmp_path):
    from dataclasses import asdict

    from scripts import check_inference
    from src.industry.audit import write_packet
    from src.industry.calibration import calibrate
    from tests.test_industry_calibration import sample

    frame, design, base, era = sample()
    summary, daily = calibrate(frame, base, design, era)
    folder = tmp_path / "evidence" / era.name
    write_packet(folder, summary, daily)
    monkeypatch.setattr(check_inference, "FOLLOWUP", tmp_path)
    run = tmp_path / "raw"
    (run / era.name).mkdir(parents=True)
    file = run / era.name / "forecasts.parquet"
    return frame, file, (run, era.name, asdict(design))


def test_streaming_crosscheck_is_order_independent_and_detects_score_drift(small_ledger):
    from scripts.check_inference import check_stream

    rows, file, args = small_ledger
    rows.sample(frac=1, random_state=12).to_parquet(file)
    check_stream(*args)
    rows.loc[rows.index[-1], "har_ridge"] *= 1.1
    rows.to_parquet(file)
    with pytest.raises(AssertionError):
        check_stream(*args)


@pytest.mark.parametrize("defect", ["name", "maturity", "extra", "warmup", "zero"])
def test_streaming_replay_requires_the_actual_scored_calendar(small_ledger, defect):
    from scripts.check_inference import check_stream

    rows, file, args = small_ledger
    if defect == "name":
        rows = rows.assign(industry=rows.industry.replace({"B": "Unknown"}))
    elif defect == "maturity":
        rows.loc[rows.index[-1], "label_date"] += pd.Timedelta(days=1)
    elif defect == "extra":
        rows = pd.concat([rows, rows.iloc[:1].assign(horizon=99)])
    elif defect == "warmup":
        rows.loc[rows.index[0], "label_date"] += pd.Timedelta(days=1)
    elif defect == "zero":
        rows.loc[rows.index[0], "gjr"] = 0
    rows.to_parquet(file)
    with pytest.raises(ValueError):
        check_stream(*args)
