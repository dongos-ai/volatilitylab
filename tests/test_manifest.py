"""Tests for the experiment manifest's regime label thresholds (``regimes.label_thresholds``).

Uses the real synthetic pipeline result cached by ``tests.test_reporting.build_result``. The cut
points are recomputed here independently from ``result.regime_features`` (the final regime fit
is trained on every regime-feature row), never copied from the implementation.
"""

from __future__ import annotations

import copy
import json

import numpy as np
import pandas as pd
import pytest

from src.pipeline import ResearchResult
from src.regimes.labeling import (
    DRAWDOWN_THRESHOLD,
    NEAR_HIGH_THRESHOLD,
    STRONG_TREND_THRESHOLD_ANNUAL,
    TREND_THRESHOLD_ANNUAL,
)
from src.reporting.manifest import build_manifest, dependency_versions
from tests.test_reporting import build_result

REGIME_COLUMNS = ["log_rv_20", "mom_20", "mom_60", "efficiency_60", "drawdown_252"]


@pytest.fixture(scope="module")
def result20() -> ResearchResult:
    return build_result(20)


def test_manifest_names_the_operating_system_but_not_its_build() -> None:
    import platform

    # Manifests are public downloads: the OS name is enough to reproduce a run; the exact build
    # (e.g. "Windows-11-10.0.26200-SP0") would only fingerprint the server.
    env = dependency_versions()
    assert env["python"] == platform.python_version()
    assert env["platform"] == (platform.system() or "unknown")
    assert env["platform"] != platform.platform()


def test_manifest_records_label_thresholds_as_strict_json(result20: ResearchResult) -> None:
    lt = result20.manifest["regimes"]["label_thresholds"]
    assert isinstance(lt, dict) and lt
    # Strict JSON (no NaN / Infinity) survives a round trip unchanged.
    assert json.loads(json.dumps(lt, allow_nan=False)) == lt
    # Same content as the regime result (the manifest adds nothing and drops nothing).
    assert lt == json.loads(json.dumps(result20.regimes.label_thresholds))
    # A rebuilt manifest carries the same block (build_manifest is a pure function of the result).
    assert build_manifest(result20)["regimes"]["label_thresholds"] == lt


def test_label_thresholds_recomputed_from_training_rows(result20: ResearchResult) -> None:
    lt = result20.manifest["regimes"]["label_thresholds"]
    train = result20.regime_features.loc[lt["train_start"]:lt["train_end"], REGIME_COLUMNS].dropna()
    assert len(train) == lt["n_train_rows"]
    assert pd.Timestamp(lt["train_start"]) == train.index[0]
    assert pd.Timestamp(lt["train_end"]) == train.index[-1]
    # Vol cut points: 20/40/60/80th percentiles (numpy linear interpolation) of the annualised
    # 20-session realised vol exp(log_rv_20) over those rows; efficiency: 25/75th percentiles.
    ann_vol = np.exp(train["log_rv_20"].to_numpy(dtype=float))
    np.testing.assert_allclose(lt["vol_cut_points"], np.quantile(ann_vol, [0.2, 0.4, 0.6, 0.8]), rtol=1e-12)
    np.testing.assert_allclose(lt["efficiency_cut_points"],
                               np.quantile(train["efficiency_60"].to_numpy(dtype=float), [0.25, 0.75]), rtol=1e-12)
    assert lt["vol_cut_points"] == sorted(lt["vol_cut_points"])
    # Fixed rule constants are reported with their values.
    assert lt["trend_threshold_annual"] == TREND_THRESHOLD_ANNUAL
    assert lt["strong_trend_threshold_annual"] == STRONG_TREND_THRESHOLD_ANNUAL
    assert lt["drawdown_threshold"] == DRAWDOWN_THRESHOLD
    assert lt["near_high_threshold"] == NEAR_HIGH_THRESHOLD
    # The rules as sentences are included for the audit trail.
    assert isinstance(lt["rules"], list) and lt["rules"] and all(isinstance(r, str) and r for r in lt["rules"])


def test_label_thresholds_non_finite_values_become_null(result20: ResearchResult) -> None:
    out = copy.copy(result20)
    regimes = copy.copy(result20.regimes)
    thresholds = copy.deepcopy(result20.regimes.label_thresholds)
    thresholds["characteristic_sd"] = {**thresholds["characteristic_sd"], "mom_20": float("nan")}
    regimes.label_thresholds = thresholds
    out.regimes = regimes
    lt = build_manifest(out)["regimes"]["label_thresholds"]
    assert lt["characteristic_sd"]["mom_20"] is None
    json.dumps(lt, allow_nan=False)


def test_label_thresholds_missing_is_an_empty_object(result20: ResearchResult) -> None:
    out = copy.copy(result20)
    regimes = copy.copy(result20.regimes)
    regimes.label_thresholds = {}
    out.regimes = regimes
    assert build_manifest(out)["regimes"]["label_thresholds"] == {}
