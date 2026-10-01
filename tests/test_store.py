"""Tests for the SQLite experiment store (tmp_path only; never touches the real artifact dir)."""

from __future__ import annotations

import copy
import json
import os
import sqlite3

import pytest

from src.reporting.store import SUMMARY_COLUMNS, ExperimentStore, summary_row
from tests.test_reporting import build_result


@pytest.fixture(scope="module")
def manifest() -> dict:
    return build_result(20).manifest


def _variant(manifest: dict, run_id: str, created_at: str, ticker: str = "SPY") -> dict:
    out = copy.deepcopy(manifest)
    out["run_id"] = run_id
    out["created_at"] = created_at
    out["data"]["ticker"] = ticker
    return out


def test_round_trip_and_summary_columns(tmp_path, manifest: dict) -> None:
    store = ExperimentStore(tmp_path / "nested" / "dir" / "exp.sqlite")
    assert (tmp_path / "nested" / "dir").is_dir()
    run_id = store.record_run(manifest)
    assert run_id == manifest["run_id"]
    runs = store.list_runs()
    assert list(runs.columns) == list(SUMMARY_COLUMNS) and "manifest_json" not in runs.columns
    row = runs.iloc[0]
    head = manifest["forecasts"]["20"]["metrics"]["headline"]
    assert row["run_id"] == manifest["run_id"] and row["ticker"] == "SPY"
    assert row["data_mode"] == "SYNTHETIC DEMO DATA" and int(row["horizon"]) == 20
    assert row["model"] == "gbm_qlike" and row["config_hash"] == manifest["config_hash"]
    assert row["data_snapshot_sha256"] == manifest["data"]["snapshot_sha256"]
    assert row["first_date"] == manifest["data"]["first_date"] and row["last_date"] == manifest["data"]["last_date"]
    assert row["holdout_qlike_ml"] == head["holdout_qlike_ml"]
    assert row["holdout_qlike_hist"] == head["holdout_qlike_hist"]
    assert row["holdout_qlike_ewma"] == head["holdout_qlike_ewma"]
    assert row["verdict_vs_hist"] == head["verdict_vs_hist"] and row["verdict_vs_ewma"] == head["verdict_vs_ewma"]
    assert store.get_manifest(run_id) == json.loads(json.dumps(manifest))


def test_insert_is_idempotent_and_replaces(tmp_path, manifest: dict) -> None:
    store = ExperimentStore(tmp_path / "exp.sqlite")
    store.record_run(manifest)
    store.record_run(manifest)
    assert store.count() == 1 and len(store.list_runs()) == 1
    changed = copy.deepcopy(manifest)
    changed["forecasts"]["20"]["metrics"]["headline"]["verdict_vs_ewma"] = "worse"
    store.record_run(changed)
    assert store.count() == 1
    assert store.list_runs().iloc[0]["verdict_vs_ewma"] == "worse"
    assert store.get_manifest(manifest["run_id"])["forecasts"]["20"]["metrics"]["headline"]["verdict_vs_ewma"] == "worse"


def test_ordering_newest_first_and_limit(tmp_path, manifest: dict) -> None:
    store = ExperimentStore(tmp_path / "exp.sqlite")
    runs = [
        _variant(manifest, "run-b", "2026-09-02T10:00:00Z", "AAPL"),
        _variant(manifest, "run-c", "2026-09-03T08:00:00Z", "MSFT"),
        _variant(manifest, "run-a", "2026-09-01T12:00:00Z", "QQQ"),
    ]
    for m in runs:
        store.record_run(m)
    listed = store.list_runs()
    assert listed["run_id"].tolist() == ["run-c", "run-b", "run-a"]
    assert listed["ticker"].tolist() == ["MSFT", "AAPL", "QQQ"]
    assert store.list_runs(limit=2)["run_id"].tolist() == ["run-c", "run-b"]
    assert store.list_runs(limit=0).empty


def test_get_missing_and_delete(tmp_path, manifest: dict) -> None:
    store = ExperimentStore(tmp_path / "exp.sqlite")
    assert store.get_manifest("does-not-exist") is None
    store.record_run(manifest)
    assert store.delete_run(manifest["run_id"]) is True
    assert store.delete_run(manifest["run_id"]) is False
    assert store.get_manifest(manifest["run_id"]) is None and store.count() == 0


def test_persistence_schema_idempotent_and_file_not_locked(tmp_path, manifest: dict) -> None:
    path = tmp_path / "exp.sqlite"
    ExperimentStore(path).record_run(manifest)
    again = ExperimentStore(path)            # schema creation must not fail or wipe data
    assert again.count() == 1
    with sqlite3.connect(path) as conn:      # independent reader sees the table
        cols = [r[1] for r in conn.execute("PRAGMA table_info(runs)")]
    conn.close()
    assert cols == list(SUMMARY_COLUMNS) + ["manifest_json"]
    os.remove(path)                          # fails on Windows if any connection were left open
    assert not path.exists()


def test_record_requires_run_id(tmp_path, manifest: dict) -> None:
    store = ExperimentStore(tmp_path / "exp.sqlite")
    bad = copy.deepcopy(manifest)
    del bad["run_id"]
    with pytest.raises(ValueError):
        store.record_run(bad)
    assert store.count() == 0
    minimal = summary_row({"run_id": "x", "config": {"horizon": 5, "model": {"model": "har_ridge"}}})
    assert minimal["horizon"] == 5 and minimal["model"] == "har_ridge" and minimal["holdout_qlike_ml"] is None
