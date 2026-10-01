"""Lightweight SQLite experiment store (one row per research run).

The full experiment manifest is stored as JSON next to a few indexed summary columns, so the
UI can list past runs cheaply and reload any manifest. Every public method opens its own
connection and closes it before returning (``sqlite3``'s own context manager only commits or
rolls back; it does not close), which matters on Windows where an open handle locks the file.
The schema is created idempotently on construction; a database written before the analysis
tiers existed gets the ``tier`` and ``currency`` columns added in place (existing rows keep
``NULL``, which :meth:`ExperimentStore.list_runs` reports as a full analysis for ``tier``).
"""

from __future__ import annotations

import json
import logging
import sqlite3
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 2
SUMMARY_COLUMNS: tuple[str, ...] = (
    "run_id", "created_at", "ticker", "data_mode", "horizon", "model", "config_hash", "data_snapshot_sha256",
    "first_date", "last_date", "holdout_qlike_ml", "holdout_qlike_hist", "holdout_qlike_ewma",
    "verdict_vs_hist", "verdict_vs_ewma", "tier", "currency",
)
#: Columns added after schema version 1 (added in place to older databases).
ADDED_COLUMNS: dict[str, str] = {"tier": "TEXT", "currency": "TEXT"}
_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    created_at TEXT,
    ticker TEXT,
    data_mode TEXT,
    horizon INTEGER,
    model TEXT,
    config_hash TEXT,
    data_snapshot_sha256 TEXT,
    first_date TEXT,
    last_date TEXT,
    holdout_qlike_ml REAL,
    holdout_qlike_hist REAL,
    holdout_qlike_ewma REAL,
    verdict_vs_hist TEXT,
    verdict_vs_ewma TEXT,
    tier TEXT,
    currency TEXT,
    manifest_json TEXT
);
CREATE INDEX IF NOT EXISTS idx_runs_created_at ON runs (created_at);
"""


def _float_or_none(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if out == out and out not in (float("inf"), float("-inf")) else None


def summary_row(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """The indexed summary columns extracted from a manifest (see ``build_manifest``)."""
    run_id = manifest.get("run_id")
    if not run_id or not isinstance(run_id, str):
        raise ValueError("the manifest has no 'run_id'")
    data = manifest.get("data") or {}
    config = manifest.get("config") or {}
    horizon = config.get("horizon")
    fc = (manifest.get("forecasts") or {}).get(str(horizon), {}) if horizon is not None else {}
    head = ((fc.get("metrics") or {}).get("headline") or {}) if isinstance(fc, Mapping) else {}
    model = fc.get("model") if isinstance(fc, Mapping) else None
    tier = manifest.get("tier") or "full"   # manifests before version 1.1 are full analyses
    if tier == "basic":
        model = None                        # a basic analysis fits no model
    else:
        model = model or (config.get("model") or {}).get("model")
    return {
        "run_id": run_id,
        "created_at": manifest.get("created_at"),
        "ticker": data.get("ticker"),
        "data_mode": manifest.get("data_mode"),
        "horizon": int(horizon) if horizon is not None else None,
        "model": model,
        "config_hash": manifest.get("config_hash"),
        "data_snapshot_sha256": data.get("snapshot_sha256"),
        "first_date": data.get("first_date"),
        "last_date": data.get("last_date"),
        "holdout_qlike_ml": _float_or_none(head.get("holdout_qlike_ml")),
        "holdout_qlike_hist": _float_or_none(head.get("holdout_qlike_hist")),
        "holdout_qlike_ewma": _float_or_none(head.get("holdout_qlike_ewma")),
        "verdict_vs_hist": head.get("verdict_vs_hist"),
        "verdict_vs_ewma": head.get("verdict_vs_ewma"),
        "tier": tier,
        "currency": data.get("currency"),
    }


class ExperimentStore:
    """SQLite store of research runs at ``path`` (parent directories are created)."""

    def __init__(self, path: str | Path, timeout: float = 30.0) -> None:
        self.path = Path(path)
        self.timeout = float(timeout)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(_SCHEMA)
            have = {row[1] for row in conn.execute("PRAGMA table_info(runs)")}
            for name, kind in ADDED_COLUMNS.items():
                if name not in have:
                    conn.execute(f"ALTER TABLE runs ADD COLUMN {name} {kind}")
            conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Open, yield, commit (or roll back on error) and ALWAYS close the connection."""
        conn = sqlite3.connect(str(self.path), timeout=self.timeout)
        try:
            yield conn
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        finally:
            conn.close()

    def record_run(self, manifest: Mapping[str, Any]) -> str:
        """Insert or replace the run described by ``manifest``; returns its run id."""
        row = summary_row(manifest)
        row["manifest_json"] = json.dumps(manifest, ensure_ascii=False, default=str)
        cols = list(SUMMARY_COLUMNS) + ["manifest_json"]
        sql = f"INSERT OR REPLACE INTO runs ({', '.join(cols)}) VALUES ({', '.join('?' for _ in cols)})"
        with self._connect() as conn:
            conn.execute(sql, [row[c] for c in cols])
        logger.info("recorded run %s in %s", row["run_id"], self.path)
        return str(row["run_id"])

    def list_runs(self, limit: int = 50) -> pd.DataFrame:
        """Most recent runs first (by ``created_at``, then ``run_id``), without the manifest JSON."""
        limit = max(int(limit), 0)
        sql = (f"SELECT {', '.join(SUMMARY_COLUMNS)} FROM runs "
               "ORDER BY created_at DESC, run_id DESC LIMIT ?")
        with self._connect() as conn:
            rows = conn.execute(sql, (limit,)).fetchall()
        frame = pd.DataFrame(rows, columns=list(SUMMARY_COLUMNS))
        for col in ("holdout_qlike_ml", "holdout_qlike_hist", "holdout_qlike_ewma"):
            frame[col] = pd.to_numeric(frame[col], errors="coerce").astype(float)
        frame["horizon"] = pd.to_numeric(frame["horizon"], errors="coerce").astype("Int64")
        frame["tier"] = frame["tier"].fillna("full")   # rows recorded before the tiers existed
        return frame

    def get_manifest(self, run_id: str) -> dict[str, Any] | None:
        """The stored manifest of ``run_id`` or ``None``."""
        with self._connect() as conn:
            row = conn.execute("SELECT manifest_json FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if row is None or row[0] is None:
            return None
        return json.loads(row[0])

    def delete_run(self, run_id: str) -> bool:
        """Remove ``run_id``; True if a row was deleted."""
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM runs WHERE run_id = ?", (run_id,))
            deleted = cur.rowcount > 0
        return deleted

    def count(self) -> int:
        """Number of stored runs."""
        with self._connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0])


__all__ = ["ADDED_COLUMNS", "ExperimentStore", "SUMMARY_COLUMNS", "summary_row"]
