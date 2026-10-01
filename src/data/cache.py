"""Local Parquet cache of *raw standardised* provider frames.

Layout::

    {root}/{provider}/{TICKER}__{start}__{end}.parquet   # standard price frame, before cleaning
    {root}/{provider}/{TICKER}__{start}__{end}.json      # metadata

The metadata records at least ``provider``, ``provider_version``, ``retrieved_at`` (ISO-8601
UTC of the original download), ``requested_start``/``requested_end`` and a
``content_sha256`` integrity digest of the stored frame (see :func:`frame_digest`).
:mod:`src.data.loader` also stores the provider metadata (``currency``, ``exchange``,
``instrument_type``, ``exchange_timezone``, ``trading_period_start``/``_end``; ``null`` when not
reported) and treats an entry without a ``currency`` key -- written before these were recorded --
as a miss, so it is downloaded again once.

The cache key is the exact requested range, so a request ending "today" is a new key each
day. A hit returns the frame exactly as originally downloaded; refreshing is always an
explicit caller decision (``load_market_data(..., refresh=True)``). Any unreadable,
inconsistent or tampered entry (including metadata that belongs to a different key) is
treated as a miss and logged as a warning.

Concurrency: the web API runs research on a background worker thread, and any two threads of
one process can save the same key at the same time. Reads and writes are serialised by a
process-wide lock, and every write goes to a uniquely named temporary file that is then
``os.replace``-d into place, so readers never see a partial file. Across processes the
content digest still turns any mismatched Parquet/JSON pair into a miss.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
import uuid
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from src.data.validation import to_session_index

logger = logging.getLogger(__name__)

CACHE_FORMAT_VERSION = 1
REQUIRED_META_KEYS = ("provider", "provider_version", "retrieved_at", "requested_start", "requested_end")
_SAFE_COMPONENT = re.compile(r"[^A-Za-z0-9._-]")
#: Serialises cache reads and writes between the threads of one process.
_CACHE_LOCK = threading.RLock()


def frame_digest(df: pd.DataFrame) -> str:
    """Exact content digest used for cache integrity checks.

    sha256 of ``df.to_csv(float_format="%.17g", date_format="%Y-%m-%d", lineterminator="\\n")``.
    ``%.17g`` round-trips every float64 exactly, and formatting dates as text makes the digest
    independent of the index's datetime resolution (Parquet stores ``s`` as ``ms``).
    """
    text = df.to_csv(float_format="%.17g", date_format="%Y-%m-%d", lineterminator="\n")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _component(value: str) -> str:
    cleaned = _SAFE_COMPONENT.sub("_", value.strip())
    if not cleaned or cleaned in {".", ".."}:
        raise ValueError(f"Invalid cache path component {value!r}")
    return cleaned


def _write_atomic(path: Path, write: Any) -> None:
    """Write via a uniquely named temporary sibling then ``os.replace`` (no partial files).

    The temporary name contains the process id *and* a random UUID, so concurrent writers
    (threads of one process or separate processes) never share a temporary file.
    """
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        write(tmp)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:  # pragma: no cover - best effort cleanup
                logger.debug("Could not remove temporary cache file %s", tmp)


class ParquetCache:
    """Parquet + JSON cache of raw provider frames keyed by (provider, ticker, start, end)."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    # -- paths ---------------------------------------------------------------------------
    def _stem(self, provider: str, ticker: str, start: date, end: date) -> Path:
        folder = self.root / _component(provider)
        return folder / f"{_component(ticker)}__{start.isoformat()}__{end.isoformat()}"

    def paths(self, provider: str, ticker: str, start: date, end: date) -> tuple[Path, Path]:
        """Return ``(parquet_path, json_path)`` for a cache key."""
        stem = self._stem(provider, ticker, start, end)
        return stem.with_name(stem.name + ".parquet"), stem.with_name(stem.name + ".json")

    # -- API -----------------------------------------------------------------------------
    def load(self, provider: str, ticker: str, start: date, end: date) -> tuple[pd.DataFrame, dict] | None:
        """Return ``(frame, meta)`` for an exact key, or ``None`` on a miss or a bad entry.

        The entry must be internally consistent: the metadata's ``provider``,
        ``requested_start``/``requested_end`` (and ``ticker`` when recorded) must equal the
        key, and the frame must match the recorded ``content_sha256``.
        """
        with _CACHE_LOCK:
            return self._load_unlocked(provider, ticker, start, end)

    def _load_unlocked(self, provider: str, ticker: str, start: date, end: date) -> tuple[pd.DataFrame, dict] | None:
        data_path, meta_path = self.paths(provider, ticker, start, end)
        if not data_path.exists() or not meta_path.exists():
            logger.debug("Cache miss for %s/%s %s..%s", provider, ticker, start, end)
            return None
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if not isinstance(meta, dict):
                raise ValueError("metadata is not a JSON object")
            missing = [k for k in REQUIRED_META_KEYS if k not in meta]
            if missing:
                raise ValueError(f"metadata lacks keys {missing}")
            expected_key = {"provider": provider, "requested_start": start.isoformat(),
                            "requested_end": end.isoformat()}
            if "ticker" in meta:
                expected_key["ticker"] = ticker
            wrong = {k: meta.get(k) for k, v in expected_key.items() if meta.get(k) != v}
            if wrong:
                raise ValueError(f"metadata belongs to a different cache key {wrong}")
            frame = pd.read_parquet(data_path, engine="pyarrow")
            frame.index = to_session_index(frame.index)
            frame.attrs = {}
            expected = meta.get("content_sha256")
            if expected is not None and frame_digest(frame) != expected:
                raise ValueError("content digest mismatch (file modified or corrupted)")
        except Exception as exc:  # noqa: BLE001 - any unreadable entry is a miss
            logger.warning(
                "Ignoring unreadable cache entry %s (%s: %s); the data will be downloaded again.",
                data_path, type(exc).__name__, exc,
            )
            return None
        logger.info("Cache hit for %s/%s %s..%s (retrieved %s)", provider, ticker, start, end,
                    meta.get("retrieved_at"))
        return frame, meta

    def save(self, provider: str, ticker: str, start: date, end: date, df: pd.DataFrame, meta: dict) -> Path:
        """Store ``df`` (raw standardised frame) and ``meta``; overwrites an existing entry.

        ``provider``, ``requested_start``/``requested_end``, ``n_rows``, ``content_sha256``
        and ``cache_format_version`` are added to the stored metadata. Returns the Parquet path.
        """
        data_path, meta_path = self.paths(provider, ticker, start, end)
        data_path.parent.mkdir(parents=True, exist_ok=True)
        frame = df.copy()
        frame.attrs = {}
        frame.index = to_session_index(frame.index)
        stored_meta = dict(meta)
        stored_meta.update(
            {
                "provider": provider,
                "ticker": ticker,
                "requested_start": start.isoformat(),
                "requested_end": end.isoformat(),
                "n_rows": int(len(frame)),
                "content_sha256": frame_digest(frame),
                "cache_format_version": CACHE_FORMAT_VERSION,
            }
        )
        payload = json.dumps(stored_meta, indent=2, sort_keys=True, default=str)
        with _CACHE_LOCK:
            _write_atomic(data_path, lambda p: frame.to_parquet(p, engine="pyarrow"))
            _write_atomic(meta_path, lambda p: p.write_text(payload, encoding="utf-8"))
        logger.info("Cached %d rows for %s/%s at %s", len(frame), provider, ticker, data_path)
        return data_path

    def invalidate(self, provider: str, ticker: str) -> int:
        """Remove every cached file for ``(provider, ticker)``; return the number removed."""
        folder = self.root / _component(provider)
        if not folder.is_dir():
            return 0
        prefix = f"{_component(ticker)}__"
        removed = 0
        with _CACHE_LOCK:
            for path in folder.iterdir():
                if path.is_file() and path.name.startswith(prefix) and path.suffix in (".parquet", ".json"):
                    try:
                        path.unlink()
                        removed += 1
                    except OSError as exc:
                        logger.warning("Could not remove cache file %s: %s", path, exc)
        logger.info("Invalidated %d cache file(s) for %s/%s", removed, provider, ticker)
        return removed
