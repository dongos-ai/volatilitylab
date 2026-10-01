"""Tests for src.data.cache.ParquetCache and src.data.loader.load_market_data."""

from __future__ import annotations

import hashlib
import json
import logging
import math
from datetime import date

import numpy as np
import pandas as pd
import pytest

import src.data.providers as providers_mod
import src.data.synthetic as synthetic_mod
from src.data.cache import ParquetCache, frame_digest
from src.data.errors import (
    DataProviderError,
    InsufficientHistoryError,
    InvalidDateRangeError,
    InvalidTickerError,
    TickerNotFoundError,
)
from src.data.loader import DataMeta, compute_snapshot_hash, load_market_data
from src.data.providers import MarketDataProvider, SyntheticProvider
from tests.conftest import make_price_frame

TODAY = date(2026, 9, 29)
START, END = "2020-01-01", "2026-09-29"


class FakeProvider(MarketDataProvider):
    """Returns pre-built frames in sequence and counts calls."""

    name = "fakeprov"
    is_synthetic = False
    adjustment = "fake adjustment convention"

    def __init__(self, *frames: pd.DataFrame, notes: list[str] | None = None) -> None:
        self.frames = list(frames)
        self.calls: list[tuple[str, date, date]] = []
        self.notes = notes or []

    def version(self) -> str:
        return "fake 1.0"

    def fetch(self, ticker: str, start: date, end: date) -> pd.DataFrame:
        self.calls.append((ticker, start, end))
        frame = self.frames[min(len(self.calls), len(self.frames)) - 1].copy()
        frame.attrs["notes"] = list(self.notes)
        return frame


class FailingProvider(MarketDataProvider):
    name = "failing"

    def __init__(self, exc: BaseException) -> None:
        self.exc = exc
        self.calls = 0

    def fetch(self, ticker: str, start: date, end: date) -> pd.DataFrame:
        self.calls += 1
        raise self.exc


@pytest.fixture
def frame() -> pd.DataFrame:
    return make_price_frame(n=400, start="2020-01-01", seed=1)


def _load(provider, cache=None, refresh=False, ticker="tick", min_sessions=100, **kw):
    return load_market_data(ticker, kw.pop("start", START), kw.pop("end", END), provider,
                            cache=cache, refresh=refresh, min_sessions=min_sessions, today=TODAY, **kw)


# ----------------------------------------------------------------------------- snapshot hash


def test_snapshot_hash_matches_hand_built_csv() -> None:
    df = pd.DataFrame({"close": [1.5, 2.25], "volume": [100.0, 200.0]},
                      index=pd.DatetimeIndex(["2024-01-02", "2024-01-03"], name="date"))
    # The canonical CSV written out by hand ("%.10g" prints 100.0 as "100"):
    expected_text = "date,close,volume\n2024-01-02,1.5,100\n2024-01-03,2.25,200\n"
    assert compute_snapshot_hash(df) == hashlib.sha256(expected_text.encode("utf-8")).hexdigest()


def test_snapshot_hash_uses_ten_significant_digits() -> None:
    df = pd.DataFrame({"close": [math.e, 1.0 / 3.0]},
                      index=pd.DatetimeIndex(["2024-01-02", "2024-01-03"], name="date"))
    # e = 2.718281828|459..., 10 significant digits -> "2.718281828" (next digit 4 rounds down);
    # 1/3 = 0.3333333333|33... -> "0.3333333333".
    expected_text = "date,close\n2024-01-02,2.718281828\n2024-01-03,0.3333333333\n"
    assert compute_snapshot_hash(df) == hashlib.sha256(expected_text.encode("utf-8")).hexdigest()


def test_snapshot_hash_stability_and_sensitivity(frame: pd.DataFrame) -> None:
    h = compute_snapshot_hash(frame)
    assert h == compute_snapshot_hash(frame.copy())
    as_seconds = frame.copy()
    as_seconds.index = as_seconds.index.as_unit("s")          # resolution does not matter
    assert compute_snapshot_hash(as_seconds) == h
    with_attrs = frame.copy()
    with_attrs.attrs["notes"] = ["x"]                           # attrs are not data
    assert compute_snapshot_hash(with_attrs) == h
    noisy = frame.copy()
    noisy["close"] = noisy["close"] * (1 + 1e-14)               # below 10 significant digits
    assert compute_snapshot_hash(noisy) == h
    changed = frame.copy()
    changed.iloc[100, changed.columns.get_loc("close")] *= 1.000001
    assert compute_snapshot_hash(changed) != h


def test_cache_digest_is_exact(frame: pd.DataFrame) -> None:
    noisy = frame.copy()
    noisy.iloc[5, noisy.columns.get_loc("close")] = np.nextafter(noisy["close"].iloc[5], np.inf)
    assert frame_digest(noisy) != frame_digest(frame)


# ----------------------------------------------------------------------------- cache primitives


def test_cache_round_trip_and_layout(tmp_path, frame: pd.DataFrame) -> None:
    cache = ParquetCache(tmp_path)
    s, e = date(2020, 1, 1), date(2021, 6, 30)
    path = cache.save("yfinance", "BRK.B", s, e, frame, {"provider_version": "v", "retrieved_at": "t"})
    assert path == tmp_path / "yfinance" / "BRK.B__2020-01-01__2021-06-30.parquet"
    assert path.with_suffix(".json").exists()
    loaded, meta = cache.load("yfinance", "BRK.B", s, e)
    pd.testing.assert_frame_equal(loaded, frame, check_freq=False, check_exact=True)
    assert loaded.index.unit == "us" and loaded.index.name == "date"
    assert meta["requested_start"] == "2020-01-01" and meta["requested_end"] == "2021-06-30"
    assert meta["provider"] == "yfinance" and meta["n_rows"] == len(frame)
    assert cache.load("yfinance", "BRK.B", s, date(2021, 7, 1)) is None     # exact-range key
    assert cache.load("synthetic", "BRK.B", s, e) is None                   # provider namespace


def test_invalidate_counts_files_and_respects_prefixes(tmp_path, frame: pd.DataFrame) -> None:
    cache = ParquetCache(tmp_path)
    meta = {"provider_version": "v", "retrieved_at": "t"}
    cache.save("yfinance", "BRK", date(2020, 1, 1), date(2021, 1, 1), frame, meta)
    cache.save("yfinance", "BRK", date(2019, 1, 1), date(2021, 1, 1), frame, meta)
    cache.save("yfinance", "BRK.B", date(2020, 1, 1), date(2021, 1, 1), frame, meta)
    assert cache.invalidate("yfinance", "BRK") == 4          # 2 ranges x (parquet + json)
    assert cache.load("yfinance", "BRK.B", date(2020, 1, 1), date(2021, 1, 1)) is not None
    assert cache.invalidate("yfinance", "NOPE") == 0
    assert cache.invalidate("never_used_provider", "BRK") == 0


@pytest.mark.parametrize("damage", ["garbage_parquet", "garbage_json", "tampered_data", "missing_json"])
def test_corrupted_cache_entry_is_a_miss(tmp_path, frame: pd.DataFrame, caplog, damage: str) -> None:
    cache = ParquetCache(tmp_path)
    s, e = date(2020, 1, 1), date(2021, 6, 30)
    parquet = cache.save("yfinance", "AAA", s, e, frame, {"provider_version": "v", "retrieved_at": "t"})
    meta_path = parquet.with_suffix(".json")
    if damage == "garbage_parquet":
        parquet.write_bytes(b"not a parquet file")
    elif damage == "garbage_json":
        meta_path.write_text("{ this is not json", encoding="utf-8")
    elif damage == "tampered_data":
        changed = frame.copy()
        changed["close"] *= 2
        changed.to_parquet(parquet)       # metadata digest no longer matches
    else:
        meta_path.unlink()
    with caplog.at_level(logging.WARNING, logger="src.data.cache"):
        assert cache.load("yfinance", "AAA", s, e) is None
    if damage != "missing_json":
        assert any("Ignoring unreadable cache entry" in r.message for r in caplog.records)


# ----------------------------------------------------------------------------- loader + cache


def test_first_load_downloads_and_caches_raw_frame(tmp_path, frame: pd.DataFrame) -> None:
    raw = pd.concat([frame, frame.iloc[[10]]])            # a duplicate row the cleaner removes
    raw.iloc[20, raw.columns.get_loc("close")] = np.nan   # an invalid row the cleaner removes
    provider = FakeProvider(raw, notes=["fake provider note"])
    cache = ParquetCache(tmp_path)
    clean, meta, report = _load(provider, cache)

    assert provider.calls == [("TICK", date(2020, 1, 1), date(2026, 9, 29))]  # normalised ticker
    assert meta.from_cache is False
    assert (report.n_raw, report.n_clean) == (401, 399)
    # the cache holds the RAW standardised frame (before cleaning), plus metadata
    parquet = tmp_path / "fakeprov" / "TICK__2020-01-01__2026-09-29.parquet"
    stored = pd.read_parquet(parquet)
    assert len(stored) == 401 and stored["close"].isna().sum() == 1
    stored_meta = json.loads(parquet.with_suffix(".json").read_text(encoding="utf-8"))
    for key in ("provider", "provider_version", "retrieved_at", "requested_start", "requested_end"):
        assert key in stored_meta
    assert stored_meta["provider"] == "fakeprov" and stored_meta["provider_version"] == "fake 1.0"
    assert stored_meta["retrieved_at"] == meta.retrieved_at
    assert stored_meta["provider_notes"] == ["fake provider note"]


def test_cache_hit_preserves_original_retrieval_time(tmp_path, frame: pd.DataFrame) -> None:
    provider = FakeProvider(frame)
    cache = ParquetCache(tmp_path)
    clean1, meta1, _ = _load(provider, cache)
    # Pretend the original download happened long ago; a hit must report THAT time.
    meta_path = tmp_path / "fakeprov" / "TICK__2020-01-01__2026-09-29.json"
    stored = json.loads(meta_path.read_text(encoding="utf-8"))
    stored["retrieved_at"] = "2020-02-03T04:05:06+00:00"
    meta_path.write_text(json.dumps(stored), encoding="utf-8")

    clean2, meta2, _ = _load(provider, cache)
    assert len(provider.calls) == 1                      # provider not called again
    assert meta2.from_cache is True
    assert meta2.retrieved_at == "2020-02-03T04:05:06+00:00"
    assert meta2.provider_version == "fake 1.0"
    pd.testing.assert_frame_equal(clean1, clean2, check_exact=True)
    assert meta1.snapshot_hash == meta2.snapshot_hash
    assert any("local cache" in n and "2020-02-03T04:05:06" in n for n in meta2.notes)


def test_refresh_bypasses_and_overwrites_cache(tmp_path, frame: pd.DataFrame) -> None:
    newer = frame.copy()
    newer["close"] = newer["close"] * 1.01               # e.g. history revised by a new dividend
    newer["open"] = newer["open"] * 1.01
    newer["high"] = newer["high"] * 1.01
    newer["low"] = newer["low"] * 1.01
    provider = FakeProvider(frame, newer)
    cache = ParquetCache(tmp_path)
    _, meta1, _ = _load(provider, cache)
    meta_path = tmp_path / "fakeprov" / "TICK__2020-01-01__2026-09-29.json"
    stored = json.loads(meta_path.read_text(encoding="utf-8"))
    stored["retrieved_at"] = "2020-02-03T04:05:06+00:00"
    meta_path.write_text(json.dumps(stored), encoding="utf-8")

    clean_r, meta_r, _ = _load(provider, cache, refresh=True)
    assert len(provider.calls) == 2 and meta_r.from_cache is False
    assert meta_r.retrieved_at != "2020-02-03T04:05:06+00:00"
    assert meta_r.snapshot_hash != meta1.snapshot_hash
    # the refreshed download overwrote the entry: a plain load now returns the new data
    clean_hit, meta_hit, _ = _load(provider, cache)
    assert len(provider.calls) == 2 and meta_hit.from_cache is True
    assert meta_hit.retrieved_at == meta_r.retrieved_at
    pd.testing.assert_frame_equal(clean_hit, clean_r, check_exact=True)


def test_corrupted_cache_triggers_redownload(tmp_path, frame: pd.DataFrame) -> None:
    provider = FakeProvider(frame)
    cache = ParquetCache(tmp_path)
    _load(provider, cache)
    (tmp_path / "fakeprov" / "TICK__2020-01-01__2026-09-29.parquet").write_bytes(b"\x00garbage")
    _, meta, _ = _load(provider, cache)
    assert len(provider.calls) == 2 and meta.from_cache is False
    _, meta3, _ = _load(provider, cache)                  # entry repaired by the re-download
    assert meta3.from_cache is True and len(provider.calls) == 2


def test_synthetic_data_is_never_cached(tmp_path) -> None:
    cache = ParquetCache(tmp_path)
    _, meta, _ = _load(SyntheticProvider(seed=7), cache, ticker="SPY", min_sessions=1000)
    _, meta2, _ = _load(SyntheticProvider(seed=7), cache, ticker="SPY", min_sessions=1000)
    assert not any(tmp_path.rglob("*.parquet"))
    assert meta.from_cache is False and meta2.from_cache is False
    assert meta.snapshot_hash == meta2.snapshot_hash


# ----------------------------------------------------------------------------- loader metadata


def test_data_meta_fields(frame: pd.DataFrame) -> None:
    provider = FakeProvider(frame, notes=["dividend adjustment unavailable (test)"])
    clean, meta, _ = _load(provider, ticker=" tick ")
    assert isinstance(meta, DataMeta)
    assert meta.ticker == "TICK" and meta.provider == "fakeprov" and meta.provider_version == "fake 1.0"
    assert meta.is_synthetic is False and meta.from_cache is False
    assert (meta.requested_start, meta.requested_end) == ("2020-01-01", "2026-09-29")
    assert meta.first_date == clean.index[0].strftime("%Y-%m-%d")
    assert meta.last_date == clean.index[-1].strftime("%Y-%m-%d")
    assert meta.n_rows == len(clean) == 400
    assert meta.adjustment == "fake adjustment convention"
    assert meta.snapshot_hash == compute_snapshot_hash(clean)
    assert "dividend adjustment unavailable (test)" in meta.notes
    assert pd.Timestamp(meta.retrieved_at).tz is not None       # ISO-8601 with UTC offset
    d = meta.to_dict()
    json.dumps(d)
    assert d["data_mode"] == "market"


def test_coverage_notes_for_late_start(frame: pd.DataFrame) -> None:
    # data start 2020-01-01 but the request starts 2016 -> "listed later" note;
    # data end ~2021-07 but the request ends 2026-09-29 -> "delisted/suspended" note
    _, meta, _ = _load(FakeProvider(frame), start="2016-01-01")
    assert any("later than the requested start" in n for n in meta.notes)
    assert any("earlier than the requested end" in n for n in meta.notes)


def test_synthetic_meta_is_labelled() -> None:
    _, meta, _ = _load(SyntheticProvider(seed=7), ticker="SPY", min_sessions=1000)
    assert meta.is_synthetic is True
    assert meta.adjustment == "Synthetic prices with no corporate actions (SYNTHETIC DEMO DATA)"
    assert meta.to_dict()["data_mode"] == "SYNTHETIC DEMO DATA"
    assert any("SYNTHETIC DEMO DATA" in n for n in meta.notes)


# ----------------------------------------------------------------------------- failures


@pytest.fixture
def synthetic_forbidden(monkeypatch):
    """Make any use of the synthetic generator fail loudly."""

    def _boom(*args, **kwargs):
        raise AssertionError("synthetic data must never be used as a fallback")

    monkeypatch.setattr(synthetic_mod, "generate_synthetic_ohlcv", _boom)
    monkeypatch.setattr(providers_mod, "generate_synthetic_ohlcv", _boom)
    monkeypatch.setattr(providers_mod.SyntheticProvider, "fetch", _boom)


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        (DataProviderError("network down; try again later"), DataProviderError),
        (TickerNotFoundError("no data for TICK"), TickerNotFoundError),
        (RuntimeError("unexpected bug in a custom provider"), DataProviderError),
    ],
)
def test_loader_never_falls_back_to_synthetic(tmp_path, synthetic_forbidden, exc, expected) -> None:
    provider = FailingProvider(exc)
    with pytest.raises(expected) as info:
        _load(provider, ParquetCache(tmp_path))
    assert provider.calls == 1
    assert "synthetic data must never" not in str(info.value)
    assert not any(tmp_path.rglob("*.parquet"))           # nothing cached on failure
    if isinstance(exc, RuntimeError):
        assert info.value.__cause__ is exc
        assert "no substitute data" in str(info.value)


def test_loader_treats_empty_provider_frame_as_not_found(frame: pd.DataFrame) -> None:
    with pytest.raises(TickerNotFoundError):
        _load(FakeProvider(frame.iloc[:0]))


def test_invalid_inputs_fail_before_calling_provider(frame: pd.DataFrame) -> None:
    provider = FakeProvider(frame)
    with pytest.raises(InvalidTickerError):
        _load(provider, ticker="^GSPC")
    with pytest.raises(InvalidDateRangeError):
        _load(provider, start="2026-01-01", end="2025-01-01")
    assert provider.calls == []


def test_insufficient_history_propagates_after_caching_raw(tmp_path, frame: pd.DataFrame) -> None:
    cache = ParquetCache(tmp_path)
    with pytest.raises(InsufficientHistoryError, match="400 usable daily sessions"):
        _load(FakeProvider(frame), cache, min_sessions=1300)
    assert (tmp_path / "fakeprov" / "TICK__2020-01-01__2026-09-29.parquet").exists()


def test_cache_write_failure_does_not_stop_loading(frame: pd.DataFrame, monkeypatch) -> None:
    cache = ParquetCache("unused")

    def _fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(cache, "save", _fail)
    monkeypatch.setattr(cache, "load", lambda *a, **k: None)
    clean, meta, _ = _load(FakeProvider(frame), cache)
    assert len(clean) == 400
    assert any("could not be written" in n for n in meta.notes)


# ----------------------------------------------------------------------------- review additions


def test_concurrent_saves_of_one_key_from_threads(tmp_path) -> None:
    # The web API runs research on worker threads of ONE process, so two threads can
    # save the same key simultaneously. A temp file named only by the process id was shared
    # between those threads (PermissionError / FileNotFoundError on Windows).
    import threading

    cache = ParquetCache(tmp_path)
    frames = [make_price_frame(n=1500, seed=i) for i in range(6)]
    key = ("yfinance", "SPY", date(2016, 1, 1), date(2026, 9, 29))
    errors: list[str] = []
    barrier = threading.Barrier(len(frames))

    def work(i: int) -> None:
        try:
            barrier.wait()
            for _ in range(3):
                cache.save(*key, frames[i], {"provider_version": "v", "retrieved_at": f"t{i}"})
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{type(exc).__name__}: {exc}")

    threads = [threading.Thread(target=work, args=(i,)) for i in range(len(frames))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    loaded, meta = cache.load(*key)
    winner = int(meta["retrieved_at"][1:])                     # parquet and json from the SAME save
    pd.testing.assert_frame_equal(loaded, frames[winner], check_freq=False, check_exact=True)
    assert not list((tmp_path / "yfinance").glob(".*.tmp"))    # no temp files left behind


def test_entry_copied_under_another_key_is_a_miss(tmp_path, frame: pd.DataFrame, caplog) -> None:
    # A file renamed/copied to another key must not be served as that key's data (the digest
    # alone cannot detect it because the content itself is intact).
    cache = ParquetCache(tmp_path)
    s, e = date(2020, 1, 1), date(2021, 6, 30)
    src_parquet, src_json = cache.paths("yfinance", "AAA", s, e)
    cache.save("yfinance", "AAA", s, e, frame, {"provider_version": "v", "retrieved_at": "t"})
    for other in [("BBB", s, e), ("AAA", date(2019, 1, 1), e), ("AAA", s, date(2021, 7, 1))]:
        dst_parquet, dst_json = cache.paths("yfinance", *other)
        dst_parquet.write_bytes(src_parquet.read_bytes())
        dst_json.write_bytes(src_json.read_bytes())
        with caplog.at_level(logging.WARNING, logger="src.data.cache"):
            assert cache.load("yfinance", *other) is None, other
    assert any("different cache key" in r.message for r in caplog.records)
    assert cache.load("yfinance", "AAA", s, e) is not None   # the genuine entry still hits


def test_failed_refresh_raises_and_keeps_old_entry(tmp_path, frame: pd.DataFrame, synthetic_forbidden) -> None:
    cache = ParquetCache(tmp_path)
    _, meta1, _ = _load(FakeProvider(frame), cache)
    failing = FailingProvider(DataProviderError("rate limited; try again later"))
    failing.name = "fakeprov"                                   # same cache namespace
    # refresh=True must NOT quietly serve the cached copy (or synthetic data) when the
    # download fails: the user asked for new data and must see the failure.
    with pytest.raises(DataProviderError, match="rate limited"):
        _load(failing, cache, refresh=True)
    assert failing.calls == 1
    # the previous entry is untouched and still usable by an ordinary load
    _, meta2, _ = _load(failing, cache)
    assert failing.calls == 1 and meta2.from_cache is True
    assert (meta2.retrieved_at, meta2.snapshot_hash) == (meta1.retrieved_at, meta1.snapshot_hash)


def test_non_dataframe_provider_result_is_a_provider_error() -> None:
    class Weird(MarketDataProvider):
        name = "weird"

        def fetch(self, ticker, start, end):
            return [1, 2, 3]

    with pytest.raises(DataProviderError, match="instead of a price table"):
        _load(Weird())


def test_fresh_and_cached_loads_return_identical_frames(tmp_path, frame: pd.DataFrame) -> None:
    provider = FakeProvider(frame, notes=["a provider note"])
    cache = ParquetCache(tmp_path)
    clean1, meta1, _ = _load(provider, cache)
    clean2, meta2, _ = _load(provider, cache)
    assert (meta1.from_cache, meta2.from_cache) == (False, True)
    pd.testing.assert_frame_equal(clean1, clean2, check_exact=True)
    assert clean1.attrs == clean2.attrs == {}                  # notes live in DataMeta only
    assert "a provider note" in meta1.notes and "a provider note" in meta2.notes
    assert clean1.index.unit == clean2.index.unit == "us"
