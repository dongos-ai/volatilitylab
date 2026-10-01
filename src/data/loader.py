"""Load, cache, clean and document one ticker's daily price history.

``load_market_data`` is the single entry point used by the research pipeline:

1. :func:`normalize_ticker` and :func:`validate_date_range` (``end=None`` -> today).
2. Cache lookup for the exact ``(provider, ticker, start, end)`` key unless
   ``refresh=True`` (synthetic data is regenerated deterministically and never cached).
   An entry written before provider metadata was recorded (its JSON has no ``currency`` key)
   is treated as a miss, so it is downloaded again once and then carries the metadata.
3. Otherwise ``provider.fetch``; the *raw* standardised frame is written to the cache
   together with ``provider``, ``provider_version``, ``retrieved_at`` (UTC), the range and the
   provider metadata (``currency``, ``exchange``, ``instrument_type``, ``exchange_timezone``,
   ``trading_period_start``, ``trading_period_end``; ``null`` when not reported).
4. :func:`clean_and_validate` -> clean frame + :class:`QualityReport`.
5. :class:`DataMeta` with a snapshot hash of the cleaned frame and the provider metadata.

Provider errors propagate unchanged (non-domain exceptions are wrapped in
:class:`DataProviderError`). This module **never** falls back to synthetic data.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone

import pandas as pd

from src.data.cache import ParquetCache
from src.data.errors import DataProviderError, ResearchError, TickerNotFoundError
from src.data.providers import PROVIDER_METADATA_KEYS, MarketDataProvider
from src.data.quality import QualityReport, clean_and_validate
from src.data.synthetic import SYNTHETIC_LABEL
from src.data.validation import normalize_ticker, validate_date_range

logger = logging.getLogger(__name__)

#: Coverage notes are added when data start/end this many calendar days inside the request.
COVERAGE_NOTE_DAYS = 7
#: Cache-metadata key whose absence marks an entry written before provider metadata existed.
CACHE_METADATA_MARKER = "currency"


@dataclass
class DataMeta:
    """Provenance of one loaded price history (recorded in the experiment manifest)."""

    ticker: str
    provider: str
    provider_version: str
    is_synthetic: bool
    retrieved_at: str            # ISO-8601 UTC of the original download (preserved on cache hits)
    requested_start: str
    requested_end: str
    first_date: str
    last_date: str
    n_rows: int
    adjustment: str              # human-readable adjustment convention
    snapshot_hash: str           # sha256 hex of the canonical cleaned frame
    from_cache: bool
    notes: list[str] = field(default_factory=list)
    # Provider metadata (None when not reported, and always None for synthetic data). Values are
    # passed on exactly as the provider reports them; nothing here changes a price.
    currency: str | None = None             # listing currency of the prices, e.g. "USD", "GBp" (pence), "JPY"
    exchange: str | None = None             # e.g. "NasdaqGS", "LSE"
    instrument_type: str | None = None      # provider's instrument type, e.g. "EQUITY", "ETF"
    exchange_timezone: str | None = None    # IANA zone, e.g. "America/New_York", "Europe/London"
    trading_period_start: str | None = None  # current regular session at retrieval (ISO-8601 with offset)
    trading_period_end: str | None = None

    def to_dict(self) -> dict:
        """JSON-serialisable dictionary (includes ``data_mode`` for synthetic data)."""
        out = asdict(self)
        out["data_mode"] = SYNTHETIC_LABEL if self.is_synthetic else "market"
        return out


def compute_snapshot_hash(df: pd.DataFrame) -> str:
    """sha256 hex of ``df.to_csv(float_format="%.10g", date_format="%Y-%m-%d", lineterminator="\\n")``.

    Ten significant digits make the hash insensitive to last-bit floating-point noise while
    still identifying the data snapshot used by a run.
    """
    text = df.to_csv(float_format="%.10g", date_format="%Y-%m-%d", lineterminator="\n")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def provider_metadata_of(source: dict | None) -> dict[str, str | None]:
    """The :data:`PROVIDER_METADATA_KEYS` of ``source`` (frame attrs or cache JSON) as ``str | None``."""
    source = source or {}
    out: dict[str, str | None] = {}
    for key in PROVIDER_METADATA_KEYS:
        value = source.get(key)
        text = "" if value is None else str(value).strip()
        out[key] = text or None
    return out


def _coverage_notes(clean: pd.DataFrame, start: date, end: date, ticker: str) -> list[str]:
    notes: list[str] = []
    first, last = clean.index[0].date(), clean.index[-1].date()
    if (first - start).days > COVERAGE_NOTE_DAYS:
        notes.append(
            f"Data for {ticker} begin on {first.isoformat()}, later than the requested start "
            f"{start.isoformat()}; the security may have been listed later or the provider's history "
            "may be shorter."
        )
    if (end - last).days > COVERAGE_NOTE_DAYS:
        notes.append(
            f"Data for {ticker} end on {last.isoformat()}, earlier than the requested end "
            f"{end.isoformat()}; the security may have been delisted or suspended, or the provider "
            "may not have published later sessions yet."
        )
    return notes


def _fetch(provider: MarketDataProvider, ticker: str, start: date, end: date) -> pd.DataFrame:
    try:
        raw = provider.fetch(ticker, start, end)
    except ResearchError:
        raise
    except Exception as exc:  # noqa: BLE001 - make unexpected provider failures readable
        logger.exception("Provider %s failed for %s", provider.name, ticker)
        raise DataProviderError(
            f"The data provider '{provider.name}' failed while loading {ticker} "
            f"({type(exc).__name__}: {exc}). No data was loaded and no substitute data was used."
        ) from exc
    if raw is not None and not isinstance(raw, pd.DataFrame):
        raise DataProviderError(
            f"The data provider '{provider.name}' returned {type(raw).__name__} instead of a price "
            f"table for {ticker}. No data was loaded and no substitute data was used."
        )
    if raw is None or len(raw) == 0:
        raise TickerNotFoundError(
            f"The data provider '{provider.name}' returned no observations for {ticker} between "
            f"{start.isoformat()} and {end.isoformat()}."
        )
    return raw


def load_market_data(
    ticker: str,
    start: str | date,
    end: str | date | None,
    provider: MarketDataProvider,
    cache: ParquetCache | None = None,
    refresh: bool = False,
    min_sessions: int = 1_300,
    today: date | None = None,
) -> tuple[pd.DataFrame, DataMeta, QualityReport]:
    """Return ``(clean_prices, meta, quality_report)`` for ``ticker`` over ``[start, end]``.

    Raises the provider's :class:`TickerNotFoundError` / :class:`DataProviderError`, and
    :class:`InsufficientHistoryError` / :class:`DataQualityError` from cleaning. Never
    substitutes another ticker and never falls back to synthetic data.
    """
    symbol = normalize_ticker(ticker)
    start_d, end_d, notes = validate_date_range(start, end, today=today)
    notes = list(notes)
    use_cache = cache is not None and not provider.is_synthetic

    hit = None
    legacy_hit = None       # an entry written before provider metadata was recorded
    if use_cache and not refresh:
        hit = cache.load(provider.name, symbol, start_d, end_d)
        if hit is not None and CACHE_METADATA_MARKER not in hit[1]:
            # Written before provider metadata (currency, exchange, ...) was recorded: download
            # once more so the listing currency is known; the new entry then carries it.
            logger.info("Cache entry for %s/%s %s..%s has no provider metadata; downloading again",
                        provider.name, symbol, start_d, end_d)
            legacy_hit, hit = hit, None

    fresh = None
    currency_unknown_note = None
    if hit is None:
        try:
            fresh = _fetch(provider, symbol, start_d, end_d)
        except ResearchError as exc:
            if legacy_hit is None:
                raise
            # Offline or rate-limited: the older cached copy is still the same provider's data.
            logger.warning("Re-download of %s for provider metadata failed (%s); using the cached copy",
                           symbol, type(exc).__name__)
            hit = legacy_hit
            currency_unknown_note = (
                f"Downloading {symbol} again to record its listing currency failed, so the previously cached "
                "data were used and the listing currency is unknown.")

    if hit is not None:
        raw, cached_meta = hit
        from_cache = True
        retrieved_at = str(cached_meta["retrieved_at"])
        provider_version = str(cached_meta.get("provider_version", "unknown"))
        adjustment = str(cached_meta.get("adjustment") or provider.adjustment)
        provider_meta = provider_metadata_of(cached_meta)
        notes.extend(str(n) for n in cached_meta.get("provider_notes", []) or [])
        notes.append(
            f"Loaded from the local cache; originally downloaded at {retrieved_at} (UTC). Sessions "
            "completed after that time are not included - use 'Refresh data' to download again."
        )
        if currency_unknown_note:
            notes.append(currency_unknown_note)
    else:
        raw = fresh
        from_cache = False
        retrieved_at = _utc_now_iso()
        provider_version = provider.version()
        adjustment = provider.adjustment
        provider_meta = provider_metadata_of(raw.attrs.get("provider_metadata"))
        provider_notes = [str(n) for n in raw.attrs.get("notes", []) or []]
        notes.extend(provider_notes)
        if use_cache:
            try:
                cache.save(
                    provider.name, symbol, start_d, end_d, raw,
                    {
                        "provider_version": provider_version,
                        "retrieved_at": retrieved_at,
                        "adjustment": adjustment,
                        "provider_notes": provider_notes,
                        **provider_meta,
                    },
                )
            except Exception as exc:  # noqa: BLE001 - a cache write failure must not stop research
                logger.warning("Could not write cache entry for %s: %s", symbol, exc)
                notes.append(f"The local data cache could not be written ({type(exc).__name__}); "
                             "the data were used without caching.")

    clean, report = clean_and_validate(raw, symbol, min_sessions, drop_placeholder_bars=not provider.is_synthetic)
    notes.extend(_coverage_notes(clean, start_d, end_d, symbol))
    if provider.is_synthetic:
        provider_meta = provider_metadata_of(None)   # simulated price units, no listing currency
        if not any(SYNTHETIC_LABEL in n for n in notes):
            notes.insert(0, f"{SYNTHETIC_LABEL}: simulated prices, not market observations.")
    elif provider.reports_metadata and provider_meta["currency"] is None and not currency_unknown_note:
        notes.append(f"The provider did not report the listing currency of {symbol}, so prices are shown "
                     "without a currency.")

    meta = DataMeta(
        ticker=symbol,
        provider=provider.name,
        provider_version=provider_version,
        is_synthetic=bool(provider.is_synthetic),
        retrieved_at=retrieved_at,
        requested_start=start_d.isoformat(),
        requested_end=end_d.isoformat(),
        first_date=clean.index[0].strftime("%Y-%m-%d"),
        last_date=clean.index[-1].strftime("%Y-%m-%d"),
        n_rows=int(len(clean)),
        adjustment=adjustment,
        snapshot_hash=compute_snapshot_hash(clean),
        from_cache=from_cache,
        notes=notes,
        **provider_meta,
    )
    logger.info("Loaded %s: %d sessions %s..%s (provider=%s, from_cache=%s)", symbol, meta.n_rows,
                meta.first_date, meta.last_date, meta.provider, from_cache)
    return clean, meta, report


__all__ = ["DataMeta", "compute_snapshot_hash", "load_market_data", "provider_metadata_of"]
