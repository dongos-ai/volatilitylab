"""Watchlist / compare: request validation and row values (pure functions; no pipeline runs).

``POST /api/watchlist`` takes ``WatchlistRequest = {tickers, inputs}``. :func:`plan_rows` turns it
into one validated research configuration per ticker, or user-facing errors (422):

* Tickers are validated with :func:`src.data.validation.normalize_ticker` (trimmed and
  upper-cased only; a symbol is NEVER rewritten or substituted). Entries that are empty after
  trimming are ignored (a trailing comma in a pasted list); duplicates are removed after
  normalisation, keeping the first occurrence and the order. 1 to
  :data:`~src.api.jobs.MAX_WATCHLIST_TICKERS` different symbols are accepted.
* ``inputs`` is the research form (same validation as ``POST /api/runs``,
  :func:`src.api.forms.inputs_to_config`); its ``ticker`` is replaced by each row's symbol.

The numbers of a finished row come from :func:`src.reporting.glance.build_glance`, so they are
identical to ``GET /api/runs/{run_id}/glance`` for the row's run and horizon. Rows of different
analysis tiers can be mixed in one comparison: every row carries its ``tier`` and listing
``currency``; a basic-analysis row's ``forecast_vol`` is the simple EWMA estimate (the glance's
``outlook.source`` is ``"ewma"``), with no interval (``lower``/``upper`` null), no regime and the
evidence grade ``"unavailable"``.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from src.api import forms, tiers
from src.api.models import WatchlistRequest
from src.config import ResearchConfig
from src.data.errors import InvalidTickerError
from src.data.validation import normalize_ticker
from src.reporting.glance import build_glance

if TYPE_CHECKING:  # pragma: no cover
    from src.pipeline import ResearchResult

#: At most this many raw entries are read from a request (a guard against oversized payloads).
MAX_RAW_ENTRIES = 100
PLACEHOLDER_TICKER = "SPY"


def max_tickers() -> int:
    from src.api.jobs import MAX_WATCHLIST_TICKERS

    return MAX_WATCHLIST_TICKERS


def normalize_tickers(raw: Sequence[str]) -> tuple[list[str], list[str]]:
    """``(symbols, errors)``: validated, de-duplicated symbols in order, and one error per bad entry."""
    limit = max_tickers()
    if len(raw) > MAX_RAW_ENTRIES:
        return [], [f"Compare at most {limit} tickers at a time; the list has {len(raw)} entries."]
    symbols: list[str] = []
    errors: list[str] = []
    seen: set[str] = set()
    for i, entry in enumerate(raw, start=1):
        if not isinstance(entry, str) or not entry.strip():
            if not isinstance(entry, str):
                errors.append(f"Ticker {i}: expected text such as 'SPY'.")
            continue
        try:
            symbol = normalize_ticker(entry)
        except InvalidTickerError as exc:
            errors.append(f"Ticker {i}: {exc}")
            continue
        if symbol not in seen:
            seen.add(symbol)
            symbols.append(symbol)
    if not symbols and not errors:
        errors.append("Add at least one ticker symbol, for example SPY or AAPL.")
    if len(symbols) > limit:
        errors.append(f"Compare at most {limit} tickers at a time; got {len(symbols)} different symbols.")
    return symbols, errors


def _unique(items: Sequence[str]) -> list[str]:
    out: list[str] = []
    for item in items:
        if item not in out:
            out.append(item)
    return out


def plan_rows(request: WatchlistRequest, base: ResearchConfig | None = None, today: date | None = None
              ) -> tuple[list[tuple[str, ResearchConfig, list[str]]], list[str]]:
    """``(rows, errors)``: one ``(ticker, config, hints)`` per symbol, or every problem found at once."""
    symbols, errors = normalize_tickers(request.tickers)
    template_errors: list[str] = []
    rows: list[tuple[str, ResearchConfig, list[str]]] = []
    for symbol in symbols or [PLACEHOLDER_TICKER]:
        config, errs, hints = forms.inputs_to_config(request.inputs.model_copy(update={"ticker": symbol}),
                                                     base=base, today=today)
        template_errors += errs
        if symbols and config is not None:
            rows.append((symbol, config, list(hints)))
    errors = _unique(errors + template_errors)
    if errors:
        return [], errors
    return rows, []


def request_errors(exc: Any) -> list[str]:
    """User-facing messages for a pydantic ``ValidationError`` of a :class:`WatchlistRequest` body."""
    out: list[str] = []
    others: list[dict] = []
    for err in exc.errors():
        loc = [str(p) for p in err.get("loc", ()) if p not in ("body",)]
        if err.get("type") == "json_invalid":
            out.append("The request body is not valid JSON.")
        elif loc == ["inputs"]:  # the whole research form is missing or not an object
            out.append("Inputs: this field is required." if err.get("type") == "missing"
                       else f"Inputs: {err.get('msg', 'invalid value')}.")
        elif loc and loc[0] == "tickers":
            if err.get("type") == "missing":
                out.append("Tickers: this field is required.")
            else:
                where = f" (entry {int(loc[1]) + 1})" if len(loc) > 1 and loc[1].isdigit() else ""
                out.append(f"Tickers{where}: {err.get('msg', 'invalid value')}.")
        else:
            others.append(err)
    if others:  # the research form's fields: same messages as POST /api/runs
        out += forms.field_errors_from_validation(SimpleNamespace(errors=lambda: others))
    return out or ["The request body is not a valid watchlist request."]


def row_values(result: "ResearchResult", horizon: int) -> dict[str, Any]:
    """The WatchlistRow numbers of a finished run, taken from its glance summary, plus its analysis
    tier and listing currency."""
    g = build_glance(result, horizon)
    return {
        "tier": tiers.tier_of(result),
        "currency": getattr(result.data_meta, "currency", None),
        "is_synthetic": g.is_synthetic,
        "last_session": g.last_session,
        "last_close": g.expected_move.price_basis,
        "trailing_vol_20": g.outlook.trailing_vol_20,
        "forecast_vol": g.outlook.forecast_vol,
        "lower": g.outlook.lower,
        "upper": g.outlook.upper,
        "vol_level": g.outlook.level if g.outlook.forecast_percentile is not None else None,
        "forecast_percentile": g.outlook.forecast_percentile,
        "expected_move_pct": g.expected_move.sigma_pct,
        "regime_display": g.regime.display,
        "regime_probability": g.regime.probability,
        "evidence_grade": g.evidence.grade,
        "evidence_label": g.evidence.label,
    }


__all__ = ["MAX_RAW_ENTRIES", "normalize_tickers", "plan_rows", "request_errors", "row_values"]
