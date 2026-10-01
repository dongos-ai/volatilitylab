"""Analysis tiers in the API: what a run contains, and plain reasons for what it does not.

A run is a *full*, *short-history* or *basic* analysis (``ResearchResult.tier``, decided by the
pipeline from the usable history; docs/methodology.md, "Analysis tiers"). Views, charts, scenes
and exports that need a component the run does not have answer **404** with an
:class:`~src.api.models.ApiError` whose message explains, in plain words, what is missing and
why (for example "Model forecasts are not available in a basic analysis: a model can only be
tested honestly with about 558 sessions ..."), never an error dump.

Components (:func:`components`):

* ``model``     -- walk-forward forecasts and their evaluation (full and short);
* ``regimes``   -- the regime model (full; short when enough regime rows exist);
* ``importance``-- held-out feature importance (may be missing in a short analysis);
* ``backtest``  -- the volatility-targeting backtest (full; short when feasible);
* ``landscape`` -- at least :data:`MIN_LANDSCAPE_ROWS` sessions with every trailing-volatility
  window of the landscape defined (always for full / short).

Views (:func:`available_views`): basic -> ``overview``, ``notes``; short -> every view except
``regimes`` / ``backtest`` when those are missing; full -> every view.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from src.api.models import AnalysisTierInfo
from src.config import TIER_LABELS
from src.data.quality import trading_span

if TYPE_CHECKING:  # pragma: no cover
    from src.pipeline import ResearchResult

logger = logging.getLogger(__name__)

RUN_VIEWS: tuple[str, ...] = ("overview", "forecasts", "regimes", "importance", "backtest", "notes")
#: Component each view needs (views not listed are always available).
VIEW_NEEDS: dict[str, str] = {"forecasts": "model", "regimes": "regimes", "importance": "model",
                              "backtest": "backtest"}
#: Component each chart needs (charts not listed are always available).
CHART_NEEDS: dict[str, str] = {
    "recent_forecast": "model", "forecast": "model", "fold_metric": "model", "per_year": "model",
    "rolling_coverage": "model", "forecast_scatter": "model",
    "regime_price": "regimes", "regime_retrospective": "regimes", "regime_probability": "regimes",
    "regime_current_probabilities": "regimes", "regime_profile": "regimes", "regime_transitions": "regimes",
    "regime_scatter": "regimes",
    "vol_landscape_heatmap": "landscape",
    "importance_features": "importance", "importance_groups": "importance",
    "equity": "backtest", "drawdown": "backtest", "exposure": "backtest", "rolling_vol": "backtest",
    "annual_returns": "backtest", "cost_sensitivity": "backtest",
}
SCENE_NEEDS: dict[str, str] = {"volatility_landscape": "landscape", "regime_space": "regimes"}
#: Fewest landscape sessions (rows with every trailing window defined) worth drawing as a surface.
MIN_LANDSCAPE_ROWS = 20
LANDSCAPE_COLUMNS: tuple[str, ...] = ("rv_5", "rv_10", "rv_20", "rv_60")
UNAVAILABLE_TITLE = "Not available in this analysis"
BASIC_MODEL_LABEL = "No model (basic analysis)"
_WHAT: dict[str, str] = {
    "model": "Model forecasts and their test results are",
    "regimes": "Market regimes are",
    "importance": "Feature importance is",
    "backtest": "The backtest is",
    "landscape": "The volatility landscape is",
}


# ---------------------------------------------------------------------------------------
# Facts about a run
# ---------------------------------------------------------------------------------------
def tier_of(result: "ResearchResult") -> str:
    tier = str(getattr(result, "tier", None) or "full")
    return tier if tier in TIER_LABELS else "full"


def has_model(result: "ResearchResult") -> bool:
    """True for full and short analyses (a tested walk-forward model exists)."""
    return tier_of(result) != "basic" and bool(result.forecasts)


def tier_info(result: "ResearchResult") -> AnalysisTierInfo:
    """``AnalysisTierInfo`` of the run (``ResearchResult.tier_info``; rebuilt for results without it)."""
    info = dict(getattr(result, "tier_info", None) or {})
    if not info:
        from src.pipeline import tier_requirements

        tier = tier_of(result)
        first = result.prices.index[0].strftime("%Y-%m-%d") if len(result.prices) else ""
        info = {"tier": tier, "label": TIER_LABELS[tier], "sessions": int(len(result.prices)), "first_session": first,
                "explanation": "", "requirements": tier_requirements(result.config)}
    return AnalysisTierInfo.model_validate(info)


def effective_config(result: "ResearchResult") -> Any:
    """The configuration the models used: the short-history profile for a short analysis, the
    user's configuration otherwise (``result.config`` stays the user's, for cache keys and inputs)."""
    return getattr(result, "effective_config", None) or result.config


def model_label(result: "ResearchResult") -> str:
    """The model's display name, or :data:`BASIC_MODEL_LABEL` for a basic analysis."""
    from src.reporting import summary as rsummary

    return rsummary.model_label(result) if has_model(result) else BASIC_MODEL_LABEL


def computed_horizons(result: "ResearchResult") -> list[int]:
    """Horizons a run can show: the walk-forward horizons, or (basic) those with a typical move."""
    if has_model(result):
        return sorted(int(h) for h in result.forecasts)
    basic = getattr(result, "basic", None)
    moves = getattr(basic, "typical_moves", None) or {}
    horizons = sorted(int(h) for h in moves)
    return horizons or [int(result.config.horizon)]


def landscape_rows(result: "ResearchResult") -> int:
    """Sessions of ``result.features`` with every landscape window defined."""
    feats = result.features
    cols = [c for c in LANDSCAPE_COLUMNS if c in feats.columns]
    if len(cols) < len(LANDSCAPE_COLUMNS) or not len(feats):
        return 0
    return int(feats[cols].notna().all(axis=1).sum())


def components(result: "ResearchResult") -> set[str]:
    out: set[str] = set()
    if has_model(result):
        out.add("model")
    if getattr(result, "regimes", None) is not None:
        out.add("regimes")
    if getattr(result, "importance", None) is not None:
        out.add("importance")
    if getattr(result, "backtest", None) is not None:
        out.add("backtest")
    if landscape_rows(result) >= MIN_LANDSCAPE_ROWS:
        out.add("landscape")
    return out


def available_views(result: "ResearchResult") -> list[str]:
    have = components(result)
    return [v for v in RUN_VIEWS if VIEW_NEEDS.get(v) is None or VIEW_NEEDS[v] in have]


# ---------------------------------------------------------------------------------------
# Plain reasons
# ---------------------------------------------------------------------------------------
def _history(result: "ResearchResult", info: AnalysisTierInfo) -> str:
    since = f" since {info.first_session}" if info.first_session else ""
    return f"{result.ticker} has {info.sessions:,} usable daily sessions{since} (about {trading_span(info.sessions)})"


def _first_matching(items: Any, prefix: str) -> str | None:
    for item in items or []:
        text = str(item)
        if text.lower().startswith(prefix.lower()):
            return text
    return None


def missing_reason(result: "ResearchResult", need: str) -> str:
    """Plain-English reason why component ``need`` is missing from ``result``."""
    info = tier_info(result)
    what = _WHAT.get(need, "This part of the research is")
    tier = tier_of(result)
    if need == "landscape":
        rows = landscape_rows(result)
        return (f"{what} not shown: it needs at least {MIN_LANDSCAPE_ROWS} sessions with 60-session volatility, and "
                f"{result.ticker} has {rows} so far (60-session volatility needs 60 sessions of history first). "
                f"{_history(result, info)}.")
    if tier == "basic":
        req = info.requirements.short
        need_text = (f"a model can only be tested honestly with about {req:,} sessions (about {trading_span(req)}) of "
                     "history")
        if need == "regimes":
            need_text = (f"the regime model is only fitted in a full or short-history analysis, which needs about "
                         f"{req:,} sessions (about {trading_span(req)}) of history")
        elif need == "backtest":
            need_text = (f"it sizes positions with tested model forecasts, which need about {req:,} sessions (about "
                         f"{trading_span(req)}) of history")
        return f"{what} not available in a basic analysis: {need_text}; {_history(result, info)}."
    if need == "regimes":
        note = _first_matching(result.notes, "Market regimes are not included")
        return note or (f"{what} not available in this {info.label.lower()}: the regime model could not be fitted; "
                        f"{_history(result, info)}.")
    if need == "backtest":
        warning = _first_matching(result.warnings, "Backtest not available")
        return (warning + ("" if warning.endswith(".") else ".")) if warning else (
            f"{what} not available in this {info.label.lower()}: too few out-of-sample forecasts; "
            f"{_history(result, info)}.")
    if need == "importance":
        warning = _first_matching(result.warnings, "Feature importance not available")
        return warning or f"{what} not available for this run."
    return f"{what} not available in this {info.label.lower()}; {_history(result, info)}."


def explanation_extra(result: "ResearchResult") -> list[str]:
    """``[tier explanation]`` for :attr:`Message.extra` of an "unavailable" answer (empty if none)."""
    text = tier_info(result).explanation
    return [text] if text else []


def view_unavailable(result: "ResearchResult", view: str) -> str | None:
    """``None`` if ``view`` has content for ``result``, else the plain reason."""
    need = VIEW_NEEDS.get(view)
    if need is None or need in components(result):
        return None
    return missing_reason(result, "importance" if view == "importance" else need)


def chart_unavailable(result: "ResearchResult", chart_id: str) -> str | None:
    need = CHART_NEEDS.get(chart_id)
    if need is None or need in components(result):
        return None
    return missing_reason(result, need)


def scene_unavailable(result: "ResearchResult", scene_id: str) -> str | None:
    need = SCENE_NEEDS.get(scene_id)
    if need is None or need in components(result):
        return None
    return missing_reason(result, need)


__all__ = [
    "BASIC_MODEL_LABEL",
    "CHART_NEEDS",
    "LANDSCAPE_COLUMNS",
    "MIN_LANDSCAPE_ROWS",
    "RUN_VIEWS",
    "SCENE_NEEDS",
    "UNAVAILABLE_TITLE",
    "VIEW_NEEDS",
    "available_views",
    "chart_unavailable",
    "components",
    "computed_horizons",
    "effective_config",
    "explanation_extra",
    "has_model",
    "landscape_rows",
    "missing_reason",
    "model_label",
    "scene_unavailable",
    "tier_info",
    "tier_of",
    "view_unavailable",
]
