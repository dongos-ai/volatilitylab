"""Chart registry: every :data:`~src.api.models.ChartId` mapped to a Plotly builder.

Each builder calls :mod:`src.visualization.charts` (or :mod:`src.api.figures`) with exactly the
inputs the former interface passed, including the display settings:

* ``window`` slices price, forecast and regime charts only (never backtest charts), exactly
  like ``state.window_start`` / ``state.slice_window``: pure display slicing, nothing recomputed;
* ``log`` affects the price and equity charts;
* ``baselines`` affects the forecast charts;
* ``retrospective`` is the display toggle of the retrospective regime chart (the chart is served
  when the run has a retrospective fit; the frontend requests it only when the toggle is on).

Backtest legends use :data:`STRATEGY_DISPLAY_LABELS` (:func:`strategy_labels`), the plain display
names keyed by strategy key; the keys, the traces and every number are unchanged.

The height overrides of the former UI are kept. Synthetic runs get the former UI's post-processing:
"Observed" labels renamed "Simulated" (:func:`relabel_simulated`) and the SYNTHETIC DEMO DATA
watermark (:func:`src.visualization.charts.mark_synthetic`). The response body is ``fig.to_json()``
unchanged, so no number is re-encoded.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeVar

import pandas as pd
import plotly.graph_objects as go

from src.api import figures, scenes, tiers
from src.reporting import summary as rsummary
from src.visualization import charts

if TYPE_CHECKING:  # pragma: no cover
    from src.pipeline import ResearchResult

logger = logging.getLogger(__name__)

WINDOW_CHOICES: tuple[str, ...] = ("All", "5y", "2y", "1y")
_WINDOW_YEARS: dict[str, int] = {"5y": 5, "2y": 2, "1y": 1}
STRATEGIES: tuple[str, ...] = ("buy_hold", "vt_hist", "vt_ml")
#: Reader-facing strategy names used by every API view, table and chart legend (display text only;
#: the keys stay ``buy_hold``, ``vt_hist`` and ``vt_ml``). Plain words first, and no wording that could
#: read as a trading instruction: the constant full-weight benchmark is "always invested".
STRATEGY_DISPLAY_LABELS: dict[str, str] = {
    "buy_hold": "Always invested (benchmark)",
    "vt_hist": "Volatility target · historical-vol sizing",
    "vt_ml": "Volatility target · model-forecast sizing",
}
FOLD_METRICS: tuple[str, ...] = ("qlike", "mae", "rmse")
COST_METRICS: tuple[str, ...] = ("sharpe", "cagr", "total_cost")
SEGMENTS: tuple[str, ...] = ("holdout", "dev")
RECENT_FORECAST_YEARS = 1
DEFAULT_TOP_N = 15


class ChartError(Exception):
    """A chart request that cannot be served (``status`` 400 for bad parameters, 404 for absent data).

    ``kind`` is the message kind of the :class:`~src.api.models.ApiError` (``"info"`` for a chart
    that simply does not exist in this tier of analysis, with the plain reason as ``text``).
    """

    def __init__(self, status: int, title: str, text: str, kind: str = "error",
                 extra: list[str] | None = None) -> None:
        super().__init__(text)
        self.status = int(status)
        self.title = title
        self.text = text
        self.kind = kind
        self.extra = list(extra or [])


@dataclass(frozen=True)
class ChartParams:
    """Validated chart parameters plus display settings (``None`` = the chart's default)."""

    horizon: int | None = None
    metric: str | None = None
    segment: str | None = None
    top_n: int | None = None
    window: str = "All"
    log: bool = False
    baselines: bool = True
    retrospective: bool = False

    def cache_key(self) -> tuple[Any, ...]:
        return (self.horizon, self.metric, self.segment, self.top_n, self.window, self.log, self.baselines,
                self.retrospective)


# ---------------------------------------------------------------------------------------
# Display helpers (same behaviour as in the former interface)
# ---------------------------------------------------------------------------------------
def window_start(last: Any, window: str) -> pd.Timestamp | None:
    """First date shown for a chart window ending at ``last`` (``None`` for "All")."""
    if window not in WINDOW_CHOICES:
        raise ValueError(f"window must be one of {WINDOW_CHOICES}, got {window!r}")
    years = _WINDOW_YEARS.get(window)
    if years is None or last is None:
        return None
    return pd.Timestamp(last) - pd.DateOffset(years=years)


FrameT = TypeVar("FrameT", pd.DataFrame, pd.Series)


def slice_window(obj: FrameT | None, start: pd.Timestamp | None) -> FrameT | None:
    """Rows of a date-indexed frame/series on or after ``start`` (unchanged when ``start`` is None)."""
    if obj is None or start is None or len(obj) == 0:
        return obj
    return obj.loc[obj.index >= start]


def in_range(ts: object, index: pd.Index) -> bool:
    """True if ``ts`` lies within the first and last entries of a (sorted) date index."""
    if ts is None or len(index) == 0:
        return False
    try:
        t = pd.Timestamp(ts)
    except (TypeError, ValueError):
        return False
    return bool(index[0] <= t <= index[-1])


_OBSERVED_WORD = re.compile(r"\b([Oo])bserved\b")


def _simulated(text: Any) -> Any:
    if not isinstance(text, str):
        return text
    return _OBSERVED_WORD.sub(lambda m: "Simulated" if m.group(1) == "O" else "simulated", text)


def relabel_simulated(fig: go.Figure) -> go.Figure:
    """Replace "Observed" with "Simulated" in a figure's title, trace names and axis titles (in place).

    The chart builders call historical prices and realised volatility "Observed"; on a SYNTHETIC
    DEMO DATA run those series come from a simulator, so the visible labels must say so.
    """
    title = fig.layout.title
    if title is not None and title.text:
        title.text = _simulated(title.text)
    if title is not None and title.subtitle is not None and title.subtitle.text:
        title.subtitle.text = _simulated(title.subtitle.text)
    for trace in fig.data:
        if getattr(trace, "name", None):
            trace.name = _simulated(trace.name)
        if getattr(trace, "hovertemplate", None):
            trace.hovertemplate = _simulated(trace.hovertemplate)
    for axis in list(fig.select_xaxes()) + list(fig.select_yaxes()):
        if axis.title is not None and axis.title.text:
            axis.title.text = _simulated(axis.title.text)
    return fig


def finish(fig: go.Figure, result: "ResearchResult", height: int | None = None) -> go.Figure:
    """The former ``components.show_chart`` post-processing (height override, synthetic labelling)."""
    if height is not None:
        fig.update_layout(height=height)
    if result.is_synthetic:
        relabel_simulated(fig)
        charts.mark_synthetic(fig)
    return fig


# ---------------------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------------------
def _horizon(result: "ResearchResult", p: ChartParams, horizons: list[int] | None = None) -> int:
    h = int(result.config.horizon if p.horizon is None else p.horizon)
    available = sorted(result.forecasts) if horizons is None else horizons
    if h not in available:
        raise ChartError(400, "Invalid chart parameter",
                         f"horizon {h} was not computed in this run (available: {available}).")
    return h


def _start(result: "ResearchResult", p: ChartParams) -> pd.Timestamp | None:
    return window_start(result.last_session, p.window)


def _price(result: "ResearchResult", p: ChartParams) -> tuple[go.Figure, int | None]:
    fig = charts.price_chart(slice_window(result.prices, _start(result, p)), log_scale=p.log,
                             title="Simulated adjusted close" if result.is_synthetic else None,
                             y_unit=rsummary.price_unit(result))
    return fig, 340


def _recent_forecast(result: "ResearchResult", p: ChartParams) -> tuple[go.Figure, int | None]:
    h = _horizon(result, p)
    wf = result.forecasts[h]
    recent_start = window_start(wf.predictions.index[-1], "1y") if len(wf.predictions) else None
    pred = slice_window(wf.predictions, recent_start)
    holdout = wf.holdout_start if pred is not None and in_range(wf.holdout_start, pred.index) else None
    fig = charts.forecast_chart(pred, wf.latest, holdout, h, show_baselines=p.baselines,
                                coverage=result.config.model.interval_coverage)
    return fig, 400


def _forecast(result: "ResearchResult", p: ChartParams) -> tuple[go.Figure, int | None]:
    h = _horizon(result, p)
    wf = result.forecasts[h]
    pred = slice_window(wf.predictions, _start(result, p))
    holdout = wf.holdout_start if pred is not None and in_range(wf.holdout_start, pred.index) else None
    fig = charts.forecast_chart(pred, wf.latest, holdout, h, show_baselines=p.baselines,
                                coverage=result.config.model.interval_coverage)
    return fig, None


def _fold_metric(result: "ResearchResult", p: ChartParams) -> tuple[go.Figure, int | None]:
    h = _horizon(result, p)
    metric = p.metric or "qlike"
    if metric not in FOLD_METRICS:
        raise ChartError(400, "Invalid chart parameter", f"metric must be one of {', '.join(FOLD_METRICS)} for this "
                                                         f"chart, got {metric!r}.")
    fig = charts.fold_metric_chart(result.evaluations[h].per_fold, metric, dev_tuned=rsummary.was_tuned(result, h))
    return fig, None


def _per_year(result: "ResearchResult", p: ChartParams) -> tuple[go.Figure, int | None]:
    h = _horizon(result, p)
    return charts.per_year_chart(result.evaluations[h].per_year), None


def _rolling_coverage(result: "ResearchResult", p: ChartParams) -> tuple[go.Figure, int | None]:
    h = _horizon(result, p)
    segment = p.segment or "holdout"
    if segment not in SEGMENTS:
        raise ChartError(400, "Invalid chart parameter", f"segment must be 'holdout' or 'dev', got {segment!r}.")
    ev = result.evaluations[h]
    diag = ev.holdout_intervals if segment == "holdout" else ev.dev_intervals
    return charts.rolling_coverage_chart(diag.rolling_coverage, diag.nominal, window=diag.window), None


def _forecast_scatter(result: "ResearchResult", p: ChartParams) -> tuple[go.Figure, int | None]:
    h = _horizon(result, p)
    return charts.forecast_scatter(result.forecasts[h].predictions, "holdout"), 460


def _regime_price(result: "ResearchResult", p: ChartParams) -> tuple[go.Figure, int | None]:
    rg = result.regimes
    start = _start(result, p)
    fig = charts.regime_price_chart(slice_window(result.prices, start), slice_window(rg.assignments, start),
                                    dict(rg.labels), retrospective=False, y_unit=rsummary.price_unit(result))
    return fig, None


def _regime_retrospective(result: "ResearchResult", p: ChartParams) -> tuple[go.Figure, int | None]:
    rg = result.regimes
    if rg.retrospective is None or rg.retrospective.empty:
        raise ChartError(404, "Not available",
                         "No retrospective fit was computed in this run (regime.include_retrospective is off).")
    start = _start(result, p)
    fig = charts.regime_price_chart(slice_window(result.prices, start), slice_window(rg.retrospective["state"], start),
                                    dict(rg.labels), retrospective=True, y_unit=rsummary.price_unit(result))
    return fig, None


def _regime_probability(result: "ResearchResult", p: ChartParams) -> tuple[go.Figure, int | None]:
    rg = result.regimes
    return charts.regime_probability_chart(slice_window(rg.probabilities, _start(result, p)), dict(rg.labels)), None


def _regime_current_probabilities(result: "ResearchResult", p: ChartParams) -> tuple[go.Figure, int | None]:
    rg = result.regimes
    cur = rg.current or {}
    return figures.state_probability_figure(cur.get("probabilities") or {}, dict(rg.labels)), None


def _regime_profile(result: "ResearchResult", p: ChartParams) -> tuple[go.Figure, int | None]:
    return charts.regime_profile_chart(result.regimes.profiles), None


def _regime_transitions(result: "ResearchResult", p: ChartParams) -> tuple[go.Figure, int | None]:
    rg = result.regimes
    if rg.transitions is None or rg.transitions.empty:
        raise ChartError(404, "Not available", (
            f"Transition statistics are not shown: they need at least {result.config.regime.min_transition_obs} "
            "consecutive out-of-sample state observations, and this run has fewer."))
    return charts.transition_heatmap(rg.transitions, dict(rg.labels)), None


def _regime_scatter(result: "ResearchResult", p: ChartParams) -> tuple[go.Figure, int | None]:
    return figures.regime_scatter(scenes.regime_space(result)), None


def _vol_landscape_heatmap(result: "ResearchResult", p: ChartParams) -> tuple[go.Figure, int | None]:
    h = _horizon(result, p, tiers.computed_horizons(result))
    return figures.vol_landscape_heatmap(scenes.volatility_landscape(result, h)), None


def _importance(result: "ResearchResult", p: ChartParams, groups: bool) -> tuple[go.Figure, int | None]:
    imp = result.importance
    if imp is None:
        raise ChartError(404, "Not available", "Feature importance is not available for this run.")
    if groups:
        return charts.importance_chart(imp.group_table, label_col="group"), 340
    top_n = DEFAULT_TOP_N if p.top_n is None else int(p.top_n)
    if not 1 <= top_n <= 100:
        raise ChartError(400, "Invalid chart parameter", f"top_n must be between 1 and 100, got {top_n}.")
    return charts.importance_chart(imp.table, top_n=top_n), None


def strategy_labels(bt: Any) -> dict[str, str]:
    """Display names of the backtest's strategies: the run's stored labels with the plain
    :data:`STRATEGY_DISPLAY_LABELS` taking precedence for the known keys."""
    return {**dict(getattr(bt, "labels", None) or {}), **STRATEGY_DISPLAY_LABELS}


def _net(result: "ResearchResult") -> dict[str, Any]:
    return {k: v for k, v in result.backtest.net.items() if k in STRATEGIES}


def _equity(result: "ResearchResult", p: ChartParams) -> tuple[go.Figure, int | None]:
    bt = result.backtest
    equities = {k: r.daily["equity"] for k, r in _net(result).items()}
    return charts.equity_chart(equities, strategy_labels(bt), holdout_start=bt.holdout_start, log_scale=p.log,
                               y_unit=rsummary.price_unit(result)), None


def _drawdown(result: "ResearchResult", p: ChartParams) -> tuple[go.Figure, int | None]:
    equities = {k: r.daily["equity"] for k, r in _net(result).items()}
    return charts.drawdown_chart(equities, strategy_labels(result.backtest)), 320


def _exposure(result: "ResearchResult", p: ChartParams) -> tuple[go.Figure, int | None]:
    exposure = {k: (r.daily["exposure"] if "exposure" in r.daily.columns else r.daily["weight"])
                for k, r in _net(result).items()}
    return charts.exposure_chart(exposure, strategy_labels(result.backtest)), 320


def _rolling_vol(result: "ResearchResult", p: ChartParams) -> tuple[go.Figure, int | None]:
    bt = result.backtest
    returns = {k: r.daily["daily_return"] for k, r in _net(result).items()}
    target = float(bt.assumptions.get("target_vol", result.config.backtest.target_vol))
    return charts.rolling_vol_chart(returns, strategy_labels(bt), target), None


def _annual_returns(result: "ResearchResult", p: ChartParams) -> tuple[go.Figure, int | None]:
    return charts.annual_returns_chart(result.backtest.annual_returns, strategy_labels(result.backtest)), None


def _cost_sensitivity(result: "ResearchResult", p: ChartParams) -> tuple[go.Figure, int | None]:
    metric = p.metric or "sharpe"
    if metric not in COST_METRICS:
        raise ChartError(400, "Invalid chart parameter", f"metric must be one of {', '.join(COST_METRICS)} for this "
                                                         f"chart, got {metric!r}.")
    bt = result.backtest
    cs = bt.cost_sensitivity.reset_index() if bt.cost_sensitivity is not None else None
    return charts.cost_sensitivity_chart(cs, metric=metric, labels=strategy_labels(bt)), None


Builder = Callable[["ResearchResult", ChartParams], tuple[go.Figure, "int | None"]]

BUILDERS: dict[str, Builder] = {
    "price": _price,
    "recent_forecast": _recent_forecast,
    "forecast": _forecast,
    "fold_metric": _fold_metric,
    "per_year": _per_year,
    "rolling_coverage": _rolling_coverage,
    "forecast_scatter": _forecast_scatter,
    "regime_price": _regime_price,
    "regime_retrospective": _regime_retrospective,
    "regime_probability": _regime_probability,
    "regime_current_probabilities": _regime_current_probabilities,
    "regime_profile": _regime_profile,
    "regime_transitions": _regime_transitions,
    "regime_scatter": _regime_scatter,
    "vol_landscape_heatmap": _vol_landscape_heatmap,
    "importance_features": lambda r, p: _importance(r, p, groups=False),
    "importance_groups": lambda r, p: _importance(r, p, groups=True),
    "equity": _equity,
    "drawdown": _drawdown,
    "exposure": _exposure,
    "rolling_vol": _rolling_vol,
    "annual_returns": _annual_returns,
    "cost_sensitivity": _cost_sensitivity,
}

#: Default heights applied by the former UI (also reported in ChartRef.height).
DEFAULT_HEIGHTS: dict[str, int] = {"price": 340, "recent_forecast": 400, "forecast_scatter": 460,
                                   "importance_groups": 340, "drawdown": 320, "exposure": 320}


def build_figure(result: "ResearchResult", chart_id: str, params: ChartParams) -> go.Figure:
    """The finished figure for ``chart_id`` (raises :class:`ChartError` for bad params / absent data).

    A chart whose data the run does not have (e.g. a forecast chart of a basic analysis, a regime
    chart of a short-history analysis without regimes) is a 404 with the plain reason from
    :func:`src.api.tiers.chart_unavailable`.
    """
    builder = BUILDERS.get(chart_id)
    if builder is None:
        raise ChartError(404, "Unknown chart", f"There is no chart called {chart_id!r}. Known charts: "
                                               f"{', '.join(BUILDERS)}.")
    reason = tiers.chart_unavailable(result, chart_id)
    if reason is not None:
        raise ChartError(404, tiers.UNAVAILABLE_TITLE, reason, kind="info", extra=tiers.explanation_extra(result))
    fig, height = builder(result, params)
    return finish(fig, result, height)


def chart_json(result: "ResearchResult", chart_id: str, params: ChartParams) -> str:
    """``fig.to_json()`` of :func:`build_figure` (the exact bytes served by the API)."""
    return build_figure(result, chart_id, params).to_json()


__all__ = [
    "BUILDERS",
    "COST_METRICS",
    "ChartError",
    "ChartParams",
    "DEFAULT_HEIGHTS",
    "FOLD_METRICS",
    "SEGMENTS",
    "STRATEGIES",
    "STRATEGY_DISPLAY_LABELS",
    "WINDOW_CHOICES",
    "build_figure",
    "chart_json",
    "finish",
    "in_range",
    "relabel_simulated",
    "slice_window",
    "strategy_labels",
    "window_start",
]
