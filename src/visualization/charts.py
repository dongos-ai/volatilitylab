"""Plotly chart builders for VolatilityLab.

Every public builder is a *pure* function: it takes plain pandas / Python inputs (never the
pipeline's result dataclasses), does not mutate them, and returns a styled
``plotly.graph_objects.Figure``. Empty or unusable input returns a figure carrying a centred
"No data" annotation instead of raising, so the UI can always render something.

Visual semantics (see :mod:`src.visualization.theme`)
-----------------------------------------------------
* **Observed** history (prices, realised volatility) is blue.
* **Forecast (out-of-sample)** values from the walk-forward ML model are teal; the prediction
  interval is a translucent teal band. Baselines are neutral grey (historical vol, dotted) and
  violet (EWMA, dashed).
* **Simulated** backtest results are titled as such; strategies are slate (buy & hold), blue
  (vol target on the historical-vol forecast) and teal (vol target on the ML forecast).
* **Retrospective (in-sample)** regime fits say "retrospective" in the title and carry the
  retrospective provenance mark in the subtitle.

Provenance marks
----------------
Subtitles open with a provenance mark taken from ``design/tokens.json`` (``provenance``): a
coloured glyph plus a sentence-case label, e.g. "◇ Retrospective (in-sample)", "◉ Out-of-sample",
"◆ Model probability", "■ Simulated". Glyph shape and label carry the meaning; colour is the third
channel, never the only one. Builders only add a mark when the provenance is certain from their
inputs (a price series may be synthetic, so price charts carry no "observed" mark).

Responsive layout
-----------------
Figures are rendered by plotly.js in panels from ~320 px to ~1400 px wide (``responsive: true``).
No figure sets a width. Titles reserve their own height (``title.automargin``), legends sit on top
of the plot area and wrap onto as many rows as the width needs (plotly.js grows the margin), axes
use ``automargin``, and every subtitle line is short (at most ~52 characters, so it fits a 320 px
panel). Figures never define animation frames or ``layout.transition``: charts do not animate.

Units and timing conventions
----------------------------
* Volatilities are decimals internally (0.20 == 20 % annualised, 252-session convention); axes
  display them as percentages (``tickformat=".0%"``). No value is rescaled before plotting.
* Realised volatility ``y_true`` on row ``t`` is realised over sessions ``t+1 .. t+h`` and is
  plotted **at the forecast date t**, so it lines up with the forecast made at the close of t.
  The last ``h`` rows have no realised value yet.
* The latest forecast (full-history model, fitted at the last session) is drawn as a separate
  marker; it is never mixed into the historical walk-forward series.

Serialise with ``fig.to_json()`` and render with plotly.js (config: ``theme.PLOTLY_CONFIG``). For
runs on synthetic data, pass every figure through :func:`mark_synthetic` first so the "SYNTHETIC
DEMO DATA" label is part of the chart (and of its PNG export), not only of the surrounding page.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.config import TRADING_DAYS
from src.evaluation.losses import qlike
from src.regimes.labeling import format_state
from src.visualization.theme import (
    COLORS,
    DEFAULT_HEIGHT,
    FONT_STACK,
    SERIES,
    SERIES_DASH,
    TOKENS,
    apply_template,
    pct,
    regime_color,
    with_alpha,
)

logger = logging.getLogger(__name__)

__all__ = [
    "NO_DATA",
    "STRATEGY_LABELS",
    "MODEL_LABELS",
    "SYNTHETIC_WATERMARK",
    "mark_synthetic",
    "empty_figure",
    "price_chart",
    "regime_price_chart",
    "regime_probability_chart",
    "regime_profile_chart",
    "transition_heatmap",
    "forecast_chart",
    "forecast_scatter",
    "rolling_coverage_chart",
    "tidy_fold_metrics",
    "fold_metric_chart",
    "per_year_chart",
    "importance_chart",
    "equity_chart",
    "drawdown_chart",
    "exposure_chart",
    "rolling_annualized_vol",
    "rolling_vol_chart",
    "cost_sensitivity_chart",
    "annual_returns_chart",
    "regime_runs",
    "state_id",
    "state_name",
]

NO_DATA: str = "No data"

# Default legend names; identical to ``src.backtesting.comparison.STRATEGY_LABELS`` (copied, not
# imported, so the visualisation layer stays independent of the backtester) so that charts
# rendered with and without ``labels=`` show the same names.
STRATEGY_LABELS: dict[str, str] = {
    "buy_hold": "Buy & hold",
    "vt_hist": "Vol target · historical vol",
    "vt_ml": "Vol target · ML forecast",
}

MODEL_LABELS: dict[str, str] = {
    "ml": "ML forecast",
    "hist": "Historical-vol baseline",
    "ewma": "EWMA baseline",
}

_METRIC_TITLES: dict[str, str] = {"qlike": "QLIKE", "mae": "MAE", "rmse": "RMSE"}

# Fallback colours for strategy / model keys that have no semantic colour (never cycled).
_FALLBACK_COLORS: tuple[str, ...] = (COLORS["amber"], COLORS["violet"], COLORS["green"], COLORS["red"])

_DATE_HOVER = "%Y-%m-%d"
# Tick labels for price / portfolio-value axes: thousands separators, up to 4 decimals with
# insignificant zeros trimmed (d3 "~"). A fixed ",.0f" would print 2.2/2.4/2.6/2.8 as
# "2 | 2 | 3 | 3" on a low-priced stock -- duplicated, misleading tick labels.
_VALUE_TICKFORMAT = ",.4~f"
# Canonical legend order of the simulated strategies.
_STRATEGY_ORDER: tuple[str, ...] = ("buy_hold", "vt_hist", "vt_ml")
# Candidate tick values for log-scaled volatility axes (decimal; 0.2 == 20 %).
_LOG_VOL_TICKS: tuple[float, ...] = (0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5,
                                     0.7, 1.0, 1.5, 2.0, 3.0, 5.0)


# =======================================================================================
# Generic helpers
# =======================================================================================
def empty_figure(message: str = NO_DATA, title: str | None = None, height: int = DEFAULT_HEIGHT) -> go.Figure:
    """A themed figure with hidden axes and a centred ``message`` annotation."""
    logger.debug("Empty chart %r: %s", title, message)
    fig = go.Figure()
    apply_template(fig)
    fig.add_annotation(
        text=message,
        x=0.5,
        y=0.5,
        xref="paper",
        yref="paper",
        showarrow=False,
        font={"family": FONT_STACK, "size": 14, "color": COLORS["text_muted"]},
    )
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.update_layout(
        title={"text": title or ""},
        height=height,
        showlegend=False,
        hovermode=False,
    )
    return fig


# ---------------------------------------------------------------------------------------
# Contrast helpers (WCAG 2.x relative luminance, sRGB)
# ---------------------------------------------------------------------------------------
def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _relative_luminance(rgb: tuple[float, float, float]) -> float:
    def lin(c: float) -> float:
        c = c / 255.0
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = (lin(c) for c in rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _contrast(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    la, lb = sorted((_relative_luminance(a), _relative_luminance(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def _mix(c0: str, c1: str, t: float) -> tuple[float, float, float]:
    """Linear RGB-space interpolation (Plotly's two-stop colourscale; also alpha blending of
    ``c1`` at opacity ``t`` over ``c0``)."""
    a, b = _hex_to_rgb(c0), _hex_to_rgb(c1)
    t = min(max(t, 0.0), 1.0)
    return tuple(a[i] + (b[i] - a[i]) * t for i in range(3))  # type: ignore[return-value]


def _rgb_hex(rgb: tuple[float, float, float]) -> str:
    return "#" + "".join(f"{min(max(int(round(c)), 0), 255):02X}" for c in rgb)


def _ink_for(rgb: tuple[float, float, float]) -> str:
    """Dark ink on light fills, light ink on dark fills (whichever contrasts more)."""
    light, dark = _hex_to_rgb(COLORS["text"]), _hex_to_rgb(COLORS["bg"])
    return COLORS["text"] if _contrast(light, rgb) >= _contrast(dark, rgb) else COLORS["bg"]


def _min_opacity(fg: str, backgrounds: Sequence[str], target: float, floor: float = 0.0) -> float:
    """Smallest opacity (0.05 steps, >= ``floor``) at which ``fg`` blended over every background
    contrasts at least ``target``:1 with that background."""
    for step in range(int(round(floor * 20)), 21):
        alpha = step / 20
        if all(_contrast(_mix(bg, fg, alpha), _hex_to_rgb(bg)) >= target for bg in backgrounds):
            return alpha
    return 1.0


def _max_mix_for_ink(low: str, high: str, ink: str, target: float) -> float:
    """Largest ``t`` in [0, 1] such that ``ink`` contrasts at least ``target``:1 with
    ``_mix(low, high, t)`` (``low`` itself must pass). Luminance is monotone along the mix here."""
    lo, hi = 0.0, 1.0
    if _contrast(_hex_to_rgb(ink), _mix(low, high, 1.0)) >= target:
        return 1.0
    for _ in range(40):
        mid = (lo + hi) / 2
        if _contrast(_hex_to_rgb(ink), _mix(low, high, mid)) >= target:
            lo = mid
        else:
            hi = mid
    return lo


# Deep end of the transition-heatmap colour scale: the strongest mix of surface_alt -> teal on
# which the light text ink keeps >= 4.6:1 (4.5:1 plus a margin for hex rounding). Every channel
# rises from surface_alt to teal, so every cell between the two ends contrasts at least as much.
_HEATMAP_HIGH: str = _rgb_hex(_mix(COLORS["surface_alt"], COLORS["teal"],
                                   _max_mix_for_ink(COLORS["surface_alt"], COLORS["teal"], COLORS["text"], 4.6)))

SYNTHETIC_WATERMARK: str = "SYNTHETIC DEMO DATA"
_WATERMARK_NAME = "aqrt_synthetic_watermark"
# The watermark is large bold text (20 px at weight 700 is "large text" in WCAG terms: >= 18.66 px
# bold), so it needs >= 3:1 against the panel surfaces it is drawn over; the opacity is the
# smallest 0.05 step that achieves that on both the chart surface and the page background (the
# former 0.35 gave ~2.2:1). 20 px keeps the whole label inside a 320 px panel (30 px was clipped).
_WATERMARK_SIZE: int = 20
_WATERMARK_OPACITY: float = _min_opacity(COLORS["amber"], (COLORS["surface"], COLORS["bg"]), 3.0, floor=0.35)


def mark_synthetic(fig: go.Figure) -> go.Figure:
    """Stamp a ``SYNTHETIC DEMO DATA`` watermark on ``fig`` (in place; returns it).

    The builders take plain pandas inputs and cannot know the data mode, so the UI calls this on
    every figure of a synthetic run. The watermark is part of the figure itself, so it also
    appears in PNG downloads from the Plotly toolbar. It is a centred, translucent amber
    annotation (opacity chosen for >= 3:1 large-text contrast on the chart surfaces) that does
    not capture hover, and calling this twice adds it only once.
    """
    if any(getattr(a, "name", None) == _WATERMARK_NAME for a in fig.layout.annotations):
        return fig
    fig.add_annotation(
        name=_WATERMARK_NAME, text=SYNTHETIC_WATERMARK, x=0.5, y=0.5, xref="paper", yref="paper",
        xanchor="center", yanchor="middle", showarrow=False, textangle=-12, opacity=_WATERMARK_OPACITY,
        font={"family": FONT_STACK, "size": _WATERMARK_SIZE, "color": COLORS["amber"], "weight": 700},
        captureevents=False,
    )
    return fig


def _is_empty(obj: Any) -> bool:
    """True for None, empty containers, or pandas objects without any non-missing value."""
    if obj is None:
        return True
    if isinstance(obj, (pd.Series, pd.DataFrame)):
        return obj.empty or not bool(obj.notna().to_numpy().any())
    if isinstance(obj, Mapping):
        return len(obj) == 0 or all(_is_empty(v) for v in obj.values())
    try:
        return len(obj) == 0
    except TypeError:
        return False


def _finish(
    fig: go.Figure,
    title: str,
    subtitle: str | None = None,
    height: int = DEFAULT_HEIGHT,
    show_legend: bool = True,
    legend_names: Sequence[str] = (),
    hovermode: str | bool = "x unified",
    date_x: bool = False,
) -> go.Figure:
    """Apply the template, title and subtitle, height, legend visibility and hover mode.

    No margin is set here: the title reserves its own height and the legend (on top of the plot
    area) pushes the top margin by its wrapped height, so the layout adapts to any panel width.
    ``date_x=True`` sets the ``YYYY-MM-DD`` hover format on every x axis (time-series charts).
    """
    apply_template(fig)
    fig.update_layout(
        title={"text": title, "subtitle": {"text": subtitle or ""}},
        height=height,
        showlegend=bool(show_legend and legend_names),
        hovermode=hovermode,
    )
    if date_x:
        fig.update_xaxes(hoverformat=_DATE_HOVER)
    return fig


# Unicode stand-ins for the provenance glyph names of design/tokens.json (the frontend draws the
# same shapes as SVG). Shape + label carry the meaning; the token colour is a third channel.
_GLYPH_CHARS: dict[str, str] = {
    "disc": "●",
    "ring": "○",
    "ring-dot": "◉",
    "square": "■",
    "diamond": "◆",
    "diamond-open": "◇",
    "triangle": "▲",
}


def _provenance(kind: str, label: str | None = None) -> str:
    """Provenance mark for a subtitle: coloured glyph + sentence-case label from the tokens.

    ``kind`` is a key of ``tokens.provenance`` (observed, forecast, out_of_sample, simulated,
    model_probability, retrospective, warning); ``label`` overrides the token label text.
    """
    spec = TOKENS["provenance"][kind]
    glyph = _GLYPH_CHARS.get(str(spec.get("glyph")), "●")
    color = COLORS.get(str(spec.get("color")), COLORS["text_muted"])
    return f"<span style='color:{color}'>{glyph}</span> {label or spec['label']}"


def _subtitle(*lines: str | None) -> str:
    """Join non-empty subtitle lines with ``<br>`` (plotly.js does not wrap text by itself)."""
    return "<br>".join(line for line in lines if line)


def _series_color(key: str, position: int = 0) -> str:
    if key in SERIES:
        return SERIES[key]
    if position < len(_FALLBACK_COLORS):
        return _FALLBACK_COLORS[position]
    return COLORS["text_faint"]


def _to_series(values: Any) -> pd.Series:
    """Coerce to a float Series with a sorted index; non-numeric values become NaN."""
    s = values if isinstance(values, pd.Series) else pd.Series(values)
    s = pd.to_numeric(s, errors="coerce").astype(float)
    if not s.index.is_monotonic_increasing:
        s = s.sort_index()
    return s


def _close_series(prices: pd.DataFrame | pd.Series | None) -> pd.Series:
    """Adjusted close from a standard price frame (column ``close``) or a Series."""
    if prices is None:
        return pd.Series(dtype=float)
    if isinstance(prices, pd.DataFrame):
        if prices.empty:
            return pd.Series(dtype=float)
        if "close" in prices.columns:
            col = prices["close"]
        elif prices.shape[1] == 1:
            col = prices.iloc[:, 0]
        else:
            raise ValueError("price frame needs a 'close' column")
    else:
        col = prices
    return _to_series(col).dropna()


def state_id(value: Any) -> int:
    """Parse a regime state identifier: ``3``, ``3.0``, ``"3"`` or ``"S3"`` -> ``3``."""
    if isinstance(value, str):
        text = value.strip()
        if text[:1] in ("S", "s"):
            text = text[1:]
        return int(text)
    return int(value)


def state_name(sid: int, labels: Mapping[Any, str] | None) -> str:
    """``"S2 · Low-vol uptrend"`` (or ``"S2"`` when no label is known).

    The label is looked up under any spelling of the id (``2``, ``"2"``, ``"S2"``) and formatted
    by :func:`src.regimes.labeling.format_state`, the one display rule for state names (it also
    drops a redundant ``" (S2)"`` disambiguation suffix).
    """
    label = None
    if labels:
        for key, value in labels.items():
            try:
                if state_id(key) == sid:
                    label = value
                    break
            except (TypeError, ValueError):
                continue
    return format_state(sid, str(label) if label else None)


def _vertical_marker(fig: go.Figure, x: Any, text: str, shade_to: Any | None = None) -> None:
    """Vertical line at ``x`` (+ optional faint shading up to ``shade_to``) with a top label.

    Uses at most two layout shapes; the annotation is added separately because ``add_vline``'s
    built-in annotation cannot average datetime values.
    """
    if x is None or (not isinstance(x, str) and pd.isna(x)):
        return
    x_ts = pd.Timestamp(x)
    if shade_to is not None and not pd.isna(shade_to) and pd.Timestamp(shade_to) > x_ts:
        fig.add_vrect(
            x0=x_ts, x1=pd.Timestamp(shade_to), fillcolor=with_alpha(COLORS["text"], 0.035),
            line_width=0, layer="below",
        )
    fig.add_vline(x=x_ts, line={"color": COLORS["text_faint"], "width": 1}, layer="above")
    fig.add_annotation(
        x=x_ts, y=1.0, xref="x", yref="paper",
        text=text, showarrow=False, xanchor="left", yanchor="top", xshift=4,
        font={"family": FONT_STACK, "size": 11, "color": COLORS["text_muted"]},
    )


def _date_range_text(index: pd.Index) -> str:
    if len(index) == 0:
        return ""
    return f"{pd.Timestamp(index[0]):%Y-%m-%d} to {pd.Timestamp(index[-1]):%Y-%m-%d}"


def _value_hover_format(values: np.ndarray | pd.Series) -> str:
    """d3 hover format for prices / portfolio values sized to their magnitude.

    Median absolute value >= 1,000 -> ``",.0f"`` (e.g. 100,000 portfolio value); >= 1 ->
    ``",.2f"`` (prices); below 1 -> ``",.4f"`` (e.g. growth of $1, sub-dollar adjusted prices).
    """
    arr = np.abs(np.asarray(values, dtype=float))
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return ",.2f"
    med = float(np.median(arr))
    if med >= 1_000:
        return ",.0f"
    return ",.2f" if med >= 1 else ",.4f"


def _log_tickvals(lo: float, hi: float) -> list[float]:
    """Round volatility tick values inside ``[lo, hi]`` for a log axis (at least two if possible)."""
    ticks = [v for v in _LOG_VOL_TICKS if lo <= v <= hi]
    return ticks if len(ticks) >= 2 else []


def _ordered_strategy_keys(keys: Sequence[str]) -> list[str]:
    """``buy_hold, vt_hist, vt_ml`` first (canonical order), then any other keys as given."""
    known = [k for k in _STRATEGY_ORDER if k in keys]
    return known + [k for k in keys if k not in _STRATEGY_ORDER]


# =======================================================================================
# Prices and regimes
# =======================================================================================
def _unit_title(base: str, y_unit: str | None, log_scale: bool) -> str:
    """Axis title with its unit: "Adjusted close (GBp, pence)", "... (log scale)" after it."""
    unit = f" ({y_unit})" if y_unit else ""
    return f"{base}{unit}" + (" (log scale)" if log_scale else "")


def price_chart(prices: pd.DataFrame | pd.Series | None, log_scale: bool = False,
                title: str | None = None, y_unit: str | None = None) -> go.Figure:
    """Observed split- and dividend-adjusted close (end-of-day data, not live prices).

    ``prices``: a standard price frame with a ``close`` column, or a close Series. ``y_unit``
    (e.g. ``"USD"``, ``"GBp, pence"``, ``"simulated price units"``) is added to the axis title;
    without it the axis reads "Adjusted close" as before.
    """
    title = title or "Observed adjusted close"
    close = _close_series(prices)
    if close.empty:
        return empty_figure(title=title)
    hover_fmt = ",.4f" if _value_hover_format(close) == ",.4f" else ",.2f"
    fig = go.Figure(
        go.Scatter(
            x=close.index, y=close.to_numpy(), mode="lines", name="Observed adjusted close",
            line={"color": SERIES["observed"], "width": 1.6},
            hovertemplate=f"Adjusted close: %{{y:{hover_fmt}}}<extra></extra>",
        )
    )
    subtitle = _subtitle("End-of-day, split- and dividend-adjusted",
                         f"{_date_range_text(close.index)}, {len(close):,} sessions")
    _finish(fig, title, subtitle, height=380, show_legend=False, date_x=True)
    fig.update_yaxes(title_text=_unit_title("Adjusted close", y_unit, log_scale),
                     type="log" if log_scale else "linear", tickformat=_VALUE_TICKFORMAT)
    return fig


def regime_runs(states: pd.Series) -> pd.DataFrame:
    """Run-length encode a state series (index = sessions).

    Returns one row per maximal run of identical, non-missing states with columns
    ``state`` (int), ``start`` (first session), ``end`` (last session), ``next_start`` (the session
    after the run, or ``end + typical spacing`` for the final run), ``n`` (sessions in the run).
    Missing states break runs and are not reported.
    """
    cols = ["state", "start", "end", "next_start", "n"]
    if states is None or len(states) == 0:
        return pd.DataFrame(columns=cols)
    s = pd.to_numeric(states, errors="coerce").to_numpy(dtype=float)
    idx = pd.DatetimeIndex(states.index)
    n = len(s)
    valid = np.isfinite(s)
    change = np.ones(n, dtype=bool)
    if n > 1:
        # NaN != NaN is True, so consecutive missing rows each start a (discarded) run.
        change[1:] = (s[1:] != s[:-1]) | (valid[1:] != valid[:-1])
    starts = np.flatnonzero(change)
    ends = np.r_[starts[1:], n] - 1
    keep = valid[starts]
    starts, ends = starts[keep], ends[keep]
    if len(starts) == 0:
        return pd.DataFrame(columns=cols)
    step = pd.Timedelta(days=1)
    if n > 1:
        diffs = idx[1:] - idx[:-1]
        step = pd.Timedelta(np.median(diffs.to_numpy())) if len(diffs) else step
    after = ends + 1
    next_start = [idx[a] if a < n else idx[n - 1] + step for a in after]
    return pd.DataFrame(
        {
            "state": s[starts].astype(int),
            "start": idx[starts],
            "end": idx[ends],
            "next_start": pd.DatetimeIndex(next_start),
            "n": (ends - starts + 1).astype(int),
        }
    )


def regime_price_chart(prices: pd.DataFrame | pd.Series | None, assignments: pd.Series | None,
                       labels: Mapping[Any, str] | None, retrospective: bool = False,
                       log_scale: bool = False, y_unit: str | None = None) -> go.Figure:
    """Observed adjusted close with regime shading plus a thin state ribbon underneath.

    ``y_unit`` (optional, e.g. ``"GBp, pence"``) is added to the price axis title.

    Encoding (efficient for thousands of sessions and hundreds of regime runs): for each state
    one bar trace in the price panel (translucent shading from the bottom to the top of the
    price range) and one bar trace in the ribbon row. Each bar is one *run* of consecutive
    sessions, drawn from the run's first session to the next run's first session
    (``offset=0``, ``width`` in milliseconds), so the chart has ``1 + 2k`` traces and no layout
    shapes regardless of the number of runs.

    ``assignments`` (int state ids, index = dates) are aligned to the price index without any
    filling; sessions without an assignment (e.g. before the first causal fit) are unshaded.
    ``log_scale=True`` (the "log price scale" display setting) draws the price panel on a log
    axis; the padding around the price range is then multiplicative. It is ignored (linear axis)
    when a price is not positive. Plotted values are the same either way.
    """
    close = _close_series(prices)
    title = ("Observed price, retrospective regimes" if retrospective
             else "Observed price with regime shading")
    if close.empty:
        return empty_figure(title=title)
    if retrospective:
        subtitle = _subtitle(_provenance("retrospective", "Retrospective (in-sample) states"),
                             "Fitted on the full sample: not knowable in real time")
    else:
        subtitle = _subtitle(_provenance("out_of_sample", "Out-of-sample (causal) states"),
                             "Each session classified using earlier data only")

    if assignments is None or len(assignments) == 0:
        states = pd.Series(np.nan, index=close.index)
    else:
        a = assignments.copy()
        if not a.index.is_monotonic_increasing:
            a = a.sort_index()
        a = a[~a.index.duplicated(keep="first")]
        states = pd.to_numeric(a, errors="coerce").reindex(close.index)
    runs = regime_runs(states)

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.9, 0.1], vertical_spacing=0.025)
    y_min, y_max = float(close.min()), float(close.max())
    use_log = bool(log_scale) and y_min > 0
    if use_log:
        # 4 % of the log range on each side (at least 1 %), so the shading fills the panel.
        factor = max((y_max / y_min) ** 0.04, 1.01)
        lo, hi = y_min / factor, y_max * factor
    else:
        pad = 0.04 * (y_max - y_min) if y_max > y_min else 0.05 * abs(y_max) + 1e-9
        lo, hi = y_min - pad, y_max + pad

    legend_names: list[str] = []
    state_ids = sorted(int(v) for v in runs["state"].unique()) if not runs.empty else []
    for sid in state_ids:
        r = runs.loc[runs["state"] == sid]
        width_ms = ((pd.DatetimeIndex(r["next_start"]) - pd.DatetimeIndex(r["start"])) / pd.Timedelta(milliseconds=1)).to_numpy(dtype=float)
        color = regime_color(sid)
        name = state_name(sid, labels)
        legend_names.append(name)
        x_start = pd.DatetimeIndex(r["start"])
        fig.add_trace(
            go.Bar(
                x=x_start, y=np.full(len(r), hi - lo), base=lo, width=width_ms, offset=0,
                marker={"color": color, "line": {"width": 0}, "cornerradius": 0}, opacity=0.2,
                name=name, legendgroup=f"S{sid}", showlegend=False, hoverinfo="skip",
            ),
            row=1, col=1,
        )
        fig.add_trace(
            go.Bar(
                x=x_start, y=np.ones(len(r)), base=0, width=width_ms, offset=0,
                marker={"color": color, "line": {"width": 0}, "cornerradius": 0}, opacity=0.95,
                name=name, legendgroup=f"S{sid}", showlegend=True, hoverinfo="skip",
            ),
            row=2, col=1,
        )

    # Price line on top of the shading; hover reports the regime of that session.
    names_by_id = {sid: state_name(sid, labels) for sid in state_ids}
    label_per_row = np.array(
        [names_by_id.get(int(v), "no assignment") if np.isfinite(v) else "no assignment"
         for v in states.to_numpy(dtype=float)],
        dtype=object,
    )
    hover_fmt = ",.4f" if _value_hover_format(close) == ",.4f" else ",.2f"
    fig.add_trace(
        go.Scatter(
            x=close.index, y=close.to_numpy(), mode="lines", name="Observed adjusted close",
            line={"color": SERIES["observed"], "width": 1.5}, customdata=label_per_row,
            hovertemplate=f"Adjusted close: %{{y:{hover_fmt}}}<br>Regime: %{{customdata}}<extra></extra>",
            showlegend=False,
        ),
        row=1, col=1,
    )
    _finish(fig, title, subtitle, height=420, legend_names=legend_names, date_x=True)
    fig.update_layout(barmode="overlay", bargap=0, legend={"groupclick": "togglegroup"})
    if use_log:
        # Plotly log-axis ranges are in log10 units; bar bases/heights stay in data units.
        fig.update_yaxes(type="log", range=[math.log10(lo), math.log10(hi)],
                         title_text=_unit_title("Adjusted close", y_unit, True),
                         tickformat=_VALUE_TICKFORMAT, row=1, col=1)
    else:
        fig.update_yaxes(range=[lo, hi], title_text=_unit_title("Adjusted close", y_unit, False),
                         tickformat=_VALUE_TICKFORMAT, row=1, col=1)
    fig.update_yaxes(range=[0, 1], fixedrange=True, showgrid=False, tickvals=[0.5], ticktext=["State"],
                     showline=False, row=2, col=1)
    fig.update_xaxes(showspikes=True, hoverformat=_DATE_HOVER)
    fig.update_xaxes(showline=False, row=1, col=1)
    if runs.empty:
        fig.add_annotation(text="No regime assignments in this period", x=0.5, y=0.5, xref="paper",
                           yref="paper", showarrow=False, font={"color": COLORS["text_muted"], "size": 12})
    return fig


def _prob_columns(probabilities: pd.DataFrame) -> list[tuple[Any, int]]:
    out: list[tuple[Any, int]] = []
    for col in probabilities.columns:
        try:
            out.append((col, state_id(col)))
        except (TypeError, ValueError):
            continue
    return sorted(out, key=lambda t: t[1])


def regime_probability_chart(probabilities: pd.DataFrame | None, labels: Mapping[Any, str] | None,
                             retrospective: bool = False) -> go.Figure:
    """Stacked area (0-100 %) of mixture-model membership probabilities over time.

    ``probabilities``: columns ``S1..Sk`` (rows sum to 1), index = dates. The values are
    posterior probabilities of belonging to each fitted Gaussian-mixture component; they are
    *not* probabilities of profit or of price direction. Values are plotted as given (no
    re-normalisation). ``retrospective=True`` (full-sample, in-sample posteriors) puts
    "retrospective" in the title and the retrospective provenance mark in the subtitle, as in
    :func:`regime_price_chart`; otherwise the subtitle carries the model-probability mark and
    says the posteriors are causal out-of-sample.
    """
    title = ("Retrospective membership probabilities" if retrospective
             else "Mixture-model membership probabilities")
    if probabilities is None or probabilities.empty:
        return empty_figure(title=title)
    cols = _prob_columns(probabilities)
    frame = probabilities[[c for c, _ in cols]].apply(pd.to_numeric, errors="coerce").dropna(how="all")
    if frame.empty or not cols:
        return empty_figure(title=title)
    if not frame.index.is_monotonic_increasing:
        frame = frame.sort_index()
    fig = go.Figure()
    names: list[str] = []
    for col, sid in cols:
        name = state_name(sid, labels)
        names.append(name)
        color = regime_color(sid)
        fig.add_trace(
            go.Scatter(
                x=frame.index, y=frame[col].to_numpy(dtype=float), mode="lines", stackgroup="probs",
                name=name, line={"width": 0.4, "color": COLORS["bg"]}, fillcolor=with_alpha(color, 0.8),
                hovertemplate=f"{name}: %{{y:.1%}}<extra></extra>",
            )
        )
    if retrospective:
        mark = _provenance("retrospective", "Retrospective (in-sample) model probability")
    else:
        mark = _provenance("model_probability", "Model probability, causal out-of-sample")
    subtitle = _subtitle(mark, "Membership: not probabilities of profit or direction")
    _finish(fig, title, subtitle, height=360, legend_names=names, date_x=True)
    fig.update_yaxes(range=[0, 1], tickformat=".0%", title_text="Membership probability")
    return fig


_PROFILE_PANELS: tuple[tuple[str, str, str], ...] = (
    ("ann_vol", "Annualised 20-session realised vol", ".0%"),
    ("mom_60", "60-session momentum (log return)", ".1%"),
    ("drawdown_252", "Drawdown from 252-session high", ".0%"),
    ("efficiency_60", "Trend efficiency (60 sessions, 0–1)", ".2f"),
)
# Panel titles broken onto two short lines so two panels fit side by side in a 320 px panel.
_PROFILE_PANEL_TITLES: dict[str, str] = {
    "ann_vol": "Annualised 20-session<br>realised vol",
    "mom_60": "60-session momentum<br>(log return)",
    "drawdown_252": "Drawdown from<br>252-session high",
    "efficiency_60": "Trend efficiency<br>(60 sessions, 0–1)",
}
# Share of the plot area kept free above the top row for its (two-line) panel titles, so they
# never reach into the legend / title block above the plot area.
_PROFILE_TOP_ROOM = 0.14


def regime_profile_chart(profiles: pd.DataFrame | None) -> go.Figure:
    """Small multiples of each state's training-period characteristics.

    ``profiles``: index = state id (int or ``"S1"``); columns ``ann_vol`` (mean annualised
    20-session realised volatility, ``exp(log_rv_20)``), ``mom_60`` (60-session log return),
    ``drawdown_252``, ``efficiency_60`` (panel order) and optionally ``label``. Missing columns
    are skipped. Values are means over the training rows assigned to each state.
    """
    title = "Regime profiles (training-period averages)"
    if profiles is None or profiles.empty:
        return empty_figure(title=title)
    panels = [p for p in _PROFILE_PANELS if p[0] in profiles.columns]
    if not panels:
        return empty_figure(title=title)
    try:
        ids = [state_id(i) for i in profiles.index]
    except (TypeError, ValueError):
        ids = list(range(1, len(profiles) + 1))
    labels = {sid: str(profiles["label"].iloc[i]) for i, sid in enumerate(ids)} if "label" in profiles.columns else {}
    x_names = [f"S{sid}" for sid in ids]
    n_cols = 2 if len(panels) > 1 else 1
    n_rows = math.ceil(len(panels) / n_cols)
    fig = make_subplots(rows=n_rows, cols=n_cols,
                        subplot_titles=[_PROFILE_PANEL_TITLES.get(p[0], p[1]) for p in panels],
                        horizontal_spacing=0.12, vertical_spacing=0.24 if n_rows > 1 else 0.2)
    for k, (col, panel_title, fmt) in enumerate(panels):
        r, c = divmod(k, n_cols)
        values = pd.to_numeric(profiles[col], errors="coerce").to_numpy(dtype=float)
        for j, sid in enumerate(ids):
            name = state_name(sid, labels)
            fig.add_trace(
                go.Bar(
                    x=[x_names[j]], y=[values[j]], name=name, legendgroup=f"S{sid}", showlegend=(k == 0),
                    marker={"color": regime_color(sid)}, width=0.6,
                    hovertemplate=f"{name}<br>{panel_title}: %{{y:{fmt}}}<extra></extra>",
                ),
                row=r + 1, col=c + 1,
            )
        fig.update_yaxes(tickformat=fmt, row=r + 1, col=c + 1)
        fig.update_xaxes(categoryorder="array", categoryarray=x_names, row=r + 1, col=c + 1)
    names = [state_name(sid, labels) for sid in ids]
    _finish(fig, title, "Means over the latest fit's training rows, by state",
            height=460 if n_rows > 1 else 340, legend_names=names, hovermode="closest")
    fig.update_layout(barmode="overlay")
    fig.update_xaxes(showspikes=False, showgrid=False)
    # Panel titles are annotations just above each panel. Squeeze every panel's vertical domain
    # into [0, 1 - room] so the top row's titles stay inside the plot area (below the legend,
    # which sits on top of the plot area and grows the margin as it wraps).
    scale = 1.0 - _PROFILE_TOP_ROOM
    fig.for_each_yaxis(lambda ax: ax.update(domain=[ax.domain[0] * scale, ax.domain[1] * scale]))
    for ann in fig.layout.annotations:
        if ann.yref == "paper" and ann.y is not None:
            ann.y = float(ann.y) * scale
        ann.font = {"family": FONT_STACK, "size": TOKENS["chart"]["font_size"], "color": COLORS["text_muted"]}
    return fig


def transition_heatmap(matrix: pd.DataFrame | None, labels: Mapping[Any, str] | None) -> go.Figure:
    """Annotated heatmap of the row-normalised next-session transition matrix.

    ``matrix``: index = "from" state, columns = "to" state (ids as int or ``"S1"``), each row
    summing to 1. Cell text shows the probability. The colour scale runs from ``surface_alt`` to
    a deep teal chosen so the light text ink keeps >= 4.5:1 contrast on every cell (a scale up to
    full teal leaves mid-range cells where neither light nor dark ink reaches 4.5:1); the ink is
    still picked per cell by :func:`_ink_for`. Axis ticks show the short ids (S1..Sk) so the
    matrix keeps its width in narrow panels; full state names are in the hover text.
    """
    title = "Regime transition probabilities"
    if matrix is None or matrix.empty:
        return empty_figure(title=title)
    m = matrix.apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(m.to_numpy(dtype=float)).any():
        return empty_figure(title=title)
    try:
        from_ids = [state_id(i) for i in m.index]
        to_ids = [state_id(c) for c in m.columns]
    except (TypeError, ValueError):
        from_ids = list(range(1, m.shape[0] + 1))
        to_ids = list(range(1, m.shape[1] + 1))
    z = m.to_numpy(dtype=float)
    y_names = [state_name(s, labels) for s in from_ids]
    x_names = [f"S{s}" for s in to_ids]
    hover = [[f"From {state_name(fs, labels)}<br>to {state_name(ts, labels)}" for ts in to_ids] for fs in from_ids]
    low, high = COLORS["surface_alt"], _HEATMAP_HIGH
    fig = go.Figure(
        go.Heatmap(
            z=z, x=x_names, y=y_names, zmin=0.0, zmax=1.0, colorscale=[[0.0, low], [1.0, high]],
            xgap=2, ygap=2, text=hover, hovertemplate="%{text}: %{z:.1%}<extra></extra>",
            colorbar={"title": {"text": ""}, "tickformat": ".0%", "thickness": 10, "len": 0.8},
        )
    )
    for i, _fs in enumerate(from_ids):
        for j, _ts in enumerate(to_ids):
            v = z[i, j]
            if not np.isfinite(v):
                continue
            fig.add_annotation(
                x=x_names[j], y=y_names[i], text=f"{100 * v:.0f}%", showarrow=False,
                font={"family": FONT_STACK, "size": 12, "color": _ink_for(_mix(low, high, v))},
            )
    n = len(from_ids)
    subtitle = _subtitle(_provenance("out_of_sample", "Out-of-sample (causal) assignments"),
                         "Row: state today. Column: state next session")
    _finish(fig, title, subtitle, height=max(300, min(440, 150 + 42 * n)), show_legend=False, hovermode="closest")
    fig.update_xaxes(title_text="State next session", showgrid=False, showline=False, side="bottom", showspikes=False)
    fig.update_yaxes(title_text="State today", showgrid=False, autorange="reversed",
                     tickvals=y_names, ticktext=[f"S{s}" for s in from_ids])
    return fig


# =======================================================================================
# Forecasts and evaluation
# =======================================================================================
def _get(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _is_missing_scalar(x: Any) -> bool:
    """True for None / NaN / NaT / pd.NA (scalars only)."""
    try:
        return x is None or bool(pd.isna(x))
    except (TypeError, ValueError):
        return False


def _finite(x: Any) -> bool:
    try:
        return x is not None and math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def forecast_chart(pred: pd.DataFrame | None, latest: Mapping[str, Any] | None, holdout_start: Any,
                   horizon: int, show_baselines: bool = True, show_interval: bool = True,
                   coverage: float | None = None) -> go.Figure:
    """Out-of-sample volatility forecasts against observed realised volatility.

    ``pred``: walk-forward predictions indexed by forecast date with columns ``y_true``,
    ``pred_ml``, ``pred_hist``, ``pred_ewma``, ``lower``, ``upper`` (``segment`` optional).
    ``y_true`` on row t is realised over sessions t+1..t+h but is plotted at t (the forecast
    date), so each forecast sits directly above/below the outcome it predicted.
    ``latest``: mapping (or object) with ``date``, ``point`` and optionally ``lower``/``upper``
    from the full-history model; drawn as a separate diamond with an interval error bar.
    ``holdout_start``: first final-holdout forecast date (vertical marker); ``None`` to omit.
    When ``pred`` has a ``segment`` column the faint holdout shading ends at the last
    ``"holdout"`` row, so the final ``h`` unlabeled sessions are not presented as holdout.
    ``coverage``: nominal interval coverage used in the legend labels (0.8 -> "80%"); ``None``
    uses ``latest.coverage`` when available, else 0.8.
    """
    title = f"{horizon}-session volatility forecasts"
    if coverage is None or not _finite(coverage):
        latest_cov = _get(latest, "coverage")
        coverage = float(latest_cov) if _finite(latest_cov) and 0 < float(latest_cov) < 1 else 0.8
    needed = {"y_true", "pred_ml"}
    if pred is None or pred.empty or not needed.issubset(pred.columns):
        return empty_figure(title=title)
    p = pred.sort_index() if not pred.index.is_monotonic_increasing else pred
    num = {c: pd.to_numeric(p[c], errors="coerce").to_numpy(dtype=float)
           for c in ("y_true", "pred_ml", "pred_hist", "pred_ewma", "lower", "upper") if c in p.columns}
    if not (np.isfinite(num["y_true"]).any() or np.isfinite(num["pred_ml"]).any()):
        return empty_figure(title=title)
    x = p.index
    cov_txt = f"{100 * coverage:.0f}%"
    fig = go.Figure()
    names: list[str] = []

    if show_interval and "lower" in num and "upper" in num and np.isfinite(num["upper"]).any():
        fig.add_trace(go.Scatter(x=x, y=num["lower"], mode="lines", line={"width": 0, "color": SERIES["ml"]},
                                 showlegend=False, hoverinfo="skip", name="interval lower"))
        band_name = f"{cov_txt} prediction interval (out-of-sample)"
        names.append(band_name)
        fig.add_trace(go.Scatter(
            x=x, y=num["upper"], mode="lines", line={"width": 0, "color": SERIES["ml"]}, fill="tonexty",
            fillcolor=SERIES["interval"], name=band_name, customdata=num["lower"], legendrank=3,
            hovertemplate=f"{cov_txt} interval: %{{customdata:.1%}} – %{{y:.1%}}<extra></extra>",
        ))
    if show_baselines:
        for key, col, name in (("hist", "pred_hist", "Baseline: historical vol"), ("ewma", "pred_ewma", "Baseline: EWMA vol")):
            if col in num and np.isfinite(num[col]).any():
                names.append(name)
                fig.add_trace(go.Scatter(
                    x=x, y=num[col], mode="lines", name=name, legendrank=4 if key == "hist" else 5,
                    line={"color": SERIES[key], "width": 1.4, "dash": SERIES_DASH[key]},
                    hovertemplate=f"{name}: %{{y:.1%}}<extra></extra>",
                ))
    obs_name = f"Observed realised vol, next {horizon} sessions"
    names.append(obs_name)
    fig.add_trace(go.Scatter(
        x=x, y=num["y_true"], mode="lines", name=obs_name, legendrank=1,
        line={"color": SERIES["observed"], "width": 1.5},
        hovertemplate=f"Realised over t+1..t+{horizon}: %{{y:.1%}}<extra></extra>",
    ))
    ml_name = "Forecast (out-of-sample): ML"
    names.append(ml_name)
    fig.add_trace(go.Scatter(
        x=x, y=num["pred_ml"], mode="lines", name=ml_name, legendrank=2, line={"color": SERIES["ml"], "width": 2},
        hovertemplate="ML forecast: %{y:.1%}<extra></extra>",
    ))

    latest_date = _get(latest, "date")
    latest_point = _get(latest, "point")
    if latest is not None and latest_date is not None and _finite(latest_point):
        lo_v, hi_v = _get(latest, "lower"), _get(latest, "upper")
        point = float(latest_point)
        error_y = None
        interval_txt = ""
        if _finite(lo_v) and _finite(hi_v):
            error_y = {"type": "data", "symmetric": False, "array": [max(float(hi_v) - point, 0.0)],
                       "arrayminus": [max(point - float(lo_v), 0.0)], "color": SERIES["latest"],
                       "thickness": 1.5, "width": 7}
            interval_txt = f"<br>{cov_txt} interval: {pct(lo_v)} – {pct(hi_v)}"
        latest_name = "Latest forecast (full-history model)"
        names.append(latest_name)
        fig.add_trace(go.Scatter(
            x=[pd.Timestamp(latest_date)], y=[point], mode="markers", name=latest_name, legendrank=6,
            marker={"symbol": "diamond", "size": 12, "color": SERIES["latest"], "line": {"color": COLORS["text"], "width": 1.5}},
            error_y=error_y,
            hovertemplate=f"Latest forecast (full-history model): %{{y:.1%}}{interval_txt}<extra></extra>",
        ))

    end_x = p.index[-1]
    if latest_date is not None and not pd.isna(latest_date):
        end_x = max(pd.Timestamp(end_x), pd.Timestamp(latest_date))
    if "segment" in p.columns:
        holdout_rows = p.index[p["segment"].astype(str).to_numpy() == "holdout"]
        if len(holdout_rows):
            end_x = holdout_rows[-1]
    _vertical_marker(fig, holdout_start, "Final holdout →", shade_to=end_x)
    subtitle = _subtitle(f"Realised over t+1…t+{horizon}, plotted at forecast date t",
                         f"The last {horizon} sessions have no outcome yet")
    _finish(fig, title, subtitle, height=420, legend_names=names, date_x=True)
    fig.update_yaxes(title_text="Annualised volatility", tickformat=".0%", rangemode="tozero")
    return fig


def forecast_scatter(pred: pd.DataFrame | None, segment: str | None = "holdout") -> go.Figure:
    """Realised vs forecast volatility (log-log) for the ML model and the best baseline.

    Rows: ``segment`` rows (all rows when ``segment`` is None) where ``y_true``, ``pred_ml``,
    ``pred_hist`` and ``pred_ewma`` are all finite and positive, so every model is compared on
    the same dates. The best baseline is the one with the lower mean QLIKE on those rows (chosen
    ex post, which favours the baseline). The 45-degree line marks a perfect forecast.
    Consecutive points have overlapping target windows, so they are not independent observations.
    Rows with a non-positive value cannot sit on log axes and are excluded, so the subtitle's
    QLIKE can differ from the evaluation table only if such rows exist.
    """
    seg_txt = segment or "all"
    title = f"Realised vs forecast volatility ({seg_txt})"
    cols = ["y_true", "pred_ml", "pred_hist", "pred_ewma"]
    if pred is None or pred.empty or not set(cols).issubset(pred.columns):
        return empty_figure(title=title)
    rows = pred
    if segment is not None:
        if "segment" not in pred.columns:
            return empty_figure(title=title)
        rows = pred.loc[pred["segment"].astype(str) == segment]
    vals = rows[cols].apply(pd.to_numeric, errors="coerce")
    ok = np.isfinite(vals.to_numpy(dtype=float)).all(axis=1) & (vals.to_numpy(dtype=float) > 0).all(axis=1)
    vals = vals.loc[ok]
    if vals.empty:
        return empty_figure(title=title)
    y = vals["y_true"].to_numpy(dtype=float)
    losses = {"hist": qlike(y, vals["pred_hist"].to_numpy(dtype=float)),
              "ewma": qlike(y, vals["pred_ewma"].to_numpy(dtype=float))}
    best = min(losses, key=lambda k: (losses[k], k != "hist"))
    best_col = f"pred_{best}"
    dates = np.array([f"{pd.Timestamp(d):%Y-%m-%d}" for d in vals.index], dtype=object)
    fig = go.Figure()
    all_vals = np.concatenate([y, vals["pred_ml"].to_numpy(dtype=float), vals[best_col].to_numpy(dtype=float)])
    lo, hi = float(all_vals.min()) / 1.15, float(all_vals.max()) * 1.15
    fig.add_trace(go.Scatter(
        x=[lo, hi], y=[lo, hi], mode="lines", name="45° line (perfect forecast)",
        line={"color": SERIES["reference"], "width": 1}, hoverinfo="skip",
    ))
    best_name = f"{MODEL_LABELS[best]} (best baseline by QLIKE)"
    for col, name, color, key in ((best_col, best_name, SERIES[best], best), ("pred_ml", "Forecast (out-of-sample): ML", SERIES["ml"], "ml")):
        fig.add_trace(go.Scatter(
            x=vals[col].to_numpy(dtype=float), y=y, mode="markers", name=name, customdata=dates,
            marker={"color": color, "size": 7, "opacity": 0.65, "line": {"color": COLORS["bg"], "width": 0.8}},
            hovertemplate=(f"{name}<br>Date: %{{customdata}}<br>Forecast: %{{x:.1%}}<br>"
                           f"Realised: %{{y:.1%}}<extra></extra>"),
        ))
    short = {"hist": "hist-vol", "ewma": "EWMA"}[best]
    ml_loss = qlike(y, vals["pred_ml"].to_numpy(dtype=float))
    subtitle = _subtitle(_provenance("out_of_sample", f"{len(vals):,} out-of-sample forecasts, log axes"),
                         _date_range_text(vals.index),
                         f"Mean QLIKE: ML {_fmt_loss(ml_loss)} vs {short} {_fmt_loss(losses[best])}")
    _finish(fig, title, subtitle, height=440, legend_names=["45° line (perfect forecast)", best_name, "Forecast (out-of-sample): ML"],
            hovermode="closest")
    rng = [math.log10(lo), math.log10(hi)]
    ticks = _log_tickvals(lo, hi)
    tick_kw: dict[str, Any] = {"tickvals": ticks} if ticks else {}
    fig.update_xaxes(type="log", range=rng, tickformat=".0%", title_text="Forecast (annualised)", showspikes=False,
                     tickangle=0, **tick_kw)
    fig.update_yaxes(type="log", range=rng, tickformat=".0%", title_text="Realised (annualised)", showline=True,
                     scaleanchor="x", scaleratio=1, constrain="domain", **tick_kw)
    fig.update_xaxes(constrain="domain", constraintoward="left")
    return fig


def _fmt_loss(value: float) -> str:
    """Compact loss formatting used in chart subtitles (4 significant digits)."""
    return "—" if not _finite(value) else f"{float(value):.4g}"


def rolling_coverage_chart(rolling: pd.Series | None, nominal: float, window: int = 63) -> go.Figure:
    """Rolling realised coverage of the out-of-sample prediction interval vs its nominal level.

    ``rolling``: trailing ``window``-row hit rate (0..1) of the interval on labelled OOS rows,
    index = forecast date. Consecutive targets overlap, so the series is autocorrelated; the
    nominal level is a design target, not a guarantee.
    """
    title = "Rolling interval coverage (out-of-sample)"
    if rolling is None or _is_empty(rolling):
        return empty_figure(title=title)
    s = _to_series(rolling).dropna()
    if s.empty:
        return empty_figure(title=title)
    cov_name = f"Realised coverage, trailing {window} forecasts"
    fig = go.Figure()
    names: list[str] = []
    has_nominal = _finite(nominal)
    if has_nominal:
        nom_name = f"Nominal {pct(nominal, 0)}"
        names.append(nom_name)
        fig.add_trace(go.Scatter(
            x=[s.index[0], s.index[-1]], y=[float(nominal), float(nominal)], mode="lines", name=nom_name,
            line={"color": SERIES["reference"], "width": 1, "dash": "dash"}, hoverinfo="skip",
        ))
    names.append(cov_name)
    fig.add_trace(go.Scatter(
        x=s.index, y=s.to_numpy(), mode="lines", name=cov_name, line={"color": SERIES["ml"], "width": 2},
        hovertemplate=f"Coverage (last {window}): %{{y:.1%}}<extra></extra>",
    ))
    interval_txt = f"the {pct(nominal, 0)} interval" if has_nominal else "the interval"
    subtitle = _subtitle(f"Share of realised vols inside {interval_txt}",
                         "Overlapping targets make the series autocorrelated")
    _finish(fig, title, subtitle, height=340, legend_names=names, date_x=True)
    fig.update_yaxes(range=[0, 1.02], tickformat=".0%", title_text="Coverage")
    return fig


def tidy_fold_metrics(per_fold: pd.DataFrame | None, metric: str = "qlike",
                      models: Sequence[str] = ("ml", "hist", "ewma")) -> pd.DataFrame:
    """Melt a wide per-fold table into tidy ``[fold, model, value]`` rows.

    Accepted inputs:

    * the evaluation layer's wide table (``per_fold_table``): fold labels in the index (or a
      ``fold`` column) and one column per model named ``f"{metric}_{model}"`` (e.g.
      ``qlike_ml``, ``qlike_hist``); matching is case-insensitive;
    * an already tidy frame with ``fold`` and ``model`` columns and either ``value`` or a column
      named ``metric``.

    Optional ``n`` and ``segment`` columns are carried along. Fold order is preserved; models
    follow ``models`` order. Returns an empty frame with the tidy columns when nothing matches.
    """
    out_cols = ["fold", "model", "value", "n", "segment"]
    if per_fold is None or per_fold.empty:
        return pd.DataFrame(columns=out_cols)
    frame = per_fold.copy()
    if "fold" not in frame.columns:
        frame = frame.reset_index()
        first = frame.columns[0]
        if first != "fold":
            frame = frame.rename(columns={first: "fold"})
    lower = {str(c).lower(): c for c in frame.columns}
    records: list[dict[str, Any]] = []
    if "model" in frame.columns:
        value_col = "value" if "value" in frame.columns else lower.get(metric.lower())
        if value_col is None:
            return pd.DataFrame(columns=out_cols)
        for _, row in frame.iterrows():
            records.append({"fold": str(row["fold"]), "model": str(row["model"]), "value": row[value_col],
                            "n": row.get("n", np.nan), "segment": row.get("segment", "")})
    else:
        for _, row in frame.iterrows():
            for model in models:
                col = lower.get(f"{metric.lower()}_{model.lower()}")
                if col is None:
                    continue
                records.append({"fold": str(row["fold"]), "model": model, "value": row[col],
                                "n": row.get("n", np.nan), "segment": row.get("segment", "")})
    if not records:
        return pd.DataFrame(columns=out_cols)
    tidy = pd.DataFrame.from_records(records, columns=out_cols)
    tidy["value"] = pd.to_numeric(tidy["value"], errors="coerce").astype(float)
    tidy["n"] = pd.to_numeric(tidy["n"], errors="coerce")
    return tidy


_DEV_FOLD_NOTES: dict[bool | None, str] = {
    True: "Dev folds were used for model selection: optimistic",
    False: "Dev folds: no hyper-parameter search this run",
    None: "Dev folds are optimistic if used for tuning",
}
_FOLD_KEY = "D1…Dk: development folds. H: final holdout"


def fold_metric_chart(per_fold: pd.DataFrame | None, metric: str = "qlike",
                      dev_tuned: bool | None = None) -> go.Figure:
    """Grouped bars of a loss metric by validation fold (D1..Dk) and the final holdout (H).

    ``per_fold``: tidy ``[fold, model, value]`` (optional ``n``) or a wide per-fold table (melted
    with :func:`tidy_fold_metrics`). Lower is better for every supported metric.
    ``dev_tuned``: whether the hyper-parameter search ran on the dev folds (``cfg.model.tune``);
    it only changes the subtitle wording (dev results are optimistic when they were used for
    selection). ``None`` gives a neutral wording. The holdout category is labelled
    "H (final holdout)" on the axis.
    """
    m = metric.lower()
    label = _METRIC_TITLES.get(m, metric)
    title = f"{label} by validation fold (lower is better)"
    if per_fold is None or per_fold.empty:
        return empty_figure(title=title)
    tidy = per_fold if {"fold", "model", "value"}.issubset(per_fold.columns) else tidy_fold_metrics(per_fold, m)
    tidy = tidy.loc[np.isfinite(pd.to_numeric(tidy["value"], errors="coerce").to_numpy(dtype=float))] if not tidy.empty else tidy
    if tidy.empty:
        return empty_figure(title=title)
    folds = list(dict.fromkeys(str(f) for f in tidy["fold"]))
    models = list(dict.fromkeys(str(mm) for mm in tidy["model"]))
    fmt = ".3f" if m == "qlike" else ".1%"
    fig = go.Figure()
    names: list[str] = []
    for pos, model in enumerate(models):
        sub = tidy.loc[tidy["model"].astype(str) == model]
        name = MODEL_LABELS.get(model, model)
        names.append(name)
        n_vals = sub["n"].to_numpy() if "n" in sub.columns else np.full(len(sub), np.nan)
        fig.add_trace(go.Bar(
            x=sub["fold"].astype(str).to_numpy(), y=sub["value"].to_numpy(dtype=float), name=name,
            marker={"color": _series_color(model, pos)}, customdata=n_vals,
            hovertemplate=f"{name}: %{{y:{fmt}}} (n=%{{customdata:,.0f}})<extra></extra>",
        ))
    note = _subtitle(_FOLD_KEY, _DEV_FOLD_NOTES[None if dev_tuned is None else bool(dev_tuned)])
    _finish(fig, title, note, height=360, legend_names=names, hovermode="x unified")
    fig.update_layout(barmode="group", bargap=0.45, bargroupgap=0.1)
    ticktext = ["H (final holdout)" if f == "H" else f for f in folds]
    fig.update_xaxes(type="category", categoryorder="array", categoryarray=folds, tickvals=folds, ticktext=ticktext,
                     title_text="Fold", showspikes=False)
    fig.update_yaxes(tickformat=fmt, title_text=label + (" (annualised vol)" if m in ("mae", "rmse") else ""), rangemode="tozero")
    return fig


def per_year_chart(per_year: pd.DataFrame | None) -> go.Figure:
    """Diverging bars: ML QLIKE improvement vs the best baseline per calendar year.

    ``per_year``: index ``year`` (or a ``year`` column) and ``ml_vs_best_baseline_pct`` in
    percent units (``100 * (baseline - ml) / baseline``; positive = ML better). Optional ``n``,
    ``best_baseline`` and ``segment`` columns feed the hover text. Positive bars are green,
    negative bars red; the sign is also carried by the bar direction and the value label. When a
    ``segment`` column is present each year's tick shows it on a second line ("dev", "holdout",
    "dev + holdout" for "mixed"), so development years -- optimistic when used for tuning -- are
    not mistaken for holdout years.
    """
    title = "ML vs best baseline by calendar year (QLIKE)"
    if per_year is None or per_year.empty or "ml_vs_best_baseline_pct" not in per_year.columns:
        return empty_figure(title=title)
    frame = per_year.reset_index() if "year" not in per_year.columns else per_year.copy()
    if "year" not in frame.columns:
        frame = frame.rename(columns={frame.columns[0]: "year"})
    frame["value"] = pd.to_numeric(frame["ml_vs_best_baseline_pct"], errors="coerce")
    frame = frame.loc[np.isfinite(frame["value"].to_numpy(dtype=float))]
    if frame.empty:
        return empty_figure(title=title)
    years = [str(int(y)) if _finite(y) else str(y) for y in frame["year"]]
    values = frame["value"].to_numpy(dtype=float)
    colors = [SERIES["gain"] if v > 0 else SERIES["loss"] if v < 0 else COLORS["slate"] for v in values]
    n = frame["n"].to_numpy() if "n" in frame.columns else np.full(len(frame), np.nan)
    # pandas 3: astype(str) keeps missing values as float NaN, so convert element-wise.
    def _texts(col: str, default: str) -> np.ndarray:
        if col not in frame.columns:
            return np.full(len(frame), default, dtype=object)
        return np.array([default if _is_missing_scalar(v) else str(v) for v in frame[col]], dtype=object)

    best = np.array([MODEL_LABELS.get(b, b) for b in _texts("best_baseline", "best baseline")], dtype=object)
    seg = _texts("segment", "")
    custom = np.column_stack([n.astype(float), best.astype(object), seg.astype(object)])
    fig = go.Figure(go.Bar(
        x=years, y=values, marker={"color": colors}, name="ML improvement vs best baseline",
        text=[f"{v:+.1f}%" for v in values], textposition="outside", cliponaxis=False,
        textfont={"color": COLORS["text_muted"], "size": 11}, customdata=custom,
        hovertemplate=("%{x}: %{y:+.1f}% vs %{customdata[1]}<br>n = %{customdata[0]:,.0f} forecasts"
                       " · segment: %{customdata[2]}<extra></extra>"),
    ))
    subtitle = _subtitle("Positive: ML QLIKE below the better baseline's",
                         "Baseline chosen ex post; partial years are noisy")
    _finish(fig, title, subtitle, height=360, show_legend=False, hovermode="closest")
    fig.update_xaxes(type="category", title_text="Calendar year of forecast date", showspikes=False)
    if "segment" in frame.columns:
        seg_names = {"mixed": "dev + holdout"}
        ticktext = [
            f"{y}<br><span style='font-size:10px'>{seg_names.get(s, s)}</span>" if s else y
            for y, s in zip(years, seg, strict=True)
        ]
        fig.update_xaxes(tickvals=years, ticktext=ticktext)
    span = max(abs(values).max(), 1.0)
    fig.update_yaxes(ticksuffix="%", tickformat=".0f", zeroline=True, zerolinecolor=COLORS["axis"],
                     zerolinewidth=1, range=[-1.25 * span if values.min() < 0 else -0.1 * span,
                                             1.25 * span if values.max() > 0 else 0.1 * span],
                     title_text="QLIKE improvement")
    return fig


def importance_chart(table: pd.DataFrame | None, top_n: int = 15, label_col: str = "feature") -> go.Figure:
    """Horizontal bars of permutation importance with +/- 1 s.d. error bars.

    ``table``: columns ``label_col``, ``mean_increase``, ``std_increase`` (increase in held-out
    QLIKE when the feature, or group, is block-permuted). The ``top_n`` largest mean increases
    are shown, largest at the top. Bars with a non-positive mean increase (permuting did not
    hurt) are neutral grey. Importance is predictive, not causal, and correlated features share
    credit. ``label_col="group"`` (the evaluation layer's ``group_table``) titles the chart as
    feature-group importance (all features of a group permuted jointly).
    """
    if label_col == "group":
        title = "Permutation importance by feature group"
        method = "Held-out; a group's features permuted jointly"
    else:
        title = "Permutation importance by feature"
        method = "Held-out, block-permuted, one feature at a time"
    needed = {label_col, "mean_increase"}
    if table is None or table.empty or not needed.issubset(table.columns):
        return empty_figure(title=title)
    t = table.copy()
    t["mean_increase"] = pd.to_numeric(t["mean_increase"], errors="coerce")
    t["std_increase"] = pd.to_numeric(t["std_increase"], errors="coerce") if "std_increase" in t.columns else np.nan
    t = t.loc[np.isfinite(t["mean_increase"].to_numpy(dtype=float))]
    if t.empty:
        return empty_figure(title=title)
    t = t.sort_values("mean_increase", ascending=False, kind="mergesort").head(max(int(top_n), 1))
    t = t.iloc[::-1]  # Plotly draws the first category at the bottom
    mean = t["mean_increase"].to_numpy(dtype=float)
    std = np.nan_to_num(t["std_increase"].to_numpy(dtype=float), nan=0.0)
    colors = [SERIES["ml"] if v > 0 else COLORS["slate"] for v in mean]
    labels = t[label_col].astype(str).to_numpy()
    fig = go.Figure(go.Bar(
        x=mean, y=labels, orientation="h", marker={"color": colors}, width=0.62,
        error_x={"type": "data", "array": std, "color": COLORS["text_muted"], "thickness": 1.2, "width": 3},
        customdata=std, name="Mean QLIKE increase",
        hovertemplate="%{y}: %{x:.4f} ± %{customdata:.4f}<extra></extra>",
    ))
    height = int(min(560, max(320, 150 + 26 * len(t))))
    subtitle = _subtitle(method, "Mean ± 1 s.d. over repeats; predictive, not causal",
                         "Correlated features share credit")
    _finish(fig, title, subtitle, height=height, show_legend=False, hovermode="closest")
    fig.update_xaxes(title_text="QLIKE increase when permuted<br>(higher = more important)", tickformat=".3~f",
                     zeroline=True, zerolinecolor=COLORS["axis"], showspikes=False)
    fig.update_yaxes(type="category", showgrid=False, automargin=True)
    return fig


# =======================================================================================
# Backtests (simulated)
# =======================================================================================
# Provenance line shared by every backtest chart (hypothetical results, never live trading).
_SIMULATED = _provenance("simulated", "Simulated, not live trading")


def _ordered_items(data: Mapping[str, pd.Series] | None) -> list[tuple[str, pd.Series]]:
    """Non-empty float series keyed by strategy, in canonical order (buy_hold, vt_hist, vt_ml, others)."""
    if not data:
        return []
    by_key: dict[str, pd.Series] = {}
    for key, s in data.items():
        if s is None:
            continue
        series = _to_series(s).dropna()
        if not series.empty:
            by_key[str(key)] = series
    return [(k, by_key[k]) for k in _ordered_strategy_keys(list(by_key))]


def _strategy_name(key: str, labels: Mapping[str, str] | None) -> str:
    if labels and key in labels:
        return str(labels[key])
    return STRATEGY_LABELS.get(key, key)


def _strategy_lines(items: list[tuple[str, pd.Series]], labels: Mapping[str, str] | None,
                    fmt: str, shape: str = "linear") -> tuple[go.Figure, list[str]]:
    fig = go.Figure()
    names: list[str] = []
    fallback = 0
    for key, s in items:
        name = _strategy_name(key, labels)
        names.append(name)
        if key in SERIES:
            color = SERIES[key]
        else:
            color = _series_color(f"__{key}", fallback)
            fallback += 1
        fig.add_trace(go.Scatter(
            x=s.index, y=s.to_numpy(dtype=float), mode="lines", name=name, line={"color": color, "width": 1.8, "shape": shape},
            hovertemplate=f"{name}: %{{y:{fmt}}}<extra></extra>",
        ))
    return fig, names


def equity_chart(equities: Mapping[str, pd.Series] | None, labels: Mapping[str, str] | None = None,
                 holdout_start: Any = None, log_scale: bool = False, y_unit: str | None = None) -> go.Figure:
    """Simulated net equity curves of the backtested strategies (identical dates for all).

    ``equities``: strategy key (``buy_hold``, ``vt_hist``, ``vt_ml``, ...) -> equity Series.
    ``holdout_start``: optional vertical marker where the final forecast holdout begins.
    ``y_unit``: optional unit of the portfolio value (the listing currency) for the axis title.
    """
    title = "Simulated net equity"
    items = _ordered_items(equities)
    if not items:
        return empty_figure(title=title)
    fig, names = _strategy_lines(items, labels, _value_hover_format(np.concatenate([s.to_numpy() for _, s in items])))
    end = max(s.index[-1] for _, s in items)
    _vertical_marker(fig, holdout_start, "Final holdout →", shade_to=end)
    _finish(fig, title, _subtitle(_SIMULATED, "Out-of-sample forecasts, net of illustrative costs"),
            height=400, legend_names=names, date_x=True)
    fig.update_yaxes(title_text=_unit_title("Portfolio value", y_unit, log_scale),
                     type="log" if log_scale else "linear", tickformat=_VALUE_TICKFORMAT)
    return fig


def drawdown_chart(equities: Mapping[str, pd.Series] | None, labels: Mapping[str, str] | None = None) -> go.Figure:
    """Simulated drawdowns ``equity / running max(equity) - 1`` (0 at new highs, negative below)."""
    title = "Simulated drawdowns"
    items = _ordered_items(equities)
    if not items:
        return empty_figure(title=title)
    dd_items = [(k, s / s.cummax() - 1.0) for k, s in items]
    fig, names = _strategy_lines(dd_items, labels, ".1%")
    worst = min(float(d.min()) for _, d in dd_items)
    _finish(fig, title, _subtitle(_SIMULATED, "Decline from the running peak of net equity"), height=340,
            legend_names=names, date_x=True)
    fig.update_yaxes(tickformat=".0%", title_text="Drawdown", range=[min(worst * 1.08, -0.01), 0.005])
    return fig


def exposure_chart(weights: Mapping[str, pd.Series] | None, labels: Mapping[str, str] | None = None) -> go.Figure:
    """Simulated exposure (the security's weight at each close, 0-100 %); the rest is cash.

    Lower average exposure mechanically lowers volatility; it does not by itself show
    forecasting skill.
    """
    title = "Simulated exposure to the security"
    items = _ordered_items(weights)
    if not items:
        return empty_figure(title=title)
    fig, names = _strategy_lines(items, labels, ".0%", shape="hv")
    _finish(fig, title,
            _subtitle(_SIMULATED, "Weight of the security at each close, rest in cash", "No leverage, no shorting"),
            height=340, legend_names=names, date_x=True)
    fig.update_yaxes(range=[0, 1.05], tickformat=".0%", title_text="Weight in the security")
    return fig


def rolling_annualized_vol(returns: pd.Series, window: int = 63, trading_days: int = TRADING_DAYS) -> pd.Series:
    """Trailing annualised volatility of daily returns.

    ``vol_t = sqrt(trading_days) * std(r_{t-window+1} .. r_t)`` with the sample standard
    deviation (ddof = 1); NaN until ``window`` observations are available (trailing window only,
    never centred).
    """
    r = _to_series(returns)
    return r.rolling(window, min_periods=window).std(ddof=1) * math.sqrt(trading_days)


def rolling_vol_chart(returns: Mapping[str, pd.Series] | None, labels: Mapping[str, str] | None,
                      target_vol: float, window: int = 63) -> go.Figure:
    """Rolling realised volatility of each simulated strategy's daily net returns vs the target.

    See :func:`rolling_annualized_vol` for the estimator. ``target_vol`` is decimal (0.10 = 10 %).
    """
    title = f"Simulated rolling {window}-session volatility"
    items = _ordered_items(returns)
    if not items:
        return empty_figure(title=title)
    vol_items = [(k, rolling_annualized_vol(s, window).dropna()) for k, s in items]
    vol_items = [(k, v) for k, v in vol_items if not v.empty]
    if not vol_items:
        return empty_figure(f"{NO_DATA}: fewer than {window} returns", title=title)
    fig, names = _strategy_lines(vol_items, labels, ".1%")
    if _finite(target_vol):
        start = min(v.index[0] for _, v in vol_items)
        end = max(v.index[-1] for _, v in vol_items)
        tname = f"Target vol {pct(target_vol, 0)}"
        names.append(tname)
        fig.add_trace(go.Scatter(x=[start, end], y=[target_vol, target_vol], mode="lines", name=tname,
                                 line={"color": SERIES["reference"], "width": 1, "dash": "dash"}, hoverinfo="skip"))
    _finish(fig, title, _subtitle(_SIMULATED, f"Trailing {window}-session s.d. of daily net returns"),
            height=340, legend_names=names, date_x=True)
    fig.update_yaxes(tickformat=".0%", title_text="Annualised volatility", rangemode="tozero")
    return fig


def cost_sensitivity_chart(df: pd.DataFrame | None, metric: str = "sharpe",
                           labels: Mapping[str, str] | None = None) -> go.Figure:
    """Simulated net ``metric`` (default Sharpe ratio) as a function of the cost assumption.

    ``df``: tidy frame with ``cost_bps``, ``strategy`` and ``metric`` columns (either may also be
    index levels). Cost levels are illustrative bps of traded notional.
    """
    pretty = {"sharpe": "Sharpe ratio", "cagr": "CAGR", "total_cost": "Total costs"}.get(metric, metric)
    title = f"Simulated net {pretty} vs cost assumption"
    if df is None or df.empty:
        return empty_figure(title=title)
    frame = df.reset_index() if not {"cost_bps", "strategy"}.issubset(df.columns) else df.copy()
    if not {"cost_bps", "strategy", metric}.issubset(frame.columns):
        return empty_figure(title=title)
    frame["cost_bps"] = pd.to_numeric(frame["cost_bps"], errors="coerce")
    frame[metric] = pd.to_numeric(frame[metric], errors="coerce")
    frame = frame.loc[np.isfinite(frame["cost_bps"].to_numpy(dtype=float)) & np.isfinite(frame[metric].to_numpy(dtype=float))]
    if frame.empty:
        return empty_figure(title=title)
    tick_fmt = ".0%" if metric == "cagr" else (",.0f" if metric == "total_cost" else ".2f")
    fmt = ".2%" if metric == "cagr" else tick_fmt  # hover: CAGRs 5.6% and 5.1% must not both read "6%"/"5%"
    fig = go.Figure()
    names: list[str] = []
    fallback = 0
    for key in _ordered_strategy_keys(list(dict.fromkeys(frame["strategy"].astype(str)))):
        sub = frame.loc[frame["strategy"].astype(str) == key].sort_values("cost_bps")
        name = _strategy_name(key, labels)
        names.append(name)
        if key in SERIES:
            color = SERIES[key]
        else:
            color = _series_color(f"__{key}", fallback)
            fallback += 1
        fig.add_trace(go.Scatter(
            x=sub["cost_bps"].to_numpy(dtype=float), y=sub[metric].to_numpy(dtype=float), mode="lines+markers",
            name=name, line={"color": color, "width": 2}, marker={"size": 8, "color": color, "line": {"color": COLORS["bg"], "width": 2}},
            hovertemplate=f"{name}: %{{y:{fmt}}}<extra></extra>",
        ))
    _finish(fig, title, _subtitle(_SIMULATED, "Illustrative costs: commission + slippage, in bps"),
            height=340, legend_names=names, hovermode="x unified")
    fig.update_xaxes(title_text="Cost per trade (bps of traded notional)", showspikes=True, hoverformat=",.0f")
    fig.update_yaxes(title_text=pretty + " (net)", tickformat=tick_fmt, zeroline=True, zerolinecolor=COLORS["axis"])
    return fig


def annual_returns_chart(df: pd.DataFrame | None, labels: Mapping[str, str] | None = None) -> go.Figure:
    """Grouped bars of simulated calendar-year net returns (index = year, columns = strategies).

    The first and last years are usually partial (measured from the backtest start / to the
    last session).
    """
    title = "Simulated calendar-year net returns"
    if df is None or df.empty:
        return empty_figure(title=title)
    frame = df.apply(pd.to_numeric, errors="coerce")
    frame = frame.loc[:, frame.notna().any(axis=0)]
    if frame.empty or not frame.notna().to_numpy().any():
        return empty_figure(title=title)
    years = [str(int(y)) if _finite(y) else str(y) for y in frame.index]
    fig = go.Figure()
    names: list[str] = []
    fallback = 0
    by_name = {str(c): c for c in frame.columns}
    for k in _ordered_strategy_keys(list(by_name)):
        key = by_name[k]
        name = _strategy_name(k, labels)
        names.append(name)
        if k in SERIES:
            color = SERIES[k]
        else:
            color = _series_color(f"__{k}", fallback)
            fallback += 1
        fig.add_trace(go.Bar(x=years, y=frame[key].to_numpy(dtype=float), name=name, marker={"color": color},
                             hovertemplate=f"{name}: %{{y:.1%}}<extra></extra>"))
    _finish(fig, title, _subtitle(_SIMULATED, "Net of illustrative costs; end years are partial"), height=360,
            legend_names=names, hovermode="x unified")
    fig.update_layout(barmode="group", bargap=0.4, bargroupgap=0.1)
    fig.update_xaxes(type="category", title_text="Calendar year", showspikes=False)
    fig.update_yaxes(tickformat=".0%", title_text="Net return", zeroline=True, zerolinecolor=COLORS["axis"])
    return fig

