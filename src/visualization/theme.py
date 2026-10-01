"""Visual design system of VolatilityLab (Python side).

``design/tokens.json`` (project root) is the single source of truth for colour, typography and
chart styling. The web frontend turns the same file into CSS custom properties; this module turns
it into Python constants and the ``aqrt_dark`` Plotly template, so a chart rendered by plotly.js
inside a frontend panel uses exactly the panel's colours and fonts. Nothing here hard-codes a
colour: change a token in ``design/tokens.json`` and both sides follow.

* ``TOKENS``       - the parsed token file (read once at import; :func:`load_tokens` re-reads it).
* ``COLORS``       - ``tokens.color`` verbatim: surfaces (``bg``, ``surface``, ``surface_alt``,
                     ``border``, ``border_strong``), chart lines (``grid``, ``axis``), inks
                     (``text``, ``text_muted``, ``text_faint``), accents (``teal``, ``blue``,
                     ``amber``, ``red``, ``green``, ``violet``, ``slate``), ``focus`` and
                     ``on_accent`` (dark ink on accent fills).
* ``SERIES``       - semantic mapping *meaning -> colour* used by every chart, so that the same
                     thing always has the same colour across the app:

                     =====================================  ===================================
                     meaning                                colour
                     =====================================  ===================================
                     observed price / realised volatility   blue
                     ML forecast (out-of-sample)            teal
                     historical-vol baseline, buy & hold    slate (neutral, de-emphasised)
                     EWMA baseline, retrospective fits      violet
                     prediction-interval band               teal at ``chart.interval_alpha``
                     simulated results / warnings           amber
                     gains / losses                         green / red
                     =====================================  ===================================

* ``SERIES_DASH``  - the second, non-colour channel for lines that share a chart (baselines are
                     dotted / dashed, the forecast and observed lines solid).
* ``REGIME_COLORS`` / ``REGIME_GLYPHS`` - categorical colour and Plotly marker symbol per
                     mixture-model state (S1..S8, fixed order, never cycled).
* ``FONT_STACK`` / ``MONO_STACK`` - ``tokens.font.sans`` / ``tokens.font.mono`` (Fira Sans and
                     Fira Code first; the frontend bundles both, nothing is downloaded).
* ``INTERVAL_ALPHA`` / ``DEFAULT_HEIGHT`` - ``tokens.chart.interval_alpha`` / ``default_height``.
* ``TEMPLATE_NAME`` (``"aqrt_dark"``) - a registered Plotly template; ``apply_template(fig)``.
* ``pct`` / ``num`` / ``date`` - display formatters (internal values stay decimal).
* ``PLOTLY_CONFIG`` - the plotly.js ``config`` for rendering; the web frontend mirrors it in
  ``web/src/components/plotly.ts``.

Accessibility (enforced by ``tests/test_design_tokens.py``)
-----------------------------------------------------------
WCAG 2.x contrast is computed from the token file itself: every text ink (``text_roles.allowed``)
is >= 4.5:1 on ``bg``, ``surface`` and ``surface_alt``; ``grid``, ``axis`` and ``border_strong``
are >= 3:1 on ``surface`` and ``bg``; accents, regime colours and ``focus`` are >= 3:1. The
template only uses text inks for text (ticks, titles, legend, hover labels on ``surface_alt``).
Colour is never the only channel: baselines also differ by dash pattern, and every chart has a
legend and hover text. Earlier shade adjustments (violet, slate, text_faint) were validated with
an OKLab distance / colour-vision-deficiency check and are recorded in the token file's values.

Rendering note
--------------
Charts are serialised with ``fig.to_json()`` and drawn by plotly.js in panels from ~320 px to
~1400 px wide with ``responsive: true``: no figure sets a width, titles and legends reserve their
own space (``automargin``), and no figure defines animation frames or ``layout.transition``.
"""

from __future__ import annotations

import datetime as _dt
import json
import logging
import math
import re
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio

logger = logging.getLogger(__name__)

__all__ = [
    "COLORS",
    "SERIES",
    "SERIES_DASH",
    "REGIME_COLORS",
    "REGIME_GLYPHS",
    "FONT_STACK",
    "MONO_STACK",
    "INTERVAL_ALPHA",
    "TEMPLATE_NAME",
    "DEFAULT_HEIGHT",
    "PLOTLY_CONFIG",
    "TOKENS",
    "TOKENS_PATH",
    "load_tokens",
    "register_template",
    "apply_template",
    "with_alpha",
    "regime_color",
    "pct",
    "num",
    "date",
]

# ---------------------------------------------------------------------------------------
# Design tokens (design/tokens.json)
# ---------------------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
TOKENS_PATH: Path = PROJECT_ROOT / "design" / "tokens.json"

_HEX = re.compile(r"^#[0-9A-Fa-f]{6}$")
# Colour keys the Python side relies on: every key of the pre-token palette plus the chart lines
# (grid, axis), the strong border, the focus ring and the dark ink for accent fills.
_REQUIRED_COLORS: tuple[str, ...] = (
    "bg", "surface", "surface_alt", "border", "border_strong", "grid", "axis",
    "text", "text_muted", "text_faint", "focus",
    "teal", "blue", "amber", "red", "green", "violet", "slate", "on_accent",
)
_REQUIRED_CHART: tuple[str, ...] = (
    "font_size", "title_size", "tick_size", "grid_dash", "grid_width", "line_width",
    "interval_alpha", "default_height",
)


def load_tokens(path: Path | str | None = None) -> dict[str, Any]:
    """Read and validate the design-token file (default: ``<project root>/design/tokens.json``).

    Raises ``FileNotFoundError`` when the file is missing and ``ValueError`` when it is not valid
    JSON or lacks a token this module needs (the message names the file and every bad key).
    """
    p = Path(path) if path is not None else TOKENS_PATH
    if not p.is_file():
        raise FileNotFoundError(
            f"Design tokens not found at {p}. design/tokens.json (at the project root) is the single "
            "source of colour, type and chart tokens for the Plotly template and the web frontend; "
            "restore it, and make sure deployments copy the design/ directory next to src/."
        )
    try:
        tokens = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Design tokens file {p} is not valid JSON: {exc}") from exc
    if not isinstance(tokens, dict):
        raise ValueError(f"Design tokens file {p} must contain a JSON object")
    problems: list[str] = []
    colors = tokens.get("color")
    if not isinstance(colors, dict):
        problems.append("color (object)")
        colors = {}
    for key in _REQUIRED_COLORS:
        value = colors.get(key)
        if not (isinstance(value, str) and _HEX.match(value)):
            problems.append(f"color.{key} (#RRGGBB)")
    regime = tokens.get("regime")
    if not (isinstance(regime, list) and regime and all(isinstance(c, str) and _HEX.match(c) for c in regime)):
        problems.append("regime (non-empty list of #RRGGBB)")
    glyphs = tokens.get("regime_glyph")
    if not (isinstance(glyphs, list) and isinstance(regime, list) and len(glyphs) == len(regime)):
        problems.append("regime_glyph (one Plotly marker symbol per regime colour)")
    font = tokens.get("font")
    for key in ("sans", "mono"):
        if not (isinstance(font, dict) and isinstance(font.get(key), str) and font.get(key)):
            problems.append(f"font.{key} (font-family stack)")
    chart = tokens.get("chart")
    for key in _REQUIRED_CHART:
        if not (isinstance(chart, dict) and key in chart):
            problems.append(f"chart.{key}")
    if not isinstance(tokens.get("provenance"), dict):
        problems.append("provenance (object)")
    if problems:
        raise ValueError(f"Design tokens file {p} is missing or has invalid tokens: {', '.join(problems)}")
    return tokens


TOKENS: dict[str, Any] = load_tokens()
_CHART: dict[str, Any] = TOKENS["chart"]

# ---------------------------------------------------------------------------------------
# Palette tokens
# ---------------------------------------------------------------------------------------
COLORS: dict[str, str] = {str(k): str(v) for k, v in TOKENS["color"].items()}


def with_alpha(hex_color: str, alpha: float) -> str:
    """Return ``"rgba(r, g, b, alpha)"`` for a ``#RRGGBB`` colour.

    ``alpha`` is clipped to [0, 1]. Raises ``ValueError`` for malformed hex strings.
    """
    h = hex_color.strip().lstrip("#")
    if len(h) != 6:
        raise ValueError(f"expected #RRGGBB, got {hex_color!r}")
    r, g, b = (int(h[i : i + 2], 16) for i in (0, 2, 4))
    a = min(max(float(alpha), 0.0), 1.0)
    return f"rgba({r}, {g}, {b}, {a:.3g})"


INTERVAL_ALPHA: float = float(_CHART["interval_alpha"])

SERIES: dict[str, str] = {
    # observed history
    "observed": COLORS["blue"],
    "price": COLORS["blue"],
    "realized_vol": COLORS["blue"],
    # forecasts
    "ml": COLORS["teal"],
    "forecast": COLORS["teal"],
    "latest": COLORS["teal"],
    "interval": with_alpha(COLORS["teal"], INTERVAL_ALPHA),
    # baselines
    "hist": COLORS["slate"],
    "ewma": COLORS["violet"],
    # simulated strategies
    "buy_hold": COLORS["slate"],
    "vt_hist": COLORS["blue"],
    "vt_ml": COLORS["teal"],
    "simulated": COLORS["amber"],
    # polarity / status
    "gain": COLORS["green"],
    "loss": COLORS["red"],
    "warning": COLORS["amber"],
    "retrospective": COLORS["violet"],
    # reference lines (targets, nominal levels, 45-degree lines)
    "reference": COLORS["text_muted"],
}

# Secondary (non-colour) encoding for lines that share a chart. These are chart-level styles: the
# ``provenance.*.line`` tokens style the frontend's provenance marks, while inside one chart the
# solid forecast line must stay distinct from the dashed EWMA and dotted historical-vol baselines.
SERIES_DASH: dict[str, str] = {
    "observed": "solid",
    "ml": "solid",
    "hist": "dot",
    "ewma": "dash",
    "buy_hold": "solid",
    "vt_hist": "solid",
    "vt_ml": "solid",
}

# Categorical colours and Plotly marker symbols for regime states S1..S8 (fixed order, never
# cycled). Colour is paired with the symbol wherever states are drawn as markers.
REGIME_COLORS: tuple[str, ...] = tuple(str(c) for c in TOKENS["regime"])
REGIME_GLYPHS: tuple[str, ...] = tuple(str(g) for g in TOKENS["regime_glyph"])


def regime_color(state_id: int) -> str:
    """Colour for regime state ``state_id`` (1-based: S1 -> ``REGIME_COLORS[0]``).

    States outside 1..8 get the neutral ``text_faint`` colour rather than a recycled hue, so two
    states can never silently share a colour.
    """
    try:
        k = int(state_id)
    except (TypeError, ValueError):
        return COLORS["text_faint"]
    if 1 <= k <= len(REGIME_COLORS):
        return REGIME_COLORS[k - 1]
    return COLORS["text_faint"]


# ---------------------------------------------------------------------------------------
# Typography
# ---------------------------------------------------------------------------------------
FONT_STACK: str = str(TOKENS["font"]["sans"])
MONO_STACK: str = str(TOKENS["font"]["mono"])

# ---------------------------------------------------------------------------------------
# Plotly template
# ---------------------------------------------------------------------------------------
TEMPLATE_NAME: str = "aqrt_dark"
DEFAULT_HEIGHT: int = int(_CHART["default_height"])
_TRANSPARENT = "rgba(0,0,0,0)"
_FONT_SIZE: float = float(_CHART["font_size"])
_TITLE_SIZE: float = float(_CHART["title_size"])
_TICK_SIZE: float = float(_CHART["tick_size"])
_SEMIBOLD: int = int((TOKENS.get("weight") or {}).get("semibold", 600))


def _axis_style() -> dict[str, Any]:
    return {
        "gridcolor": COLORS["grid"],
        "gridwidth": _CHART["grid_width"],
        "griddash": _CHART["grid_dash"],
        "zeroline": False,
        "zerolinecolor": COLORS["axis"],
        "zerolinewidth": 1,
        "showline": True,
        "linecolor": COLORS["axis"],
        "linewidth": 1,
        "ticks": "",
        "tickfont": {"color": COLORS["text_muted"], "size": _TICK_SIZE, "family": FONT_STACK},
        "title": {"font": {"color": COLORS["text_muted"], "size": _FONT_SIZE, "family": FONT_STACK}, "standoff": 8},
        "automargin": True,
        "showspikes": False,
        "spikecolor": COLORS["text_faint"],
        "spikethickness": 1,
        "spikedash": "solid",
        "spikemode": "across",
        "spikesnap": "cursor",
        "layer": "below traces",
    }


def _build_template() -> go.layout.Template:
    x_axis = _axis_style()
    x_axis["showspikes"] = True  # vertical crosshair on time axes (hover is 'x unified')
    y_axis = _axis_style()
    y_axis["showline"] = False
    layout = go.Layout(
        paper_bgcolor=_TRANSPARENT,
        plot_bgcolor=_TRANSPARENT,
        font={"family": FONT_STACK, "size": _FONT_SIZE, "color": COLORS["text"]},
        # Title + subtitle hang from the container's top-left corner and reserve their own height
        # (automargin with yref="container"); the legend sits on top of the plot area and pushes
        # the margin by its own (wrapped) height. Plotly adds the two, so they never overlap at
        # any panel width.
        title={
            "font": {"family": FONT_STACK, "size": _TITLE_SIZE, "color": COLORS["text"], "weight": _SEMIBOLD},
            "subtitle": {"font": {"family": FONT_STACK, "size": _FONT_SIZE, "color": COLORS["text_muted"]}},
            "x": 0.0,
            "xanchor": "left",
            "xref": "container",
            "y": 1.0,
            "yanchor": "top",
            "yref": "container",
            "pad": {"t": 8, "b": 10, "l": 0, "r": 0},
            "automargin": True,
        },
        colorway=[
            COLORS["teal"],
            COLORS["blue"],
            COLORS["amber"],
            COLORS["violet"],
            COLORS["slate"],
            COLORS["green"],
            COLORS["red"],
        ],
        # Small base margins: axes, title and legend add exactly the room they need.
        margin={"l": 8, "r": 12, "t": 8, "b": 8, "pad": 0, "autoexpand": True},
        height=DEFAULT_HEIGHT,
        hovermode="x unified",
        hoverdistance=30,
        spikedistance=-1,
        hoverlabel={
            "bgcolor": COLORS["surface_alt"],
            "bordercolor": COLORS["border_strong"],
            "font": {"family": FONT_STACK, "size": _FONT_SIZE, "color": COLORS["text"]},
            "align": "left",
            "namelength": -1,
        },
        legend={
            # Horizontal legend on top of the plot area; plotly.js wraps it onto as many rows as
            # the panel width needs and grows the top margin to match.
            "orientation": "h",
            "xref": "paper",
            "yref": "paper",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "left",
            "x": 0.0,
            "bgcolor": _TRANSPARENT,
            "borderwidth": 0,
            "font": {"family": FONT_STACK, "size": _FONT_SIZE, "color": COLORS["text_muted"]},
            "itemsizing": "constant",
            "traceorder": "normal",  # Plotly reverses the order for fills/stacks otherwise
            "tracegroupgap": 4,
            "title": {"text": ""},
        },
        xaxis=x_axis,
        yaxis=y_axis,
        separators=".,",
        barcornerradius=3,
        bargap=0.35,
        modebar={"bgcolor": _TRANSPARENT, "color": COLORS["text_muted"], "activecolor": COLORS["text"]},
        annotationdefaults={"font": {"family": FONT_STACK, "size": _TICK_SIZE, "color": COLORS["text_muted"]},
                            "showarrow": False},
        shapedefaults={"line": {"color": COLORS["axis"], "width": 1}},
        coloraxis={"colorbar": {"outlinewidth": 0, "tickfont": {"color": COLORS["text_muted"], "size": _TICK_SIZE}}},
    )
    data = {
        "scatter": [go.Scatter(line={"width": _CHART["line_width"]})],
        "bar": [go.Bar(marker={"line": {"width": 0}})],
        "heatmap": [go.Heatmap(colorbar={"outlinewidth": 0,
                                         "tickfont": {"color": COLORS["text_muted"], "size": _TICK_SIZE}})],
    }
    return go.layout.Template(layout=layout, data=data)


def register_template(force: bool = False) -> str:
    """Register the ``aqrt_dark`` template with ``plotly.io.templates`` (idempotent).

    The global default template is **not** changed; charts opt in via :func:`apply_template`.
    Returns the template name.
    """
    if force or TEMPLATE_NAME not in pio.templates:
        pio.templates[TEMPLATE_NAME] = _build_template()
        logger.debug("Registered Plotly template %s", TEMPLATE_NAME)
    return TEMPLATE_NAME


def apply_template(fig: go.Figure) -> go.Figure:
    """Apply the ``aqrt_dark`` template to ``fig`` in place and return it.

    Background colours and the base font are also written to the figure's *top-level* layout:
    top-level values take precedence over template values, so a renderer that fills unset
    top-level values with its own theme cannot replace them. The backgrounds are
    transparent so the chart sits on the frontend's surface panel.
    """
    register_template()
    fig.update_layout(
        template=pio.templates[TEMPLATE_NAME],
        paper_bgcolor=_TRANSPARENT,
        plot_bgcolor=_TRANSPARENT,
        font={"family": FONT_STACK, "size": _FONT_SIZE, "color": COLORS["text"]},
    )
    return fig


register_template()

# plotly.js ``config`` for rendering: responsive, no logo, no lasso/select tools.
PLOTLY_CONFIG: dict[str, Any] = {
    "displaylogo": False,
    "responsive": True,
    "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d", "toggleSpikelines"],
    "toImageButtonOptions": {"format": "png", "scale": 2},
}

# ---------------------------------------------------------------------------------------
# Formatters (display only; internal values stay decimal)
# ---------------------------------------------------------------------------------------
MISSING: str = "—"  # em dash for "not available"


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def pct(value: Any, digits: int = 1, signed: bool = False, is_percent: bool = False) -> str:
    """Format a decimal as a percentage string: ``pct(0.1234) == "12.3%"``.

    ``is_percent=True`` means the value is already in percent units (e.g. a relative
    improvement of 3.2 -> ``"3.2%"``). ``signed=True`` prefixes ``+`` for positive values.
    Missing / non-finite values render as an em dash.
    """
    if _is_missing(value):
        return MISSING
    try:
        x = float(value)
    except (TypeError, ValueError):
        return MISSING
    if not math.isfinite(x):
        return MISSING
    x = x if is_percent else 100.0 * x
    if round(x, digits) == 0:
        x = 0.0  # avoid "-0.0%"
    sign = "+" if signed else ""
    return f"{x:{sign},.{digits}f}%"


def num(value: Any, digits: int = 2, signed: bool = False, compact: bool = False) -> str:
    """Format a number with thousands separators: ``num(12345.678) == "12,345.68"``.

    ``compact=True`` abbreviates large magnitudes (``1.2K``, ``3.4M``, ``5.6B``) using ``digits``
    decimals; the unit is chosen *after* rounding, so 999,950 with one decimal is ``"1.0M"``
    rather than ``"1000.0K"``. Missing / non-finite values render as an em dash.
    """
    if _is_missing(value):
        return MISSING
    try:
        x = float(value)
    except (TypeError, ValueError):
        return MISSING
    if not math.isfinite(x):
        return MISSING
    sign = "+" if signed else ""
    if compact:
        units = ((1e9, "B"), (1e6, "M"), (1e3, "K"))
        for k, (threshold, suffix) in enumerate(units):
            if abs(x) >= threshold:
                scaled = x / threshold
                # 999,950 -> 999.95K prints as "1000.0K" at 1 decimal: promote to the next unit.
                if k > 0 and float(f"{abs(scaled):.{digits}f}") >= 1000:
                    threshold, suffix = units[k - 1]
                    scaled = x / threshold
                return f"{scaled:{sign}.{digits}f}{suffix}"
    if round(x, digits) == 0:
        x = 0.0
    return f"{x:{sign},.{digits}f}"


def date(value: Any, fmt: str = "%Y-%m-%d") -> str:
    """Format a date-like value (``Timestamp``, ``date``, ISO string) as ``YYYY-MM-DD``.

    Missing or unparseable values render as an em dash.
    """
    if _is_missing(value):
        return MISSING
    if isinstance(value, (_dt.date, _dt.datetime, pd.Timestamp)):
        return pd.Timestamp(value).strftime(fmt)
    try:
        return pd.Timestamp(value).strftime(fmt)
    except (TypeError, ValueError):
        return MISSING
