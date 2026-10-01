"""Plotly builders the API needs beyond :mod:`src.visualization.charts`.

* :func:`state_probability_figure` -- current posterior membership probabilities (ported
  from a helper of the former interface).
* :func:`regime_scatter` -- flat twin of the 3D regime-space scene: 20-session volatility versus
  60-session momentum of the causal out-of-sample sessions, colour AND marker shape per state,
  the last session highlighted.
* :func:`vol_landscape_heatmap` -- flat twin of the 3D volatility landscape: the scene's ``z``
  grid (windows x sampled sessions) with exact values on hover.

All builders are pure, style figures with :func:`src.visualization.theme.apply_template` and
plot the values exactly as given (no rescaling; axes format decimals as percentages). They follow
the layout rules of :mod:`src.visualization.charts`: no hand-sized margins (the template's title,
legend and axes reserve their own room), titles of at most :data:`TITLE_MAX_CHARS` characters and
at most :data:`SUBTITLE_MAX_LINES` subtitle lines of at most :data:`SUBTITLE_LINE_CHARS`
characters, because plotly.js never wraps text and a longer line is clipped in a ~320 px panel.
Longer explanations (such as a scene's full sampling note) belong in the page, not in the figure.
"""

from __future__ import annotations

import textwrap
from collections.abc import Mapping
from typing import Any

import plotly.graph_objects as go

from src.api.models import RegimeSpaceScene, VolatilityLandscapeScene
from src.reporting.markdown import fmt_int, fmt_pct, fmt_vol
from src.visualization import charts
from src.visualization.theme import COLORS, apply_template, regime_color, with_alpha

#: Layout limits shared with :mod:`src.visualization.charts` (checked in tests/test_charts.py).
TITLE_MAX_CHARS = 48
SUBTITLE_LINE_CHARS = 52
SUBTITLE_MAX_LINES = 3


def subtitle(*sentences: str | None, width: int = SUBTITLE_LINE_CHARS) -> str:
    """Subtitle text: each sentence wrapped at word boundaries into lines of at most ``width``
    characters, all lines joined with ``<br>`` (plotly.js does not wrap text by itself)."""
    lines: list[str] = []
    for sentence in sentences:
        if sentence:
            lines += textwrap.wrap(str(sentence), width=width, break_long_words=False, break_on_hyphens=False)
    return "<br>".join(lines)


# ---------------------------------------------------------------------------------------
# Current membership probabilities (port of the former UI helper)
# ---------------------------------------------------------------------------------------
def state_probability_figure(probabilities: Mapping[str, Any], labels: Mapping[Any, str] | None) -> go.Figure:
    """Horizontal bars of the current posterior membership probability of every mixture state.

    The values are plotted as given (they sum to 1 within the fitted mixture); states are ordered
    by id so the chart never implies a ranking by probability.
    """
    rows: list[tuple[int, float]] = []
    for key, value in dict(probabilities or {}).items():
        try:
            sid = charts.state_id(key)
            val = float(value)
        except (TypeError, ValueError):
            continue
        rows.append((sid, val))
    title = "Membership probabilities, last session"
    if not rows:
        return charts.empty_figure(title=title, height=220)
    rows.sort(key=lambda t: t[0])
    names = [charts.state_name(sid, labels) for sid, _ in rows]
    values = [v for _, v in rows]
    fig = go.Figure(go.Bar(
        x=values, y=names, orientation="h", marker={"color": [regime_color(sid) for sid, _ in rows]},
        text=[f"{100 * v:.1f}%" for v in values], textposition="outside", cliponaxis=False,
        textfont={"color": COLORS["text_muted"], "size": 11},
        hovertemplate="%{y}: %{x:.1%}<extra></extra>", width=0.6,
    ))
    apply_template(fig)
    fig.update_layout(
        title={"text": title,
               "subtitle": {"text": subtitle("Within the fitted mixture; not a probability of profit or direction")}},
        height=int(130 + 38 * len(rows)), showlegend=False, hovermode="closest",
    )
    # The axis runs past 100% so the value labels outside the bars stay inside the plot area.
    fig.update_xaxes(range=[0, 1.2], tickformat=".0%", showspikes=False, title_text="")
    fig.update_yaxes(type="category", autorange="reversed", showgrid=False)
    return fig


# ---------------------------------------------------------------------------------------
# Regime state space (2D twin of the 3D scene)
# ---------------------------------------------------------------------------------------
def regime_scatter(scene: RegimeSpaceScene) -> go.Figure:
    """Volatility versus 60-session momentum of the causal sessions, one trace per state.

    The subtitle says how many of the causal sessions are plotted; the scene's full sampling note
    (``scene.sampling_note``) is shown by the page next to the chart.
    """
    title = "Regime state space"
    if not scene.points:
        return charts.empty_figure(title=title)
    fig = go.Figure()
    for state in scene.states:
        pts = [p for p in scene.points if p.state_id == state.state_id]
        if not pts:
            continue
        color = regime_color(state.state_id)
        fig.add_trace(go.Scatter(
            x=[p.x for p in pts], y=[p.y for p in pts], mode="markers",
            name=f"{state.display} ({state.n:,} sessions)",
            marker={"symbol": state.glyph, "color": with_alpha(color, 0.78), "size": 7,
                    "line": {"color": color, "width": 1}},
            customdata=[[p.date, p.z] for p in pts],
            hovertemplate=(f"{state.display}<br>%{{customdata[0]}}<br>Volatility %{{x:.2%}}<br>"
                           "60-session momentum %{y:+.2%}<br>Drawdown %{customdata[1]:.2%}<extra></extra>"),
        ))
    cur = scene.current
    if cur.x is not None and cur.y is not None:
        state = next((s for s in scene.states if s.state_id == cur.state_id), None)
        display = state.display if state is not None else f"S{cur.state_id}"
        fig.add_trace(go.Scatter(
            x=[cur.x], y=[cur.y], mode="markers",
            name=f"Last session ({cur.date}): S{cur.state_id}",
            marker={"symbol": "circle-open", "size": 20, "color": COLORS["text"], "line": {"width": 2.5}},
            customdata=[[cur.date, cur.z, cur.probability]],
            hovertemplate=(f"Last session: {display}<br>%{{customdata[0]}}<br>Volatility %{{x:.2%}}<br>"
                           "60-session momentum %{y:+.2%}<br>Drawdown %{customdata[1]:.2%}<br>"
                           "Membership probability %{customdata[2]:.1%}<extra></extra>"),
        ))
    n_all = sum(int(s.n) for s in scene.states)
    shown = len(scene.points)
    count = (f"All {fmt_int(shown)} causal sessions plotted." if shown >= n_all
             else f"{fmt_int(shown)} of {fmt_int(n_all)} causal sessions plotted.")
    apply_template(fig)
    fig.update_layout(
        title={"text": title, "subtitle": {"text": subtitle("Colour and marker shape show the causal state.", count)}},
        height=480, hovermode="closest",
    )
    fig.update_xaxes(title_text="Annualised 20-session realised volatility", tickformat=".0%", showspikes=False)
    fig.update_yaxes(title_text="60-session momentum (log return)", tickformat=".0%", zeroline=True,
                     zerolinecolor=COLORS["text_faint"], showspikes=False)
    return fig


# ---------------------------------------------------------------------------------------
# Volatility landscape heatmap (2D twin of the 3D scene)
# ---------------------------------------------------------------------------------------
LANDSCAPE_COLORSCALE: list[list[Any]] = [[0.0, "#18283C"], [0.5, COLORS["blue"]], [1.0, "#E1ECFC"]]


def vol_landscape_heatmap(scene: VolatilityLandscapeScene) -> go.Figure:
    """Heatmap of trailing realised volatility: rows = windows, columns = sampled sessions.

    The subtitle names the sampled range and the latest forecast with its interval; the scene's
    full sampling note (``scene.sampling_note``) is shown by the page next to the chart. A scene
    without a forecast (a basic analysis has no model) says so instead of showing a forecast line
    with missing values.
    """
    title = "Trailing realised volatility by window"
    if not scene.dates:
        return charts.empty_figure(title=title)
    rows = [f"{w} sessions" for w in scene.windows]
    fig = go.Figure(go.Heatmap(
        x=scene.dates, y=rows, z=scene.z, colorscale=LANDSCAPE_COLORSCALE, hoverongaps=False,
        colorbar={"title": {"text": "Annualised"}, "tickformat": ".0%", "thickness": 12},
        hovertemplate="%{x}<br>Trailing %{y}: %{z:.2%}<extra></extra>", xgap=0, ygap=1,
    ))
    apply_template(fig)
    lat = scene.latest
    sampled = f"{fmt_int(len(scene.dates))} sampled sessions, {scene.dates[0]} to {scene.dates[-1]}"
    if lat is None or lat.point is None:
        text = subtitle(sampled, "Observed volatility only: a basic analysis has no model forecast or forecast range")
    else:
        text = subtitle(
            sampled,
            f"Latest {lat.horizon}-session forecast ({lat.date}): {fmt_vol(lat.point)}",
            f"{fmt_pct(lat.coverage, 0)} interval: {fmt_vol(lat.lower)} to {fmt_vol(lat.upper)}",
        )
    fig.update_layout(title={"text": title, "subtitle": {"text": text}}, height=340, hovermode="closest")
    fig.update_xaxes(type="date", showspikes=False, title_text="")
    fig.update_yaxes(type="category", categoryorder="array", categoryarray=rows, title_text="Window", showgrid=False)
    return fig


__all__ = [
    "LANDSCAPE_COLORSCALE",
    "SUBTITLE_LINE_CHARS",
    "SUBTITLE_MAX_LINES",
    "TITLE_MAX_CHARS",
    "regime_scatter",
    "state_probability_figure",
    "subtitle",
    "vol_landscape_heatmap",
]
