"""Data for the two 3D scenes (and their flat twins), read directly from a ResearchResult.

* :func:`volatility_landscape` -- trailing realised volatility (``rv_5``, ``rv_10``, ``rv_20``,
  ``rv_60`` of ``result.features``) over the last :data:`LANDSCAPE_SESSIONS` modelling sessions,
  every :data:`LANDSCAPE_STEP`-th session counted back from the last one (so the last session is
  always included), plus the latest forecast and its interval for the selected horizon. In a
  basic analysis (no model) ``result.features`` is the pipeline's landscape frame (sessions from
  the first one with 60-session volatility) and ``latest`` has no forecast: ``point``, ``lower``,
  ``upper`` and ``coverage`` are null (the simple EWMA estimate is never drawn as a forecast).
* :func:`regime_space` -- the CAUSAL out-of-sample regime assignments
  (``result.regimes.assignments``) placed in (20-session volatility, 60-session momentum,
  252-session drawdown) space from ``result.regime_features`` at the same dates; evenly
  sub-sampled to at most :data:`MAX_REGIME_POINTS` points, always keeping the last one.

Values are copied, never rescaled or rounded; ``x`` of the regime space is ``exp(log_rv_20)``.
Synthetic runs are marked ``provenance = "simulated"``.
"""

from __future__ import annotations

import functools
import json
import logging
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from src.api.models import (
    LandscapeLatest,
    RegimeSpaceCurrent,
    RegimeSpacePoint,
    RegimeSpaceScene,
    RegimeSpaceState,
    SceneAxis,
    VolatilityLandscapeScene,
)
from src.api import tiers
from src.api.tables import integer, iso_date, num
from src.regimes.labeling import format_state
from src.reporting.markdown import fmt_int, fmt_pct, fmt_range, fmt_vol
from src.settings import PROJECT_ROOT

if TYPE_CHECKING:  # pragma: no cover
    from src.pipeline import ResearchResult

logger = logging.getLogger(__name__)

LANDSCAPE_WINDOWS: tuple[int, ...] = (5, 10, 20, 60)
LANDSCAPE_SESSIONS: int = 504
LANDSCAPE_STEP: int = 2
MAX_REGIME_POINTS: int = 1500
TOKENS_PATH = PROJECT_ROOT / "design" / "tokens.json"
DEFAULT_GLYPHS: tuple[str, ...] = ("circle", "square", "diamond", "triangle-up", "cross", "x", "star", "hexagon")
SCENE_IDS: tuple[str, ...] = ("volatility_landscape", "regime_space")


@functools.lru_cache(maxsize=1)
def design_tokens() -> dict:
    """``design/tokens.json`` (empty dict if it cannot be read)."""
    try:
        return json.loads(TOKENS_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        logger.warning("could not read design tokens from %s", TOKENS_PATH)
        return {}


def regime_glyph(state_id: int) -> str:
    """Marker glyph of state ``state_id`` (1-based) from ``tokens.regime_glyph``."""
    glyphs = design_tokens().get("regime_glyph") or list(DEFAULT_GLYPHS)
    k = int(state_id) - 1
    return str(glyphs[k]) if 0 <= k < len(glyphs) else "circle"


def _state_label(labels: dict, sid: int) -> str:
    try:
        return str(labels.get(sid, labels.get(f"S{sid}", "")) or "")
    except AttributeError:
        return ""


# ---------------------------------------------------------------------------------------
# Volatility landscape
# ---------------------------------------------------------------------------------------
def landscape_positions(n: int, step: int = LANDSCAPE_STEP) -> list[int]:
    """Row positions ``n-1, n-1-step, ...`` in ascending order (the last row is always included)."""
    return list(range(n - 1, -1, -step))[::-1] if n > 0 else []


def volatility_landscape(result: "ResearchResult", horizon: int | None = None) -> VolatilityLandscapeScene:
    h = int(result.config.horizon if horizon is None else horizon)
    feats = result.features
    if not tiers.has_model(result):
        return _basic_landscape(result, h)
    tail = feats.iloc[-LANDSCAPE_SESSIONS:]
    positions = landscape_positions(len(tail))
    sampled = tail.iloc[positions]
    dates = [iso_date(d) or "" for d in sampled.index]
    z: list[list[float | None]] = []
    for w in LANDSCAPE_WINDOWS:
        column = f"rv_{w}"
        values = sampled[column].tolist() if column in sampled.columns else [None] * len(sampled)
        z.append([num(v) for v in values])
    trailing = {str(w): (num(feats[f"rv_{w}"].iloc[-1]) if f"rv_{w}" in feats.columns and len(feats) else None)
                for w in LANDSCAPE_WINDOWS}
    lf = result.forecasts[h].latest
    latest = LandscapeLatest(date=iso_date(lf.date) or "", horizon=h, point=num(lf.point), lower=num(lf.lower),
                             upper=num(lf.upper), coverage=num(lf.coverage), trailing=trailing)
    first, last = (dates[0], dates[-1]) if dates else (None, None)
    note = (f"Every {LANDSCAPE_STEP}nd session of the last {fmt_int(len(tail))} modelling sessions "
            f"({fmt_range(tail.index[0] if len(tail) else None, tail.index[-1] if len(tail) else None)}), counted "
            f"back from the last session so it is always included: {fmt_int(len(dates))} sessions shown.")
    flat = [v for row in z for v in row if v is not None]
    what = "simulated (synthetic demo data)" if result.is_synthetic else "observed"
    alt = (f"Surface of {what} trailing realised volatility of {result.ticker} for 5-, 10-, 20- and 60-session "
           f"windows at {fmt_int(len(dates))} sessions from {first} to {last}.")
    if flat:
        alt += f" Values range from {fmt_vol(min(flat))} to {fmt_vol(max(flat))} annualised."
    alt += (f" On {iso_date(feats.index[-1]) if len(feats) else 'the last session'} the trailing values were "
            + ", ".join(f"{fmt_vol(trailing[str(w)])} ({w} sessions)" for w in LANDSCAPE_WINDOWS) + ".")
    alt += (f" Forecast made at the close of {latest.date}: {fmt_vol(lf.point)} annualised volatility over the next "
            f"{h} sessions, {fmt_pct(lf.coverage, 0)} interval {fmt_vol(lf.lower)} to {fmt_vol(lf.upper)}.")
    return VolatilityLandscapeScene(provenance="simulated" if result.is_synthetic else "observed", dates=dates,
                                    windows=list(LANDSCAPE_WINDOWS), z=z, latest=latest, sampling_note=note, alt=alt)


def _surface(feats: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[list[float | None]]]:
    """``(tail, dates, z)`` of the landscape: the last sessions, sampled every second one."""
    tail = feats.iloc[-LANDSCAPE_SESSIONS:]
    sampled = tail.iloc[landscape_positions(len(tail))]
    dates = [iso_date(d) or "" for d in sampled.index]
    z = [[num(v) for v in (sampled[f"rv_{w}"].tolist() if f"rv_{w}" in sampled.columns else [None] * len(sampled))]
         for w in LANDSCAPE_WINDOWS]
    return tail, dates, z


def _basic_landscape(result: "ResearchResult", h: int) -> VolatilityLandscapeScene:
    """The landscape of a basic analysis: observed trailing volatility only, no forecast."""
    feats = result.features
    tail, dates, z = _surface(feats)
    trailing = {str(w): (num(feats[f"rv_{w}"].iloc[-1]) if f"rv_{w}" in feats.columns and len(feats) else None)
                for w in LANDSCAPE_WINDOWS}
    last = iso_date(feats.index[-1]) if len(feats) else (iso_date(result.last_session) or "")
    latest = LandscapeLatest(date=last or "", horizon=h, point=None, lower=None, upper=None, coverage=None,
                             trailing=trailing)
    note = (f"Every {LANDSCAPE_STEP}nd session of the last {fmt_int(len(tail))} sessions with 60-session volatility "
            f"({fmt_range(tail.index[0] if len(tail) else None, tail.index[-1] if len(tail) else None)}), counted "
            f"back from the last session so it is always included: {fmt_int(len(dates))} sessions shown. A basic "
            "analysis has a short history, so the surface is short too.")
    flat = [v for row in z for v in row if v is not None]
    what = "simulated (synthetic demo data)" if result.is_synthetic else "observed"
    alt = (f"Surface of {what} trailing realised volatility of {result.ticker} for 5-, 10-, 20- and 60-session "
           f"windows at {fmt_int(len(dates))} sessions from {dates[0] if dates else None} to "
           f"{dates[-1] if dates else None}.")
    if flat:
        alt += f" Values range from {fmt_vol(min(flat))} to {fmt_vol(max(flat))} annualised."
    alt += (f" On {last or 'the last session'} the trailing values were "
            + ", ".join(f"{fmt_vol(trailing[str(w)])} ({w} sessions)" for w in LANDSCAPE_WINDOWS) + ".")
    alt += (" This is a basic analysis: there is no model forecast and no forecast range, only observed "
            "volatility.")
    return VolatilityLandscapeScene(provenance="simulated" if result.is_synthetic else "observed", dates=dates,
                                    windows=list(LANDSCAPE_WINDOWS), z=z, latest=latest, sampling_note=note, alt=alt)


# ---------------------------------------------------------------------------------------
# Regime space
# ---------------------------------------------------------------------------------------
def subsample_positions(n: int, limit: int = MAX_REGIME_POINTS) -> np.ndarray:
    """At most ``limit`` evenly spaced positions of ``0..n-1``, always including the first and last."""
    if n <= limit:
        return np.arange(n)
    return np.unique(np.round(np.linspace(0, n - 1, limit)).astype(int))


def regime_coordinates(result: "ResearchResult", index: pd.Index) -> pd.DataFrame:
    """``x`` = exp(log_rv_20), ``y`` = mom_60, ``z`` = drawdown_252 at ``index`` (NaN where missing)."""
    rf = result.regime_features.reindex(index)
    return pd.DataFrame({
        "x": np.exp(pd.to_numeric(rf["log_rv_20"], errors="coerce").to_numpy(dtype=float)),
        "y": pd.to_numeric(rf["mom_60"], errors="coerce").to_numpy(dtype=float),
        "z": pd.to_numeric(rf["drawdown_252"], errors="coerce").to_numpy(dtype=float),
    }, index=index)


def regime_space(result: "ResearchResult") -> RegimeSpaceScene:
    rg = result.regimes
    labels = dict(rg.labels or {})
    assignments = pd.to_numeric(rg.assignments, errors="coerce").dropna()
    coords = regime_coordinates(result, assignments.index)
    valid = np.isfinite(coords.to_numpy(dtype=float)).all(axis=1)
    assign_valid = assignments.loc[valid]
    coords_valid = coords.loc[valid]
    positions = subsample_positions(len(coords_valid))
    points = [
        RegimeSpacePoint(date=iso_date(coords_valid.index[p]) or "", x=float(coords_valid["x"].iloc[p]),
                         y=float(coords_valid["y"].iloc[p]), z=float(coords_valid["z"].iloc[p]),
                         state_id=int(assign_valid.iloc[p]))
        for p in positions
    ]
    counts = assignments.astype(int).value_counts()
    state_ids = sorted({int(s) for s in labels} | {int(s) for s in counts.index}
                       | set(range(1, int(rg.n_states) + 1)))
    states = [RegimeSpaceState(state_id=sid, label=_state_label(labels, sid),
                               display=format_state(sid, _state_label(labels, sid) or None), color_index=sid - 1,
                               glyph=regime_glyph(sid), n=int(counts.get(sid, 0)))
              for sid in state_ids]
    cur = rg.current or {}
    cur_date = cur.get("date")
    cur_xyz = regime_coordinates(result, pd.DatetimeIndex([pd.Timestamp(cur_date)])) if cur_date is not None else None
    current = RegimeSpaceCurrent(
        date=iso_date(cur_date) or "",
        x=num(cur_xyz["x"].iloc[0]) if cur_xyz is not None else None,
        y=num(cur_xyz["y"].iloc[0]) if cur_xyz is not None else None,
        z=num(cur_xyz["z"].iloc[0]) if cur_xyz is not None else None,
        state_id=integer(cur.get("state_id")) or 0,
        probability=num(cur.get("probability")),
    )
    n_all, n_valid = len(assignments), len(coords_valid)
    span = fmt_range(assignments.index[0] if n_all else None, assignments.index[-1] if n_all else None)
    if len(points) < n_valid:
        note = (f"{fmt_int(len(points))} of {fmt_int(n_valid)} causal out-of-sample sessions ({span}), evenly "
                "sub-sampled; the first and last sessions are always included. State counts are over all "
                f"{fmt_int(n_all)} causal sessions.")
    else:
        note = f"All {fmt_int(n_valid)} causal out-of-sample sessions ({span}). State counts are over all of them."
    if n_valid < n_all:
        note += f" {fmt_int(n_all - n_valid)} sessions without complete features are not plotted."
    alt = (f"Scatter of {fmt_int(len(points))} {'simulated (synthetic demo data) ' if result.is_synthetic else ''}"
           f"sessions of {result.ticker} ({span}) by annualised 20-session volatility, 60-session momentum and "
           "drawdown from the 252-session high, coloured and shaped by the causal regime state: "
           + "; ".join(f"{s.display} {fmt_int(s.n)} sessions" for s in states) + ".")
    if cur.get("state_id") is not None:
        alt += (f" Last session {current.date}: {format_state(current.state_id, cur.get('label'))} with membership "
                f"probability {fmt_pct(current.probability)} within the fitted mixture (not a probability of profit "
                f"or direction), volatility {fmt_vol(current.x)}, momentum {fmt_pct(current.y, signed=True)}, "
                f"drawdown {fmt_pct(current.z)}.")
    return RegimeSpaceScene(
        provenance="simulated" if result.is_synthetic else "out_of_sample",
        axes=[SceneAxis(key="x", label="Annualised 20-session realised volatility", kind="vol"),
              SceneAxis(key="y", label="60-session momentum (log return)", kind="fraction_pct"),
              SceneAxis(key="z", label="Drawdown from the 252-session high", kind="fraction_pct")],
        points=points, states=states, current=current, sampling_note=note, alt=alt,
    )


__all__ = [
    "LANDSCAPE_SESSIONS",
    "LANDSCAPE_STEP",
    "LANDSCAPE_WINDOWS",
    "MAX_REGIME_POINTS",
    "SCENE_IDS",
    "design_tokens",
    "landscape_positions",
    "regime_coordinates",
    "regime_glyph",
    "regime_space",
    "subsample_positions",
    "volatility_landscape",
]
