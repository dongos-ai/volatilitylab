"""Tests for the visual design system (theme.py) and the chart builders (charts.py).

Expected numbers are derived by hand in the comments, never copied from the implementation.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import pytest

from src.visualization import charts as C
from src.visualization import theme as T
from tests.conftest import make_price_frame

ROOT = Path(__file__).resolve().parent.parent
HEX = re.compile(r"^#[0-9A-Fa-f]{6}$")


# =======================================================================================
# helpers
# =======================================================================================
def _is_no_data(fig: go.Figure) -> bool:
    return any(str(a.text).startswith(C.NO_DATA) for a in fig.layout.annotations)


def _wcag_contrast(c1: str, c2: str) -> float:
    """Independent WCAG 2.x contrast ratio (sRGB relative luminance)."""

    def lum(h: str) -> float:
        h = h.lstrip("#")
        vals = [int(h[i : i + 2], 16) / 255 for i in (0, 2, 4)]
        lin = [v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in vals]
        return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]

    a, b = sorted((lum(c1), lum(c2)), reverse=True)
    return (a + 0.05) / (b + 0.05)


def _state_series(index: pd.DatetimeIndex, seed: int = 3, n_states: int = 4) -> pd.Series:
    """Deterministic state path with runs of 3..13 sessions (mean 8 -> ~300 runs per 2,500)."""
    rng = np.random.default_rng(seed)
    out: list[int] = []
    state = 1
    while len(out) < len(index):
        choices = [s for s in range(1, n_states + 1) if s != state]
        state = int(rng.choice(choices))
        out.extend([state] * int(rng.integers(3, 14)))
    return pd.Series(np.array(out[: len(index)]), index=index, name="state")


def _pred_frame(n: int = 300, seed: int = 0, horizon: int = 20) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=n, name="date")
    base = 0.18 + 0.04 * np.sin(np.arange(n) / 30.0)
    y = base * np.exp(rng.normal(0, 0.2, n))
    ml = base * 1.02
    frame = pd.DataFrame(
        {
            "y_true": y,
            "pred_ml": ml,
            "pred_hist": base * 0.95,
            "pred_ewma": base * 1.08,
            "lower": ml * 0.75,
            "upper": ml * 1.35,
            "segment": np.where(np.arange(n) < int(0.7 * n), "dev", "holdout"),
        },
        index=idx,
    )
    frame.iloc[-horizon:, frame.columns.get_loc("y_true")] = np.nan  # unlabeled tail
    frame.iloc[-horizon:, frame.columns.get_loc("segment")] = "unlabeled"
    return frame


def _small_inputs() -> dict[str, object]:
    prices = make_price_frame(260, seed=4)
    idx = prices.index
    labels = {1: "Low-vol uptrend", 2: "Mid-vol sideways", 3: "High-vol downtrend"}
    probs = pd.DataFrame({"S1": 0.5, "S2": 0.3, "S3": 0.2}, index=idx)
    profiles = pd.DataFrame(
        {"label": list(labels.values()), "ann_vol": [0.1, 0.2, 0.4], "mom_20": [0.01, 0.0, -0.02],
         "mom_60": [0.04, 0.0, -0.08], "efficiency_60": [0.3, 0.1, 0.25], "drawdown_252": [-0.02, -0.06, -0.2],
         "weight": [0.5, 0.3, 0.2], "n_train_rows": [250, 150, 100]},
        index=pd.Index([1, 2, 3], name="state"),
    )
    trans = pd.DataFrame([[0.9, 0.08, 0.02], [0.05, 0.9, 0.05], [0.02, 0.1, 0.88]], index=[1, 2, 3], columns=[1, 2, 3])
    pred = _pred_frame()
    per_fold = pd.DataFrame(
        {"segment": ["dev", "dev", "holdout"], "start": ["2020-01-01", "2020-06-01", "2021-01-01"],
         "end": ["2020-05-29", "2020-12-31", "2021-06-30"], "n": [100, 110, 90],
         "qlike_ml": [0.2, 0.25, 0.22], "qlike_hist": [0.22, 0.24, 0.25], "qlike_ewma": [0.21, 0.26, 0.23],
         "mae_ml": [0.03, 0.04, 0.035], "mae_hist": [0.035, 0.04, 0.04], "mae_ewma": [0.032, 0.041, 0.037]},
        index=pd.Index(["D1", "D2", "H"], name="fold"),
    )
    per_year = pd.DataFrame(
        {"segment": ["dev", "mixed"], "n": [250, 50], "qlike_ml": [0.2, 0.3], "qlike_hist": [0.21, 0.28],
         "qlike_ewma": [0.22, 0.29], "best_baseline": ["hist", "hist"], "ml_vs_best_baseline_pct": [4.76, -7.14]},
        index=pd.Index([2020, 2021], name="year"),
    )
    importance = pd.DataFrame(
        {"feature": ["rv_20", "ewma_vol", "mom_60"], "group": ["volatility", "volatility", "momentum"],
         "baseline_qlike": 0.2, "mean_increase": [0.05, 0.01, -0.002], "std_increase": [0.004, 0.002, 0.001]}
    )
    eq = {"buy_hold": prices["close"] * 1000, "vt_hist": prices["close"] * 900, "vt_ml": prices["close"] * 950}
    weights = {k: pd.Series(0.6, index=idx) for k in eq}
    rets = {k: v.pct_change() for k, v in eq.items()}
    cost = pd.DataFrame(
        [(c, s, 0.8 - c * 0.004) for c in (0.0, 5.0, 10.0) for s in ("buy_hold", "vt_hist", "vt_ml")],
        columns=["cost_bps", "strategy", "sharpe"],
    )
    annual = pd.DataFrame({"buy_hold": [0.1, -0.05], "vt_hist": [0.07, -0.02], "vt_ml": [0.08, -0.01]}, index=[2020, 2021])
    return dict(prices=prices, idx=idx, labels=labels, probs=probs, profiles=profiles, trans=trans, pred=pred,
                per_fold=per_fold, per_year=per_year, importance=importance, eq=eq, weights=weights,
                rets=rets, cost=cost, annual=annual,
                assignments=_state_series(idx, n_states=3).iloc[60:])


def _builders(d: dict[str, object]) -> dict[str, callable]:
    pred = d["pred"]
    return {
        "price_chart": lambda: C.price_chart(d["prices"]),
        "price_chart_log": lambda: C.price_chart(d["prices"]["close"], log_scale=True, title="Custom"),
        "regime_price_chart": lambda: C.regime_price_chart(d["prices"], d["assignments"], d["labels"]),
        "regime_price_chart_retro": lambda: C.regime_price_chart(d["prices"], d["assignments"], d["labels"], retrospective=True),
        "regime_probability_chart": lambda: C.regime_probability_chart(d["probs"], d["labels"]),
        "regime_profile_chart": lambda: C.regime_profile_chart(d["profiles"]),
        "transition_heatmap": lambda: C.transition_heatmap(d["trans"], d["labels"]),
        "forecast_chart": lambda: C.forecast_chart(pred, {"date": pred.index[-1], "point": 0.2, "lower": 0.15, "upper": 0.28},
                                                   pred.index[210], 20),
        "forecast_scatter": lambda: C.forecast_scatter(pred),
        "rolling_coverage_chart": lambda: C.rolling_coverage_chart(pd.Series(0.78, index=pred.index), 0.8),
        "fold_metric_chart": lambda: C.fold_metric_chart(d["per_fold"], "qlike"),
        "fold_metric_chart_mae": lambda: C.fold_metric_chart(C.tidy_fold_metrics(d["per_fold"], "mae"), "mae"),
        "per_year_chart": lambda: C.per_year_chart(d["per_year"]),
        "importance_chart": lambda: C.importance_chart(d["importance"]),
        "equity_chart": lambda: C.equity_chart(d["eq"], None, holdout_start=d["idx"][100], log_scale=True),
        "drawdown_chart": lambda: C.drawdown_chart(d["eq"], {"vt_ml": "ML"}),
        "exposure_chart": lambda: C.exposure_chart(d["weights"], None),
        "rolling_vol_chart": lambda: C.rolling_vol_chart(d["rets"], None, 0.10, window=21),
        "cost_sensitivity_chart": lambda: C.cost_sensitivity_chart(d["cost"]),
        "annual_returns_chart": lambda: C.annual_returns_chart(d["annual"]),
    }


SMALL = _small_inputs()


# =======================================================================================
# theme.py
# =======================================================================================
REQUIRED_COLORS = ["bg", "surface", "surface_alt", "border", "grid", "text", "text_muted", "text_faint",
                   "teal", "blue", "amber", "red", "green", "violet", "slate"]


def test_palette_tokens_are_complete_hex() -> None:
    for key in REQUIRED_COLORS:
        assert HEX.match(T.COLORS[key]), key
    # Specified tokens that were kept verbatim.
    assert T.COLORS["bg"] == "#121417"
    assert T.COLORS["surface"] == "#1A1D22"
    assert T.COLORS["teal"] == "#2EC4B6"
    assert T.COLORS["blue"] == "#5B9BF0"
    assert T.COLORS["amber"] == "#F2A93B"


def test_semantic_series_mapping() -> None:
    s, c = T.SERIES, T.COLORS
    assert s["observed"] == s["price"] == s["realized_vol"] == c["blue"]
    assert s["ml"] == s["forecast"] == c["teal"]
    assert s["hist"] == c["slate"]
    assert s["ewma"] == c["violet"]
    assert s["buy_hold"] == c["slate"]
    assert s["vt_hist"] == c["blue"]
    assert s["vt_ml"] == c["teal"]
    assert s["gain"] == c["green"] and s["loss"] == c["red"]
    # teal #2EC4B6 = (0x2E, 0xC4, 0xB6) = (46, 196, 182); band alpha 0.18
    assert s["interval"] == "rgba(46, 196, 182, 0.18)"
    # Baselines carry a second, non-colour channel (dash pattern) distinct from solid lines.
    assert T.SERIES_DASH["hist"] != "solid" and T.SERIES_DASH["ewma"] != "solid"
    assert T.SERIES_DASH["hist"] != T.SERIES_DASH["ewma"]


def test_with_alpha_hand_values() -> None:
    # #FF8000 -> (255, 128, 0)
    assert T.with_alpha("#FF8000", 0.5) == "rgba(255, 128, 0, 0.5)"
    assert T.with_alpha("#000000", 2.0) == "rgba(0, 0, 0, 1)"  # alpha clipped
    with pytest.raises(ValueError):
        T.with_alpha("#12345", 0.2)


def test_regime_colors_distinct_and_never_cycled() -> None:
    assert 4 <= len(T.REGIME_COLORS) <= 8
    assert len(set(c.upper() for c in T.REGIME_COLORS)) == len(T.REGIME_COLORS)
    assert all(HEX.match(c) for c in T.REGIME_COLORS)
    assert T.regime_color(1) == T.REGIME_COLORS[0]
    assert T.regime_color(len(T.REGIME_COLORS)) == T.REGIME_COLORS[-1]
    # Out-of-range ids get a neutral colour, not a recycled hue (S9 must not look like S1).
    assert T.regime_color(len(T.REGIME_COLORS) + 1) == T.COLORS["text_faint"]
    assert T.regime_color(0) == T.COLORS["text_faint"]
    assert T.regime_color("not-a-state") == T.COLORS["text_faint"]  # type: ignore[arg-type]


def test_contrast_requirements() -> None:
    bg, surface = T.COLORS["bg"], T.COLORS["surface"]
    # Small text needs >= 4.5:1 on both the app background and the card surface.
    for key in ("text", "text_muted", "text_faint"):
        assert _wcag_contrast(T.COLORS[key], bg) >= 4.5, key
        assert _wcag_contrast(T.COLORS[key], surface) >= 4.5, key
    # Marks need >= 3:1.
    for key in ("teal", "blue", "amber", "red", "green", "violet", "slate"):
        assert _wcag_contrast(T.COLORS[key], bg) >= 3.0, key
        assert _wcag_contrast(T.COLORS[key], surface) >= 3.0, key
    for color in T.REGIME_COLORS:
        assert _wcag_contrast(color, bg) >= 3.0, color
        assert _wcag_contrast(color, surface) >= 3.0, color


def test_template_registered_and_applied() -> None:
    assert T.TEMPLATE_NAME == "aqrt_dark"
    assert "aqrt_dark" in pio.templates
    fig = T.apply_template(go.Figure(go.Scatter(x=[1, 2], y=[1, 2])))
    layout = fig.layout.template.layout
    assert layout.paper_bgcolor == "rgba(0,0,0,0)"
    assert layout.plot_bgcolor == "rgba(0,0,0,0)"
    assert layout.legend.orientation == "h"
    assert layout.legend.y > 1.0  # on top of the plot
    # Token change: tokens.font.sans (Fira Sans first) replaced the former Inter stack.
    assert layout.font.family == T.FONT_STACK and layout.font.family.startswith('"Fira Sans"')
    assert layout.xaxis.gridcolor == T.COLORS["grid"]
    assert layout.hoverlabel.bgcolor == T.COLORS["surface_alt"]
    # Top-level values too: a renderer that fills unset top-level backgrounds/font keeps ours.
    assert fig.layout.paper_bgcolor == "rgba(0,0,0,0)"
    assert fig.layout.plot_bgcolor == "rgba(0,0,0,0)"
    assert fig.layout.font.family == T.FONT_STACK
    json.loads(fig.to_json())


@pytest.mark.parametrize("name", ["price_chart", "regime_price_chart", "forecast_chart", "equity_chart"])
def test_chart_backgrounds_are_explicitly_transparent(name: str) -> None:
    fig = _builders(SMALL)[name]()
    assert fig.layout.paper_bgcolor == "rgba(0,0,0,0)"
    assert fig.layout.plot_bgcolor == "rgba(0,0,0,0)"


def test_font_stacks() -> None:
    # Token change: tokens.font.sans / tokens.font.mono (Fira Sans / Fira Code, bundled by the frontend).
    assert T.FONT_STACK == '"Fira Sans", "Segoe UI", system-ui, -apple-system, sans-serif'
    assert T.MONO_STACK.startswith('"Fira Code"')
    assert "monospace" in T.MONO_STACK


@pytest.mark.parametrize(
    ("args", "kwargs", "expected"),
    [
        ((0.1234,), {}, "12.3%"),
        ((0.1234,), {"digits": 2}, "12.34%"),
        ((-0.00001,), {}, "0.0%"),  # no "-0.0%"
        ((0.05,), {"signed": True}, "+5.0%"),
        ((-0.05,), {"signed": True}, "-5.0%"),
        ((3.21,), {"is_percent": True}, "3.2%"),
        ((12.5,), {"is_percent": True, "digits": 0}, "12%"),  # banker's rounding of .5 -> even
        ((None,), {}, "—"),
        ((float("nan"),), {}, "—"),
        ((float("inf"),), {}, "—"),
    ],
)
def test_pct_formatter(args: tuple, kwargs: dict, expected: str) -> None:
    assert T.pct(*args, **kwargs) == expected


def test_num_and_date_formatters() -> None:
    assert T.num(1234567.891) == "1,234,567.89"
    assert T.num(1234567, digits=1, compact=True) == "1.2M"
    assert T.num(2500, digits=1, compact=True) == "2.5K"
    assert T.num(999, digits=0, compact=True) == "999"
    assert T.num(1.5, signed=True) == "+1.50"
    assert T.num(np.nan) == "—"
    assert T.date(pd.Timestamp("2024-03-01 00:00:00")) == "2024-03-01"
    assert T.date("2024-03-01") == "2024-03-01"
    assert T.date(pd.NaT) == "—"
    assert T.date("not a date") == "—"


# =======================================================================================
# charts.py: every builder, JSON round trip, empty inputs
# =======================================================================================
@pytest.mark.parametrize("name", list(_builders(SMALL)))
def test_builders_return_serialisable_figures(name: str) -> None:
    fig = _builders(SMALL)[name]()
    assert isinstance(fig, go.Figure)
    assert len(fig.data) >= 1
    assert not _is_no_data(fig)
    payload = json.loads(fig.to_json())
    assert payload["layout"]["title"]["text"]
    assert 300 <= payload["layout"]["height"] <= 560


EMPTY_CALLS = {
    "price_none": lambda: C.price_chart(None),
    "price_empty": lambda: C.price_chart(pd.DataFrame()),
    "price_all_nan": lambda: C.price_chart(pd.Series([np.nan, np.nan], index=pd.bdate_range("2020-01-01", periods=2))),
    "regime_price_none": lambda: C.regime_price_chart(None, None, {}),
    "regime_prob_empty": lambda: C.regime_probability_chart(pd.DataFrame(), {}),
    "regime_prob_none": lambda: C.regime_probability_chart(None, None),
    "regime_profile_empty": lambda: C.regime_profile_chart(pd.DataFrame()),
    "regime_profile_no_columns": lambda: C.regime_profile_chart(pd.DataFrame({"x": [1]})),
    "transition_empty": lambda: C.transition_heatmap(pd.DataFrame(), {}),
    "transition_none": lambda: C.transition_heatmap(None, None),
    "forecast_empty": lambda: C.forecast_chart(pd.DataFrame(), None, None, 20),
    "forecast_all_nan": lambda: C.forecast_chart(
        pd.DataFrame({"y_true": [np.nan], "pred_ml": [np.nan]}, index=pd.bdate_range("2020-01-01", periods=1)), None, None, 5),
    "scatter_empty": lambda: C.forecast_scatter(pd.DataFrame()),
    "scatter_no_segment_rows": lambda: C.forecast_scatter(_pred_frame(), segment="nonexistent"),
    "coverage_empty": lambda: C.rolling_coverage_chart(pd.Series(dtype=float), 0.8),
    "coverage_nan": lambda: C.rolling_coverage_chart(pd.Series([np.nan, np.nan]), 0.8),
    "fold_empty": lambda: C.fold_metric_chart(pd.DataFrame(), "qlike"),
    "fold_wrong_metric": lambda: C.fold_metric_chart(SMALL["per_fold"], "no_such_metric"),
    "per_year_empty": lambda: C.per_year_chart(pd.DataFrame()),
    "importance_empty": lambda: C.importance_chart(pd.DataFrame()),
    "equity_empty": lambda: C.equity_chart({}, {}),
    "equity_nan": lambda: C.equity_chart({"vt_ml": pd.Series([np.nan])}, None),
    "drawdown_none": lambda: C.drawdown_chart(None, None),
    "exposure_empty": lambda: C.exposure_chart({}, None),
    "rolling_vol_empty": lambda: C.rolling_vol_chart({}, None, 0.1),
    "rolling_vol_too_short": lambda: C.rolling_vol_chart({"vt_ml": pd.Series([0.01, 0.02])}, None, 0.1, window=63),
    "cost_empty": lambda: C.cost_sensitivity_chart(pd.DataFrame()),
    "annual_empty": lambda: C.annual_returns_chart(pd.DataFrame()),
}


@pytest.mark.parametrize("name", list(EMPTY_CALLS))
def test_empty_inputs_give_no_data_figure(name: str) -> None:
    fig = EMPTY_CALLS[name]()
    assert isinstance(fig, go.Figure)
    assert _is_no_data(fig)
    ann = next(a for a in fig.layout.annotations if str(a.text).startswith(C.NO_DATA))
    assert (ann.x, ann.y, ann.xref, ann.yref) == (0.5, 0.5, "paper", "paper")  # centred
    json.loads(fig.to_json())


def test_builders_do_not_mutate_inputs() -> None:
    d = _small_inputs()
    snapshots = {k: v.copy(deep=True) for k, v in d.items() if isinstance(v, (pd.DataFrame, pd.Series))}
    eq_snap = {k: v.copy() for k, v in d["eq"].items()}
    for build in _builders(d).values():
        build()
    for k, snap in snapshots.items():
        current = d[k]
        if isinstance(snap, pd.DataFrame):
            pd.testing.assert_frame_equal(current, snap)
        else:
            pd.testing.assert_series_equal(current, snap)
    for k, snap in eq_snap.items():
        pd.testing.assert_series_equal(d["eq"][k], snap)


# =======================================================================================
# Regimes
# =======================================================================================
def test_regime_runs_hand_checked() -> None:
    # 2024-01-01 is a Monday: d0..d7 = Jan 1,2,3,4,5 (Mon-Fri), Jan 8,9,10 (Mon-Wed).
    idx = pd.bdate_range("2024-01-01", periods=8, name="date")
    states = pd.Series([1, 1, 2, 2, 2, np.nan, 1, 3], index=idx)
    runs = C.regime_runs(states)
    # Runs: S1 rows 0-1, S2 rows 2-4, (row 5 missing: no run), S1 row 6, S3 row 7.
    assert runs["state"].tolist() == [1, 2, 1, 3]
    assert runs["n"].tolist() == [2, 3, 1, 1]
    assert list(runs["start"]) == [idx[0], idx[2], idx[6], idx[7]]
    assert list(runs["end"]) == [idx[1], idx[4], idx[6], idx[7]]
    # A run spans up to the first session after it: S2 ends at the missing row's date (Jan 8).
    # Spacings are 1,1,1,1,3,1,1 days -> median 1 day, so the final run ends at Jan 10 + 1 = Jan 11.
    expected_next = pd.DatetimeIndex(["2024-01-03", "2024-01-08", "2024-01-10", "2024-01-11"])
    assert pd.DatetimeIndex(runs["next_start"]).equals(expected_next)


def test_regime_runs_edge_cases() -> None:
    assert C.regime_runs(pd.Series(dtype=float)).empty
    idx = pd.bdate_range("2024-01-01", periods=3)
    assert C.regime_runs(pd.Series([np.nan] * 3, index=idx)).empty
    one = C.regime_runs(pd.Series([2, 2, 2], index=idx))
    assert one["state"].tolist() == [2] and one["n"].tolist() == [3]


def test_regime_price_chart_bar_geometry_and_semantics() -> None:
    idx = pd.bdate_range("2024-01-01", periods=8, name="date")
    prices = pd.DataFrame({"close": [100.0, 101, 102, 101, 103, 104, 102, 105]}, index=idx)
    states = pd.Series([1, 1, 2, 2, 2, np.nan, 1, 3], index=idx)
    fig = C.regime_price_chart(prices, states, {1: "Calm", 2: "Choppy", 3: "Stressed"})
    bars = [t for t in fig.data if t.type == "bar"]
    ribbon = {t.name: t for t in bars if t.showlegend}
    shading = [t for t in bars if not t.showlegend]
    assert set(ribbon) == {"S1 · Calm", "S2 · Choppy", "S3 · Stressed"}
    assert len(shading) == 3 and all(t.hoverinfo == "skip" for t in shading)
    s1 = ribbon["S1 · Calm"]
    # S1 runs: [Jan 1, Jan 3) = 2 days and [Jan 9, Jan 10) = 1 day -> widths in ms.
    assert pd.DatetimeIndex(s1.x).equals(pd.DatetimeIndex(["2024-01-01", "2024-01-09"]))
    assert list(s1.width) == [2 * 86_400_000.0, 1 * 86_400_000.0]
    assert s1.offset == 0
    s2 = ribbon["S2 · Choppy"]
    # S2 run: Wed Jan 3 -> Mon Jan 8 = 5 calendar days (covers the weekend inside the run).
    assert list(s2.width) == [5 * 86_400_000.0]
    # Price hover names the regime of each session; the missing row says so explicitly.
    line = next(t for t in fig.data if t.type == "scatter")
    assert list(line.customdata) == ["S1 · Calm", "S1 · Calm", "S2 · Choppy", "S2 · Choppy",
                                     "S2 · Choppy", "no assignment", "S1 · Calm", "S3 · Stressed"]
    assert list(line.y) == [100.0, 101, 102, 101, 103, 104, 102, 105]
    # Provenance (tokens.provenance): a sentence-case mark in the subtitle replaced the former
    # ALL-CAPS badge annotation; a causal chart never says "retrospective".
    subtitle = fig.layout.title.subtitle.text
    assert "Out-of-sample (causal)" in subtitle
    assert "retrospective" not in (subtitle + fig.layout.title.text).lower()
    assert len(fig.layout.shapes) == 0
    # Shading spans the (padded) price range so it fills the price panel.
    lo, hi = fig.layout.yaxis.range
    assert lo < 100.0 and hi > 105.0
    assert all(t.base == lo and np.allclose(t.y, hi - lo) for t in shading)


def test_regime_price_chart_retrospective_label() -> None:
    fig = C.regime_price_chart(SMALL["prices"], SMALL["assignments"], SMALL["labels"], retrospective=True)
    # Provenance mark (tokens.provenance.retrospective) in the subtitle replaced the ALL-CAPS badge.
    subtitle = fig.layout.title.subtitle.text
    assert "Retrospective (in-sample)" in subtitle
    assert "not knowable in real time" in subtitle
    assert "causal" not in subtitle.lower()


def test_regime_price_chart_aligns_without_filling() -> None:
    prices = make_price_frame(30, seed=1)
    idx = prices.index
    # Assignments start at row 10 and include one date that is not a price session.
    extra = pd.Timestamp("2030-01-01")
    a = pd.concat([pd.Series(2, index=idx[10:]), pd.Series(1, index=pd.DatetimeIndex([extra]))])
    fig = C.regime_price_chart(prices, a, {2: "Mid"})
    line = next(t for t in fig.data if t.type == "scatter")
    assert list(line.customdata[:10]) == ["no assignment"] * 10  # never back-filled
    assert list(line.customdata[10:]) == ["S2 · Mid"] * 20
    ribbon = [t for t in fig.data if t.type == "bar" and t.showlegend]
    assert len(ribbon) == 1 and pd.Timestamp(ribbon[0].x[0]) == idx[10]  # extra date ignored


def test_regime_price_chart_performance_2500_rows_300_runs() -> None:
    prices = make_price_frame(2_500, seed=11)
    states = _state_series(prices.index, seed=5, n_states=6)
    n_runs = len(C.regime_runs(states))
    assert 250 <= n_runs <= 350  # ~300 regime runs
    labels = {i: f"State {i}" for i in range(1, 7)}
    C.regime_price_chart(make_price_frame(50), states.iloc[:50], labels)  # warm-up (imports, template)
    t0 = time.perf_counter()
    fig = C.regime_price_chart(prices, states, labels)
    elapsed = time.perf_counter() - t0
    assert elapsed < 1.0, f"regime_price_chart took {elapsed:.3f}s"
    assert len(fig.data) < 50
    assert len(fig.layout.shapes) < 20
    # Every run is exactly one ribbon bar.
    assert sum(len(t.x) for t in fig.data if t.type == "bar" and t.showlegend) == n_runs
    json.loads(fig.to_json())


def test_regime_probability_chart_is_stacked_and_unscaled() -> None:
    idx = pd.bdate_range("2021-01-01", periods=5)
    probs = pd.DataFrame({"S2": [0.3] * 5, "S1": [0.7] * 5}, index=idx)
    fig = C.regime_probability_chart(probs, {1: "Calm", 2: "Busy"})
    assert [t.name for t in fig.data] == ["S1 · Calm", "S2 · Busy"]  # ordered by state id
    assert all(t.stackgroup == "probs" for t in fig.data)
    assert np.allclose(fig.data[0].y, 0.7) and np.allclose(fig.data[1].y, 0.3)  # not re-normalised
    assert tuple(fig.layout.yaxis.range) == (0, 1)
    assert "not probabilities of profit or direction" in fig.layout.title.subtitle.text
    assert "membership probabilities" in fig.layout.title.text.lower()


def test_regime_profile_chart_panels() -> None:
    fig = C.regime_profile_chart(SMALL["profiles"])
    # Panel titles are broken onto two lines (<br>) so two panels fit side by side at 320 px.
    titles = [str(a.text).replace("<br>", " ") for a in fig.layout.annotations]
    assert titles[:4] == ["Annualised 20-session realised vol", "60-session momentum (log return)",
                          "Drawdown from 252-session high", "Trend efficiency (60 sessions, 0–1)"]
    # 4 panels x 3 states, legend shown once per state.
    assert len(fig.data) == 12
    assert sum(bool(t.showlegend) for t in fig.data) == 3
    s3_vol = next(t for t in fig.data if t.name.startswith("S3") and t.xaxis == "x")
    assert s3_vol.y[0] == pytest.approx(0.4) and s3_vol.marker.color == T.regime_color(3)


def test_transition_heatmap_values_and_ink() -> None:
    trans = pd.DataFrame([[1.0, 0.0], [0.25, 0.75]], index=["S1", "S2"], columns=["S1", "S2"])
    fig = C.transition_heatmap(trans, {1: "Calm", 2: "Busy"})
    hm = fig.data[0]
    assert np.allclose(np.asarray(hm.z, dtype=float), [[1.0, 0.0], [0.25, 0.75]])
    texts = {(a.x, a.y): a for a in fig.layout.annotations}
    assert texts[("S1", "S1 · Calm")].text == "100%"
    assert texts[("S2", "S2 · Busy")].text == "75%"
    # Orientation: row = from, column = to. From S2 to S1 is 0.25 (x = to "S1", y = from "S2 ...");
    # a transposed matrix would put 25% at (x="S2", y="S1 · Calm") instead.
    assert texts[("S1", "S2 · Busy")].text == "25%"
    assert texts[("S2", "S1 · Calm")].text == "0%"
    # Every cell label meets WCAG AA (4.5:1) against its own fill. The fill of a cell is the
    # linear RGB interpolation between the two colour-scale ends at z (zmin 0, zmax 1); the low
    # end is the surface_alt token. (A scale up to full teal left mid-range cells, e.g. 50 %,
    # where neither the light nor the dark ink reached 4.5:1.)
    scale = [c for _, c in hm.colorscale]
    assert scale[0].upper() == T.COLORS["surface_alt"].upper()
    lo_rgb = [int(scale[0][i : i + 2], 16) for i in (1, 3, 5)]
    hi_rgb = [int(scale[-1][i : i + 2], 16) for i in (1, 3, 5)]
    x_names, y_names = list(hm.x), list(hm.y)
    z = np.asarray(hm.z, dtype=float)
    for (x, y), ann in texts.items():
        v = z[y_names.index(y), x_names.index(x)]
        fill = "#" + "".join(f"{round(a + (b - a) * v):02X}" for a, b in zip(lo_rgb, hi_rgb, strict=True))
        assert _wcag_contrast(ann.font.color, fill) >= 4.5, (x, y, v, fill, ann.font.color)
    assert hm.zmin == 0 and hm.zmax == 1


# =======================================================================================
# Forecasts and evaluation
# =======================================================================================
def _trace(fig: go.Figure, prefix: str) -> go.Scatter:
    return next(t for t in fig.data if str(t.name).startswith(prefix))


def test_forecast_chart_timing_units_and_semantics() -> None:
    pred = _pred_frame(n=120, horizon=5)
    latest = {"date": pred.index[-1], "point": 0.20, "lower": 0.15, "upper": 0.28}
    fig = C.forecast_chart(pred, latest, pred.index[84], horizon=5)
    obs = _trace(fig, "Observed realised vol")
    # Realised vol is plotted at the forecast date t (no shift), in decimal units.
    assert pd.DatetimeIndex(obs.x).equals(pred.index)
    np.testing.assert_array_equal(np.asarray(obs.y, dtype=float), pred["y_true"].to_numpy(dtype=float))
    assert np.isnan(np.asarray(obs.y, dtype=float)[-5:]).all()  # unlabeled tail stays empty
    ml = _trace(fig, "Forecast (out-of-sample)")
    np.testing.assert_array_equal(np.asarray(ml.y, dtype=float), pred["pred_ml"].to_numpy(dtype=float))
    assert fig.layout.yaxis.tickformat == ".0%"
    # Interval band = lower (hidden) followed by upper filled to it.
    band = _trace(fig, "80% prediction interval")
    assert band.fill == "tonexty"
    np.testing.assert_array_equal(np.asarray(band.customdata, dtype=float), pred["lower"].to_numpy(dtype=float))
    # Latest forecast: marker at the last date; error bar = upper - point = 0.08, point - lower = 0.05.
    lat = _trace(fig, "Latest forecast (full-history model)")
    assert pd.Timestamp(lat.x[0]) == pred.index[-1] and lat.y[0] == pytest.approx(0.20)
    assert lat.error_y.array[0] == pytest.approx(0.08)
    assert lat.error_y.arrayminus[0] == pytest.approx(0.05)
    # Holdout marker: a vertical line at holdout_start plus a label.
    xs = [pd.Timestamp(s.x0) for s in fig.layout.shapes]
    assert pred.index[84] in xs
    assert any("Final holdout" in str(a.text) for a in fig.layout.annotations)
    # Legend order: observed, ML, interval, baselines, latest.
    ranks = {t.name: t.legendrank for t in fig.data if t.showlegend is not False}
    assert ranks[obs.name] < ranks[ml.name] < ranks[band.name] < ranks[lat.name]


def test_forecast_chart_toggles() -> None:
    pred = _pred_frame(n=80, horizon=5)
    fig = C.forecast_chart(pred, None, None, 5, show_baselines=False, show_interval=False)
    names = [t.name for t in fig.data]
    assert not any("Baseline" in n for n in names)
    assert not any(getattr(t, "fill", None) == "tonexty" for t in fig.data)
    assert not any("Latest forecast" in n for n in names)
    assert len(fig.layout.shapes) == 0
    fig2 = C.forecast_chart(pred, None, None, 5, coverage=0.9)
    assert any(n.startswith("90% prediction interval") for n in [t.name for t in fig2.data])
    hist = _trace(fig2, "Baseline: historical vol")
    ewma = _trace(fig2, "Baseline: EWMA vol")
    assert hist.line.color == T.SERIES["hist"] and hist.line.dash == T.SERIES_DASH["hist"]
    assert ewma.line.color == T.SERIES["ewma"] and ewma.line.dash == T.SERIES_DASH["ewma"]


def test_forecast_chart_latest_without_interval() -> None:
    pred = _pred_frame(n=60, horizon=5)
    fig = C.forecast_chart(pred, {"date": pred.index[-1], "point": 0.2, "lower": None, "upper": np.nan}, None, 5)
    lat = _trace(fig, "Latest forecast")
    assert lat.error_y.array is None


def test_forecast_scatter_best_baseline_and_filter() -> None:
    idx = pd.bdate_range("2022-01-03", periods=10)
    y = np.array([0.1, 0.2, 0.15, 0.3, 0.25, 0.12, 0.18, 0.22, 0.28, 0.16])
    pred = pd.DataFrame(
        {"y_true": y, "pred_ml": y * 1.1, "pred_hist": y, "pred_ewma": y * 2.0, "lower": y, "upper": y,
         "segment": ["dev"] * 4 + ["holdout"] * 6},
        index=idx,
    )
    pred.iloc[9, pred.columns.get_loc("pred_ml")] = -0.1  # non-positive: cannot sit on log axes, dropped
    fig = C.forecast_scatter(pred, segment="holdout")
    # QLIKE(hist) = 0 exactly (perfect forecast); QLIKE(ewma) with ratio 1/4: 0.25 - ln 0.25 - 1 > 0.
    base = _trace(fig, "Historical-vol baseline (best baseline by QLIKE)")
    ml = _trace(fig, "Forecast (out-of-sample): ML")
    # Holdout rows 4..9 minus the invalid row 9 -> 5 points each, x = forecast, y = realised.
    assert len(ml.x) == 5 and len(base.x) == 5
    np.testing.assert_allclose(np.asarray(ml.y, dtype=float), y[4:9])
    np.testing.assert_allclose(np.asarray(ml.x, dtype=float), y[4:9] * 1.1)
    np.testing.assert_allclose(np.asarray(base.x, dtype=float), y[4:9])
    assert fig.layout.xaxis.type == "log" and fig.layout.yaxis.type == "log"
    assert tuple(fig.layout.xaxis.range) == tuple(fig.layout.yaxis.range)  # same scale on both axes
    line = _trace(fig, "45")
    assert list(line.x) == list(line.y)
    assert "5 out-of-sample forecasts" in fig.layout.title.subtitle.text
    # All labelled rows when segment=None.
    fig_all = C.forecast_scatter(pred, segment=None)
    assert len(_trace(fig_all, "Forecast (out-of-sample): ML").x) == 9


def test_forecast_scatter_picks_ewma_when_better() -> None:
    idx = pd.bdate_range("2022-01-03", periods=6)
    y = np.array([0.1, 0.2, 0.15, 0.3, 0.25, 0.12])
    pred = pd.DataFrame({"y_true": y, "pred_ml": y, "pred_hist": y * 0.5, "pred_ewma": y * 1.05,
                         "segment": "holdout"}, index=idx)
    fig = C.forecast_scatter(pred)
    assert any(str(t.name).startswith("EWMA baseline (best baseline by QLIKE)") for t in fig.data)
    assert not any(str(t.name).startswith("Historical-vol baseline") for t in fig.data)


def test_rolling_coverage_chart_nominal_line() -> None:
    idx = pd.bdate_range("2021-01-01", periods=70)
    rolling = pd.Series(np.r_[np.full(62, np.nan), np.linspace(0.7, 0.9, 8)], index=idx)
    fig = C.rolling_coverage_chart(rolling, 0.8, window=63)
    nominal = _trace(fig, "Nominal 80%")
    assert list(nominal.y) == [0.8, 0.8]
    cov = _trace(fig, "Realised coverage")
    assert len(cov.x) == 8  # leading NaNs dropped, no values invented
    assert tuple(fig.layout.yaxis.range) == (0, 1.02)


def test_tidy_fold_metrics_from_wide_table() -> None:
    tidy = C.tidy_fold_metrics(SMALL["per_fold"], "qlike")
    assert list(tidy.columns) == ["fold", "model", "value", "n", "segment"]
    assert tidy["fold"].tolist() == ["D1"] * 3 + ["D2"] * 3 + ["H"] * 3
    assert tidy["model"].tolist() == ["ml", "hist", "ewma"] * 3
    assert tidy["value"].tolist() == [0.2, 0.22, 0.21, 0.25, 0.24, 0.26, 0.22, 0.25, 0.23]
    assert tidy["n"].tolist() == [100] * 3 + [110] * 3 + [90] * 3
    assert tidy.loc[tidy["fold"] == "H", "segment"].unique().tolist() == ["holdout"]
    mae = C.tidy_fold_metrics(SMALL["per_fold"], "MAE")  # case-insensitive
    assert mae.loc[(mae["fold"] == "D2") & (mae["model"] == "ewma"), "value"].item() == pytest.approx(0.041)
    # Already tidy input (value column named after the metric) passes through.
    long = pd.DataFrame({"fold": ["D1", "D1"], "model": ["ml", "hist"], "qlike": [0.1, 0.2]})
    assert C.tidy_fold_metrics(long, "qlike")["value"].tolist() == [0.1, 0.2]
    assert C.tidy_fold_metrics(pd.DataFrame(), "qlike").empty


def test_fold_metric_chart_groups_by_model() -> None:
    fig = C.fold_metric_chart(SMALL["per_fold"], "qlike")
    assert [t.name for t in fig.data] == ["ML forecast", "Historical-vol baseline", "EWMA baseline"]
    assert fig.data[0].marker.color == T.SERIES["ml"]
    assert list(fig.data[0].x) == ["D1", "D2", "H"]
    assert list(fig.data[1].y) == [0.22, 0.24, 0.25]
    assert fig.layout.barmode == "group"
    assert list(fig.layout.xaxis.categoryarray) == ["D1", "D2", "H"]
    tidy_fig = C.fold_metric_chart(C.tidy_fold_metrics(SMALL["per_fold"], "qlike"), "qlike")
    assert [list(t.y) for t in tidy_fig.data] == [list(t.y) for t in fig.data]


def test_per_year_chart_colours_follow_sign() -> None:
    fig = C.per_year_chart(SMALL["per_year"])
    bar = fig.data[0]
    assert list(bar.x) == ["2020", "2021"]
    assert list(bar.y) == [4.76, -7.14]  # percent units, plotted as given
    assert list(bar.marker.color) == [T.SERIES["gain"], T.SERIES["loss"]]
    assert list(bar.text) == ["+4.8%", "-7.1%"]
    assert fig.layout.yaxis.ticksuffix == "%"
    lo, hi = fig.layout.yaxis.range
    assert lo < -7.14 and hi > 4.76


def test_importance_chart_order_top_n_and_error_bars() -> None:
    table = pd.DataFrame({"feature": [f"f{i}" for i in range(20)],
                          "mean_increase": np.linspace(-0.01, 0.09, 20)[::-1],
                          "std_increase": np.full(20, 0.002)})
    fig = C.importance_chart(table, top_n=5)
    bar = fig.data[0]
    # Largest five are f0..f4 (mean_increase descending); Plotly draws the last category on top.
    assert list(bar.y) == ["f4", "f3", "f2", "f1", "f0"]
    assert list(bar.error_x.array) == [0.002] * 5
    fig2 = C.importance_chart(SMALL["importance"])
    colors = list(fig2.data[0].marker.color)
    # Rows plotted bottom-up: mom_60 (negative -> neutral), ewma_vol, rv_20.
    assert list(fig2.data[0].y) == ["mom_60", "ewma_vol", "rv_20"]
    assert colors == [T.COLORS["slate"], T.SERIES["ml"], T.SERIES["ml"]]
    fig3 = C.importance_chart(SMALL["importance"].rename(columns={"feature": "group_name"}), label_col="group_name")
    assert not _is_no_data(fig3)


# =======================================================================================
# Backtests
# =======================================================================================
def test_equity_chart_semantics_and_colours() -> None:
    fig = C.equity_chart(SMALL["eq"], {"vt_ml": "ML vol target"}, holdout_start=SMALL["idx"][100])
    assert "Simulated" in fig.layout.title.text
    by_name = {t.name: t for t in fig.data}
    assert by_name[C.STRATEGY_LABELS["buy_hold"]].line.color == T.SERIES["buy_hold"]
    assert by_name[C.STRATEGY_LABELS["vt_hist"]].line.color == T.SERIES["vt_hist"]
    assert by_name["ML vol target"].line.color == T.SERIES["vt_ml"]  # custom label, same semantic colour
    # Values are plotted as given (no normalisation to a start value of 1 or 100).
    np.testing.assert_array_equal(np.asarray(by_name["ML vol target"].y, dtype=float),
                                  SMALL["eq"]["vt_ml"].to_numpy(dtype=float))
    assert any(pd.Timestamp(s.x0) == SMALL["idx"][100] for s in fig.layout.shapes)
    assert len(fig.layout.shapes) < 20
    unknown = C.equity_chart({"other": SMALL["eq"]["vt_ml"]}, None)
    assert unknown.data[0].line.color == T.COLORS["amber"]  # first fallback, never a reused semantic colour


def test_drawdown_hand_checked() -> None:
    idx = pd.bdate_range("2023-01-02", periods=4)
    eq = pd.Series([100.0, 110.0, 99.0, 121.0], index=idx)
    fig = C.drawdown_chart({"vt_ml": eq}, None)
    # running max = [100, 110, 110, 121] -> drawdown = [0, 0, 99/110 - 1 = -0.1, 0]
    np.testing.assert_allclose(np.asarray(fig.data[0].y, dtype=float), [0.0, 0.0, -0.1, 0.0], atol=1e-12)
    assert fig.layout.yaxis.tickformat == ".0%"
    assert fig.layout.yaxis.range[1] >= 0 and fig.layout.yaxis.range[0] < -0.1


def test_exposure_chart_range_and_shape() -> None:
    fig = C.exposure_chart(SMALL["weights"], None)
    assert tuple(fig.layout.yaxis.range) == (0, 1.05)
    assert fig.layout.yaxis.tickformat == ".0%"
    assert all(t.line.shape == "hv" for t in fig.data)
    assert np.allclose(np.asarray(fig.data[0].y, dtype=float), 0.6)  # weights are not rescaled


def test_rolling_annualized_vol_hand_checked_and_trailing() -> None:
    idx = pd.bdate_range("2023-01-02", periods=4)
    r = pd.Series([0.01, -0.01, 0.01, -0.01], index=idx)
    vol = C.rolling_annualized_vol(r, window=2)
    # window [0.01, -0.01]: mean 0, sample var = (1e-4 + 1e-4) / (2 - 1) = 2e-4, sd = 0.0141421356
    # annualised: 0.0141421356 * sqrt(252) = 0.0141421356 * 15.8745079 = 0.2244994
    assert np.isnan(vol.iloc[0])
    np.testing.assert_allclose(vol.iloc[1:].to_numpy(), [0.2244994432] * 3, rtol=1e-9)
    # No look-ahead: a shock at position 10 cannot change the estimate at positions < 10.
    base = pd.Series(np.tile([0.01, -0.01], 15), index=pd.bdate_range("2023-01-02", periods=30))
    shocked = base.copy()
    shocked.iloc[10] = 0.2
    v0, v1 = C.rolling_annualized_vol(base, 5), C.rolling_annualized_vol(shocked, 5)
    np.testing.assert_array_equal(v0.iloc[:10].to_numpy(), v1.iloc[:10].to_numpy())
    assert (v1.iloc[10:15] > v0.iloc[10:15]).all()  # affects exactly the 5 windows containing it
    np.testing.assert_allclose(v0.iloc[15:].to_numpy(), v1.iloc[15:].to_numpy())


def test_rolling_vol_chart_target_line() -> None:
    fig = C.rolling_vol_chart(SMALL["rets"], None, 0.10, window=21)
    target = _trace(fig, "Target vol 10%")
    assert list(target.y) == [0.10, 0.10]
    strat = _trace(fig, C.STRATEGY_LABELS["buy_hold"])
    expected = C.rolling_annualized_vol(SMALL["rets"]["buy_hold"], 21).dropna()
    np.testing.assert_allclose(np.asarray(strat.y, dtype=float), expected.to_numpy())


STRATEGY_NAMES = [C.STRATEGY_LABELS[k] for k in ("buy_hold", "vt_hist", "vt_ml")]


def test_cost_sensitivity_chart_long_and_indexed() -> None:
    fig = C.cost_sensitivity_chart(SMALL["cost"])
    assert [t.name for t in fig.data] == STRATEGY_NAMES
    assert list(fig.data[2].x) == [0.0, 5.0, 10.0]
    np.testing.assert_allclose(list(fig.data[2].y), [0.8, 0.78, 0.76])
    shuffled = SMALL["cost"].sample(frac=1.0, random_state=0).set_index(["cost_bps", "strategy"])
    fig2 = C.cost_sensitivity_chart(shuffled)
    vt_ml = _trace(fig2, C.STRATEGY_LABELS["vt_ml"])
    assert list(vt_ml.x) == [0.0, 5.0, 10.0]  # sorted by cost
    cagr_fig = C.cost_sensitivity_chart(SMALL["cost"].assign(cagr=0.05), metric="cagr")
    assert cagr_fig.layout.yaxis.tickformat == ".0%"
    # Hover keeps two decimals of percent: CAGRs of 5.6% and 5.1% must stay distinguishable.
    assert "%{y:.2%}" in cagr_fig.data[0].hovertemplate
    # Legend follows the canonical strategy order even when the rows arrive in another order.
    reordered = SMALL["cost"].iloc[::-1]
    assert [t.name for t in C.cost_sensitivity_chart(reordered).data] == STRATEGY_NAMES


def test_annual_returns_chart() -> None:
    fig = C.annual_returns_chart(SMALL["annual"])
    assert [t.name for t in fig.data] == STRATEGY_NAMES
    assert list(fig.data[0].x) == ["2020", "2021"]
    assert list(fig.data[2].y) == [0.08, -0.01]
    assert fig.data[2].marker.color == T.SERIES["vt_ml"]
    assert fig.layout.barmode == "group" and fig.layout.yaxis.tickformat == ".0%"
    assert "Simulated" in fig.layout.title.text


def test_semantic_wording_across_charts() -> None:
    d = SMALL
    assert C.price_chart(d["prices"]).layout.title.text.startswith("Observed")
    assert C.drawdown_chart(d["eq"], None).layout.title.text.startswith("Simulated")
    assert C.exposure_chart(d["weights"], None).layout.title.text.startswith("Simulated")
    assert "out-of-sample" in C.rolling_coverage_chart(pd.Series(0.8, index=d["idx"]), 0.8).layout.title.text
    fc = _builders(d)["forecast_chart"]()
    names = [t.name for t in fc.data]
    assert any(n.startswith("Observed") for n in names)
    assert any(n.startswith("Forecast (out-of-sample)") for n in names)
    assert "Latest forecast (full-history model)" in names
    # Volatility axes are percentages of decimal inputs.
    assert fc.layout.yaxis.tickformat == ".0%"
    assert np.nanmax(np.asarray(_trace(fc, "Forecast (out-of-sample)").y, dtype=float)) < 1.0


# =======================================================================================
# Review additions: readability, honesty of labels, integration with other modules
# =======================================================================================
def _d3_fixed_trimmed(value: float, spec: str) -> str:
    """Python emulation of a d3 ``",.N~f"`` / ``",.Nf"`` tick format (enough for these tests)."""
    m = re.fullmatch(r",\.(\d+)(~?)f", spec)
    assert m, f"unexpected tick format {spec!r}"
    text = f"{value:,.{int(m.group(1))}f}"
    if m.group(2) and "." in text:
        text = text.rstrip("0").rstrip(".")
    return text


@pytest.mark.parametrize("builder", ["price", "regime", "equity"])
def test_value_axis_ticks_stay_distinct_for_low_prices(builder: str) -> None:
    idx = pd.bdate_range("2021-01-04", periods=40)
    low = pd.Series(np.linspace(2.1, 2.9, 40), index=idx)
    fig = {
        "price": lambda: C.price_chart(low),
        "regime": lambda: C.regime_price_chart(low, pd.Series(1, index=idx), {1: "x"}),
        "equity": lambda: C.equity_chart({"vt_ml": low}),
    }[builder]()
    spec = fig.layout.yaxis.tickformat
    # Plotly would put ticks at 2.2, 2.4, 2.6, 2.8 on this range. A ",.0f" format prints
    # "2, 2, 3, 3" (duplicated, misleading labels); the labels must stay distinct.
    labels = [_d3_fixed_trimmed(v, spec) for v in (2.2, 2.4, 2.6, 2.8)]
    assert labels == ["2.2", "2.4", "2.6", "2.8"]
    # Large values keep thousands separators and no spurious decimals.
    assert _d3_fixed_trimmed(1_250_000.0, spec) == "1,250,000"


def test_value_hover_formats_follow_magnitude() -> None:
    idx = pd.bdate_range("2021-01-04", periods=3)
    sub_dollar = C.price_chart(pd.Series([0.51, 0.52, 0.53], index=idx))
    assert "%{y:,.4f}" in sub_dollar.data[0].hovertemplate  # 0.5123 must not print as 0.51/0.52 only
    dollars = C.price_chart(pd.Series([101.0, 102.0, 103.0], index=idx))
    assert "%{y:,.2f}" in dollars.data[0].hovertemplate
    eq = C.equity_chart({"vt_ml": pd.Series([100_000.0, 101_000.0, 99_000.0], index=idx)})
    assert "%{y:,.0f}" in eq.data[0].hovertemplate


def test_forecast_chart_coverage_label_follows_latest_forecast() -> None:
    pred = _pred_frame(n=60, horizon=5)
    latest = {"date": pred.index[-1], "point": 0.2, "lower": 0.12, "upper": 0.33, "coverage": 0.9}
    # No explicit coverage -> the latest forecast's own nominal coverage (90%) labels the band.
    fig = C.forecast_chart(pred, latest, None, 5)
    assert any(str(t.name).startswith("90% prediction interval") for t in fig.data)
    assert "90% interval" in _trace(fig, "Latest forecast").hovertemplate
    # An explicit value wins; without either, the default is 80%.
    assert any(str(t.name).startswith("80% prediction interval")
               for t in C.forecast_chart(pred, latest, None, 5, coverage=0.8).data)
    assert any(str(t.name).startswith("80% prediction interval") for t in C.forecast_chart(pred, None, None, 5).data)


def test_forecast_chart_holdout_shading_stops_at_last_holdout_row() -> None:
    # _pred_frame(n=120, horizon=5): rows 0..83 dev (int(0.7 * 120) = 84), rows 84..119 holdout,
    # then the last 5 rows (115..119) are overwritten as "unlabeled". Last holdout row = 114.
    pred = _pred_frame(n=120, horizon=5)
    assert pred["segment"].iloc[114] == "holdout" and pred["segment"].iloc[115] == "unlabeled"
    fig = C.forecast_chart(pred, {"date": pred.index[-1], "point": 0.2}, pred.index[84], 5)
    rects = [s for s in fig.layout.shapes if s.type == "rect"]
    assert len(rects) == 1
    assert pd.Timestamp(rects[0].x0) == pred.index[84]
    assert pd.Timestamp(rects[0].x1) == pred.index[114]  # not pred.index[119]: no outcome yet there
    # Without a segment column the shading runs to the last forecast date (nothing better known).
    fig2 = C.forecast_chart(pred.drop(columns="segment"), None, pred.index[84], 5)
    assert pd.Timestamp(next(s for s in fig2.layout.shapes if s.type == "rect").x1) == pred.index[119]


def test_regime_probability_chart_retrospective_is_prominent() -> None:
    idx = pd.bdate_range("2021-01-01", periods=5)
    probs = pd.DataFrame({"S1": [0.6] * 5, "S2": [0.4] * 5}, index=idx)
    retro = C.regime_probability_chart(probs, {}, retrospective=True)
    # Provenance marks (tokens.provenance) in the subtitle replaced the ALL-CAPS badge annotations.
    assert "retrospective" in retro.layout.title.text.lower()
    assert "Retrospective (in-sample)" in retro.layout.title.subtitle.text
    causal = C.regime_probability_chart(probs, {})
    assert "retrospective" not in causal.layout.title.text.lower()
    assert "retrospective" not in causal.layout.title.subtitle.text.lower()
    assert "causal out-of-sample" in causal.layout.title.subtitle.text
    # The retrospective price chart also says so in the title itself (not only in the badge).
    fig = C.regime_price_chart(SMALL["prices"], SMALL["assignments"], SMALL["labels"], retrospective=True)
    assert "retrospective" in fig.layout.title.text.lower()


def test_rolling_coverage_chart_without_nominal() -> None:
    fig = C.rolling_coverage_chart(pd.Series(0.8, index=pd.bdate_range("2021-01-01", periods=5)), float("nan"))
    names = [t.name for t in fig.data]
    assert names == ["Realised coverage, trailing 63 forecasts"]  # no NaN line, no "Nominal —"
    assert T.MISSING not in fig.layout.title.subtitle.text


def test_fold_metric_chart_holdout_tick_and_tuning_note() -> None:
    fig = C.fold_metric_chart(SMALL["per_fold"], "qlike", dev_tuned=True)
    assert list(fig.layout.xaxis.ticktext) == ["D1", "D2", "H (final holdout)"]
    assert list(fig.layout.xaxis.tickvals) == ["D1", "D2", "H"]
    assert "used for model selection" in fig.layout.title.subtitle.text
    # No floating annotation that could collide with the legend row.
    assert not any("holdout" in str(a.text).lower() for a in fig.layout.annotations)
    untuned = C.fold_metric_chart(SMALL["per_fold"], "qlike", dev_tuned=False).layout.title.subtitle.text
    assert "no hyper-parameter search" in untuned and "used for model selection" not in untuned
    neutral = C.fold_metric_chart(SMALL["per_fold"], "qlike").layout.title.subtitle.text
    assert "used for model selection" not in neutral


def test_per_year_chart_marks_segments() -> None:
    fig = C.per_year_chart(SMALL["per_year"])  # 2020 "dev", 2021 "mixed"
    ticks = list(fig.layout.xaxis.ticktext)
    assert ticks[0].startswith("2020") and "dev" in ticks[0] and "holdout" not in ticks[0]
    assert ticks[1].startswith("2021") and "dev + holdout" in ticks[1]
    assert list(fig.layout.xaxis.tickvals) == ["2020", "2021"]
    # Missing segment / best_baseline (pandas 3 keeps NaN as float after astype(str)) must not crash.
    gaps = pd.DataFrame({"ml_vs_best_baseline_pct": [1.0, -2.0], "segment": ["dev", np.nan],
                         "best_baseline": [np.nan, "ewma"], "n": [10, np.nan]},
                        index=pd.Index([2020, 2021], name="year"))
    fig2 = C.per_year_chart(gaps)
    assert list(fig2.layout.xaxis.ticktext)[1] == "2021"  # no segment line, no "nan"
    assert "nan" not in " ".join(map(str, fig2.data[0].customdata[:, 2]))
    assert list(fig2.data[0].customdata[:, 1]) == ["best baseline", "EWMA baseline"]
    json.loads(fig2.to_json())


def test_importance_chart_group_title() -> None:
    groups = pd.DataFrame({"group": ["volatility", "momentum"], "mean_increase": [0.03, 0.001],
                           "std_increase": [0.002, 0.001]})
    fig = C.importance_chart(groups, label_col="group")
    assert "feature group" in fig.layout.title.text
    assert list(fig.data[0].y) == ["momentum", "volatility"]  # largest on top (drawn last)
    assert "feature group" not in C.importance_chart(SMALL["importance"]).layout.title.text


def test_forecast_scatter_round_log_ticks() -> None:
    idx = pd.bdate_range("2022-01-03", periods=5)
    y = np.array([0.25, 0.12, 0.18, 0.22, 0.28])
    pred = pd.DataFrame({"y_true": y, "pred_ml": y * 1.1, "pred_hist": y, "pred_ewma": y * 2.0,
                         "segment": "holdout"}, index=idx)
    fig = C.forecast_scatter(pred)
    # Plotted values: realised/hist 0.12..0.28, ML 0.132..0.308 (EWMA is not the best baseline).
    # Range: lo = 0.12 / 1.15 = 0.1043, hi = 0.308 * 1.15 = 0.3542 -> round ticks inside:
    # 0.15, 0.2, 0.3 (0.1 < lo is excluded).
    assert list(fig.layout.xaxis.tickvals) == [0.15, 0.2, 0.3]
    assert list(fig.layout.yaxis.tickvals) == [0.15, 0.2, 0.3]
    assert fig.layout.xaxis.tickangle == 0


def test_strategy_order_is_canonical() -> None:
    eq = SMALL["eq"]
    shuffled = {"vt_ml": eq["vt_ml"], "buy_hold": eq["buy_hold"], "vt_hist": eq["vt_hist"]}
    for fig in (C.equity_chart(shuffled), C.drawdown_chart(shuffled), C.exposure_chart(shuffled)):
        assert [t.name for t in fig.data] == STRATEGY_NAMES
    annual = SMALL["annual"][["vt_ml", "vt_hist", "buy_hold"]]
    assert [t.name for t in C.annual_returns_chart(annual).data] == STRATEGY_NAMES


def test_default_strategy_labels_match_backtest_module() -> None:
    # The UI may pass comparison.labels to some charts and nothing to others; both must agree.
    from src.backtesting.comparison import STRATEGY_LABELS as BACKTEST_LABELS

    assert C.STRATEGY_LABELS == dict(BACKTEST_LABELS)


@pytest.mark.parametrize("name", ["price_chart", "forecast_chart", "equity_chart", "regime_price_chart"])
def test_mark_synthetic_watermark(name: str) -> None:
    fig = _builders(SMALL)[name]()
    before = [a.text for a in fig.layout.annotations]
    out = C.mark_synthetic(fig)
    assert out is fig
    texts = [a.text for a in fig.layout.annotations]
    assert texts.count(C.SYNTHETIC_WATERMARK) == 1 and texts[: len(before)] == before  # nothing else touched
    C.mark_synthetic(fig)  # idempotent
    assert [a.text for a in fig.layout.annotations].count(C.SYNTHETIC_WATERMARK) == 1
    mark = next(a for a in fig.layout.annotations if a.text == C.SYNTHETIC_WATERMARK)
    assert (mark.xref, mark.yref, mark.x, mark.y) == ("paper", "paper", 0.5, 0.5)
    assert "SYNTHETIC DEMO DATA" in fig.to_json()  # survives serialisation (PNG export)
    # Unmarked figures carry no watermark.
    assert C.SYNTHETIC_WATERMARK not in _builders(SMALL)[name]().to_json()


def test_num_compact_promotes_rounded_units() -> None:
    # 999,950 / 1,000 = 999.95 -> "1000.0K" at 1 decimal; must read "1.0M" (999,950 / 1e6 = 0.99995).
    assert T.num(999_950, digits=1, compact=True) == "1.0M"
    # 999,949 / 1,000 = 999.949 -> "999.9K" (does not round up to 1,000).
    assert T.num(999_949, digits=1, compact=True) == "999.9K"
    assert T.num(-2_500_000, digits=1, compact=True) == "-2.5M"


def test_state_helpers() -> None:
    assert C.state_id("S3") == 3 and C.state_id(4) == 4 and C.state_id(2.0) == 2 and C.state_id(" s5 ") == 5
    assert C.state_name(2, {"S2": "Calm"}) == "S2 · Calm"
    assert C.state_name(2, {2: "Calm"}) == "S2 · Calm"
    assert C.state_name(7, {1: "x"}) == "S7"


# =======================================================================================
# Web frontend: token-driven, responsive, static figures (added with the React/plotly.js UI)
# =======================================================================================
_TAG = re.compile(r"<[^>]+>")


def test_state_name_uses_labeling_format_state() -> None:
    from src.regimes.labeling import format_state

    # One display rule for state names: a disambiguation suffix naming the same state is dropped.
    assert C.state_name(2, {2: "Calm (S2)"}) == format_state(2, "Calm (S2)") == "S2 · Calm"
    assert C.state_name(3, {"S3": "Calm (S2)"}) == "S3 · Calm (S2)"  # a suffix naming another state stays
    assert C.state_name(4, None) == format_state(4, None) == "S4"


def test_regime_price_chart_log_scale() -> None:
    idx = pd.bdate_range("2024-01-01", periods=8, name="date")
    close = [10.0, 20.0, 40.0, 80.0, 160.0, 320.0, 640.0, 1280.0]
    prices = pd.DataFrame({"close": close}, index=idx)
    states = pd.Series([1, 1, 2, 2, 2, 1, 3, 3], index=idx)
    lin = C.regime_price_chart(prices, states, {1: "a"})
    log = C.regime_price_chart(prices, states, {1: "a"}, log_scale=True)
    assert lin.layout.yaxis.type != "log" and log.layout.yaxis.type == "log"
    assert "log" in log.layout.yaxis.title.text and "log" not in lin.layout.yaxis.title.text
    for fig in (lin, log):  # plotted values are unchanged
        line = next(t for t in fig.data if t.type == "scatter")
        assert list(line.y) == close
    # Padding is 4 % of the log range on each side: log10(1280 / 10) = log10(128) = 2.10721,
    # so the range is [1 - 0.04 * 2.10721, log10(1280) + 0.04 * 2.10721] = [0.91571, 3.19150]
    # (Plotly log-axis ranges are in log10 units).
    r0, r1 = log.layout.yaxis.range
    assert r0 == pytest.approx(1.0 - 0.04 * np.log10(128.0))
    assert r1 == pytest.approx(np.log10(1280.0) + 0.04 * np.log10(128.0))
    # Shading bars stay in data units and fill the panel: base 10**r0, height 10**r1 - 10**r0.
    shading = [t for t in log.data if t.type == "bar" and not t.showlegend]
    assert shading and all(t.base == pytest.approx(10 ** r0) and np.allclose(t.y, 10 ** r1 - 10 ** r0) for t in shading)
    assert tuple(log.layout.yaxis2.range) == (0, 1)  # the state ribbon stays linear
    # Non-positive prices cannot sit on a log axis: fall back to a linear axis instead of failing.
    neg = C.regime_price_chart(pd.Series([-1.0, 2.0, 3.0], index=idx[:3]), states.iloc[:3], None, log_scale=True)
    assert neg.layout.yaxis.type != "log"


def _all_figures() -> dict[str, go.Figure]:
    figs = {name: build() for name, build in _builders(SMALL).items()}
    figs.update({f"empty_{name}": call() for name, call in EMPTY_CALLS.items()})
    figs["synthetic_forecast"] = C.mark_synthetic(_builders(SMALL)["forecast_chart"]())
    return figs


ALL_FIGURES = _all_figures()


@pytest.mark.parametrize("name", list(ALL_FIGURES))
def test_figures_are_static_and_width_independent(name: str) -> None:
    payload = json.loads(ALL_FIGURES[name].to_json())
    layout = payload["layout"]
    template = layout["template"]["layout"]
    # Charts never animate: no frames, no layout.transition (figure or template).
    assert not payload.get("frames")
    assert "transition" not in layout and "transition" not in template
    # Nothing assumes a panel width: no fixed width and no hand-sized margins; the template's
    # title, legend and axes reserve their own room.
    assert "width" not in layout and "width" not in template
    assert "margin" not in layout
    assert template["title"]["automargin"] is True and template["title"]["yref"] == "container"
    assert template["xaxis"]["automargin"] is True and template["yaxis"]["automargin"] is True
    assert template["legend"]["xref"] == "paper" and template["legend"]["yref"] == "paper"


@pytest.mark.parametrize("name", list(_builders(SMALL)))
def test_titles_and_subtitles_fit_narrow_panels(name: str) -> None:
    # plotly.js does not wrap text: every title and subtitle line must fit a ~320 px panel
    # (checked in a browser with the bundled Fira Sans: <= 48 / <= 52 characters fit).
    fig = _builders(SMALL)[name]()
    assert len(_TAG.sub("", str(fig.layout.title.text))) <= 48, fig.layout.title.text
    lines = str(fig.layout.title.subtitle.text or "").split("<br>")
    assert len(lines) <= 3
    for line in lines:
        assert len(_TAG.sub("", line)) <= 52, line


def test_profile_panel_titles_fit_two_columns() -> None:
    fig = C.regime_profile_chart(SMALL["profiles"])
    for ann in fig.layout.annotations[:4]:
        assert all(len(part) <= 22 for part in str(ann.text).split("<br>")), ann.text
    # Panel titles stay inside the plot area (below the legend on top of it).
    assert all(0.0 <= float(a.y) <= 1.0 for a in fig.layout.annotations[:4])
