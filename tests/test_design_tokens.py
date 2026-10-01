"""Design tokens (design/tokens.json): WCAG contrast computed from the file itself, and the Python
side (theme.py, the Plotly template, chart text) as a faithful view of the same file.

Contrast ratios are computed independently here (WCAG 2.x sRGB relative luminance), never via
theme.py or charts.py helpers.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import plotly.graph_objects as go
import plotly.io as pio
import pytest

from src.visualization import charts as C
from src.visualization import theme as T
from tests.test_charts import ALL_FIGURES, SMALL

ROOT = Path(__file__).resolve().parent.parent
TOKENS_FILE = ROOT / "design" / "tokens.json"
TOK = json.loads(TOKENS_FILE.read_text(encoding="utf-8"))
COL = TOK["color"]
CHART = TOK["chart"]
SURFACES = ("bg", "surface", "surface_alt")
ACCENTS = ("teal", "blue", "amber", "red", "green", "violet", "slate")
HEX = re.compile(r"^#[0-9A-Fa-f]{6}$")
SPAN_COLOR = re.compile(r"<span style='color:(#[0-9A-Fa-f]{6})'>")


# ---------------------------------------------------------------------------------------
# independent WCAG helpers
# ---------------------------------------------------------------------------------------
def _rgb(hex_color: str) -> tuple[float, float, float]:
    h = hex_color.lstrip("#")
    return tuple(int(h[i : i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]


def _luminance(rgb: tuple[float, float, float]) -> float:
    lin = [(c / 255) / 12.92 if c / 255 <= 0.04045 else ((c / 255 + 0.055) / 1.055) ** 2.4 for c in rgb]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def contrast(a: str | tuple, b: str | tuple) -> float:
    la = _luminance(_rgb(a) if isinstance(a, str) else a)
    lb = _luminance(_rgb(b) if isinstance(b, str) else b)
    hi, lo = max(la, lb), min(la, lb)
    return (hi + 0.05) / (lo + 0.05)


def blend(fg: str, bg: str, alpha: float) -> tuple[float, float, float]:
    """``fg`` at opacity ``alpha`` composited over an opaque ``bg`` (sRGB, as browsers do)."""
    f, b = _rgb(fg), _rgb(bg)
    return tuple(b[i] + (f[i] - b[i]) * alpha for i in range(3))  # type: ignore[return-value]


def test_contrast_helper_hand_values() -> None:
    # White on black is (1 + 0.05) / (0 + 0.05) = 21; identical colours give 1.
    assert contrast("#FFFFFF", "#000000") == pytest.approx(21.0)
    assert contrast("#777777", "#777777") == pytest.approx(1.0)
    # #777777: c = 0x77/255 = 0.46667 -> ((0.46667 + 0.055) / 1.055) ** 2.4 = 0.18447;
    # on white: 1.05 / (0.18447 + 0.05) = 4.478 (the classic "just fails AA" grey).
    assert contrast("#777777", "#FFFFFF") == pytest.approx(4.478, abs=0.001)


# ---------------------------------------------------------------------------------------
# tokens.json: contrast
# ---------------------------------------------------------------------------------------
def test_token_file_colours_are_hex() -> None:
    for key, value in COL.items():
        assert HEX.match(value), key
    assert all(HEX.match(c) for c in TOK["regime"])


@pytest.mark.parametrize("surface", SURFACES)
@pytest.mark.parametrize("ink", TOK["text_roles"]["allowed"])
def test_text_inks_meet_aa_on_every_surface(ink: str, surface: str) -> None:
    assert contrast(COL[ink], COL[surface]) >= 4.5, f"{ink} on {surface}"


def test_marks_only_colours_are_not_text_roles() -> None:
    # violet and slate are marks-only (they fail 4.5:1 on some surface), so never text.
    allowed = set(TOK["text_roles"]["allowed"])
    assert "violet" not in allowed and "slate" not in allowed
    assert {"text", "text_muted", "text_faint"} <= allowed


@pytest.mark.parametrize("surface", ("surface", "bg"))
@pytest.mark.parametrize("line", ("grid", "axis", "border_strong"))
def test_chart_lines_meet_3_to_1(line: str, surface: str) -> None:
    assert contrast(COL[line], COL[surface]) >= 3.0, f"{line} on {surface}"


@pytest.mark.parametrize("accent", ACCENTS)
def test_accents_meet_3_to_1_on_surface(accent: str) -> None:
    assert contrast(COL[accent], COL["surface"]) >= 3.0, accent


@pytest.mark.parametrize("color", TOK["regime"])
def test_regime_colours_meet_3_to_1_on_surface(color: str) -> None:
    assert contrast(color, COL["surface"]) >= 3.0, color


@pytest.mark.parametrize("surface", SURFACES)
def test_focus_ring_meets_3_to_1(surface: str) -> None:
    assert contrast(COL["focus"], COL[surface]) >= 3.0, surface


@pytest.mark.parametrize("fill", ("teal", "focus"))
def test_on_accent_ink_is_readable_on_accent_fills(fill: str) -> None:
    assert contrast(COL["on_accent"], COL[fill]) >= 4.5, fill


def test_provenance_tokens_are_complete_and_sentence_case() -> None:
    expected = {"observed", "forecast", "out_of_sample", "simulated", "model_probability", "retrospective", "warning"}
    assert expected <= set(TOK["provenance"])
    for key, spec in TOK["provenance"].items():
        if key.startswith("$"):
            continue
        assert spec["color"] in COL, key
        label = spec["label"]
        assert label[0].isupper() and not label.isupper() and label[1:] == label[1:].lower(), label  # sentence case
        assert spec["glyph"] and spec["meaning"], key
        # The glyph is a mark: >= 3:1 on the chart surface.
        assert contrast(COL[spec["color"]], COL["surface"]) >= 3.0, key


def test_regime_glyphs_are_plotly_marker_symbols() -> None:
    assert len(TOK["regime_glyph"]) == len(TOK["regime"])
    assert len(set(TOK["regime_glyph"])) == len(TOK["regime_glyph"])
    for symbol in TOK["regime_glyph"]:
        go.Scatter(marker={"symbol": symbol})  # raises ValueError for an unknown symbol


# ---------------------------------------------------------------------------------------
# theme.py is a view of tokens.json (single source of truth)
# ---------------------------------------------------------------------------------------
PRE_TOKEN_KEYS = ["bg", "surface", "surface_alt", "border", "grid", "text", "text_muted", "text_faint",
                  "teal", "blue", "amber", "red", "green", "violet", "slate"]


def test_theme_colors_equal_token_colors() -> None:
    assert T.COLORS == COL
    for key in PRE_TOKEN_KEYS + ["border_strong", "axis", "focus", "on_accent"]:
        assert key in T.COLORS, key  # every earlier key kept, the new ones added


def test_theme_constants_equal_tokens() -> None:
    assert T.FONT_STACK == TOK["font"]["sans"] and T.FONT_STACK.startswith('"Fira Sans"')
    assert T.MONO_STACK == TOK["font"]["mono"] and T.MONO_STACK.startswith('"Fira Code"')
    assert T.REGIME_COLORS == tuple(TOK["regime"])
    assert T.REGIME_GLYPHS == tuple(TOK["regime_glyph"])
    assert T.INTERVAL_ALPHA == CHART["interval_alpha"]
    assert T.DEFAULT_HEIGHT == CHART["default_height"]
    r, g, b = _rgb(COL["teal"])
    assert T.SERIES["interval"] == f"rgba({r}, {g}, {b}, {CHART['interval_alpha']:.3g})"
    assert T.TOKENS == TOK


def test_plotly_template_uses_token_values() -> None:
    layout = pio.templates[T.TEMPLATE_NAME].layout
    sans = TOK["font"]["sans"]
    for axis in (layout.xaxis, layout.yaxis):
        assert axis.gridcolor == COL["grid"]
        assert axis.griddash == CHART["grid_dash"] == "dot"
        assert axis.gridwidth == CHART["grid_width"]
        assert axis.linecolor == COL["axis"] and axis.zerolinecolor == COL["axis"]
        assert axis.tickfont.color == COL["text_muted"] and axis.tickfont.size == CHART["tick_size"]
        assert axis.tickfont.family == sans
        assert axis.title.font.color == COL["text_muted"] and axis.title.font.size == CHART["font_size"]
    assert layout.font.family == sans and layout.font.size == CHART["font_size"] and layout.font.color == COL["text"]
    assert layout.title.font.family == sans and layout.title.font.size == CHART["title_size"]
    assert layout.title.font.color == COL["text"]
    assert layout.title.subtitle.font.color == COL["text_muted"]
    assert layout.legend.font.family == sans and layout.legend.font.size == CHART["font_size"]
    assert layout.legend.font.color == COL["text_muted"]
    assert layout.hoverlabel.bgcolor == COL["surface_alt"] and layout.hoverlabel.font.color == COL["text"]
    assert layout.hoverlabel.font.size == CHART["font_size"] and layout.hoverlabel.font.family == sans
    # Transparent paper and plot: charts sit on the frontend's surface panels.
    assert layout.paper_bgcolor == "rgba(0,0,0,0)" and layout.plot_bgcolor == "rgba(0,0,0,0)"
    assert layout.height == CHART["default_height"]
    assert pio.templates[T.TEMPLATE_NAME].data.scatter[0].line.width == CHART["line_width"]
    fig = T.apply_template(go.Figure(go.Scatter(x=[1, 2], y=[1, 2])))
    assert fig.layout.font.family == sans  # top-level font too


# ---------------------------------------------------------------------------------------
# load_tokens: clear errors
# ---------------------------------------------------------------------------------------
def test_missing_token_file_raises_clear_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match=r"design/tokens\.json"):
        T.load_tokens(tmp_path / "tokens.json")


def test_invalid_token_file_raises_clear_error(tmp_path: Path) -> None:
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="not valid JSON"):
        T.load_tokens(bad_json)
    incomplete = json.loads(json.dumps(TOK))
    del incomplete["color"]["grid"]
    incomplete["color"]["axis"] = "grey"
    del incomplete["chart"]["tick_size"]
    path = tmp_path / "incomplete.json"
    path.write_text(json.dumps(incomplete), encoding="utf-8")
    with pytest.raises(ValueError, match=r"color\.grid.*color\.axis.*chart\.tick_size"):
        T.load_tokens(path)
    assert T.load_tokens(TOKENS_FILE) == TOK


# ---------------------------------------------------------------------------------------
# Chart text meets AA on the template background (charts are transparent over the surfaces)
# ---------------------------------------------------------------------------------------
def _is_heatmap_cell_label(fig: go.Figure, ann) -> bool:
    return any(t.type == "heatmap" for t in fig.data) and ann.xref == "x" and ann.yref == "y"


@pytest.mark.parametrize("name", list(ALL_FIGURES))
def test_chart_text_meets_aa(name: str) -> None:
    fig = ALL_FIGURES[name]
    template = fig.layout.template.layout
    default_ann = template.annotationdefaults.font.color
    for ann in fig.layout.annotations:
        color = ann.font.color or default_ann
        if ann.name == "aqrt_synthetic_watermark":
            # Large text (>= 18.66 px bold): >= 3:1 after opacity blending on both surfaces.
            assert ann.font.size >= 18.66 and ann.font.weight >= 700
            for surface in ("surface", "bg"):
                assert contrast(blend(color, COL[surface], ann.opacity), COL[surface]) >= 3.0, surface
            continue
        if _is_heatmap_cell_label(fig, ann):
            continue  # checked against each cell's own fill in tests/test_charts.py
        backgrounds = [ann.bgcolor] if ann.bgcolor else [COL["surface"], COL["bg"]]
        for bg in backgrounds:
            assert contrast(color, bg) >= 4.5, (ann.text, color, bg)
    for trace in fig.data:
        # Hover labels inherit the template (surface_alt + text ink); no trace overrides them.
        assert trace.hoverlabel.bgcolor is None and trace.hoverlabel.font.color is None
        textfont = getattr(trace, "textfont", None)
        if textfont is not None and textfont.color and isinstance(textfont.color, str):
            for surface in ("surface", "bg"):
                assert contrast(textfont.color, COL[surface]) >= 4.5, (trace.name, textfont.color)
    assert contrast(template.hoverlabel.font.color, template.hoverlabel.bgcolor) >= 4.5
    legend_color = fig.layout.legend.font.color or template.legend.font.color
    for surface in ("surface", "bg"):
        assert contrast(legend_color, COL[surface]) >= 4.5
    # Provenance glyphs in subtitles are marks: >= 3:1 on the chart surface.
    for glyph_color in SPAN_COLOR.findall(str(fig.layout.title.subtitle.text or "")):
        assert contrast(glyph_color, COL["surface"]) >= 3.0, glyph_color


def test_provenance_marks_follow_tokens() -> None:
    d = ALL_FIGURES
    prov = TOK["provenance"]
    retro = C.regime_price_chart(SMALL["prices"], SMALL["assignments"], SMALL["labels"], retrospective=True)
    sub = retro.layout.title.subtitle.text
    assert COL[prov["retrospective"]["color"]] in sub and prov["retrospective"]["label"] in sub
    for name in ("equity_chart", "drawdown_chart", "exposure_chart", "rolling_vol_chart",
                 "cost_sensitivity_chart", "annual_returns_chart"):
        sub = d[name].layout.title.subtitle.text
        assert COL[prov["simulated"]["color"]] in sub and "Simulated, not live trading" in sub, name
    causal = d["regime_price_chart"].layout.title.subtitle.text
    assert COL[prov["out_of_sample"]["color"]] in causal and prov["out_of_sample"]["label"] in causal
    probs = d["regime_probability_chart"].layout.title.subtitle.text
    assert COL[prov["model_probability"]["color"]] in probs and prov["model_probability"]["label"] in probs
    # No ALL-CAPS badges remain in chart text (the synthetic watermark is the one deliberate stamp).
    for name, fig in d.items():
        texts = [str(a.text) for a in fig.layout.annotations if a.name != "aqrt_synthetic_watermark"]
        assert "RETROSPECTIVE" not in " ".join(texts) + str(fig.layout.title.subtitle.text), name
