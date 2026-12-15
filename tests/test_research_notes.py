"""Reconcile displayed results with the numerical evidence, including signs and rounding."""

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PRIMARY = ROOT / "research/industry"
FOLLOWUP = ROOT / "research/calibration"
HOME = ROOT / "README.md"
STUDY = PRIMARY / "README.md"
SCALE = FOLLOWUP / "README.md"


def _panels(folder):
    return json.loads((folder / "summary.json").read_bytes())["panels"]


def _table(file: Path, heading: str):
    lines = file.read_text(encoding="utf-8").splitlines()
    (idx,) = [i for i, line in enumerate(lines) if line.startswith("| " + heading)]
    for row in lines[idx + 2 :]:
        if not row.startswith("|"):
            break
        yield [cell.strip().replace("**", "").replace("−", "-") for cell in row.strip("|").split("|")]


def _interval(cell):
    return f"[{cell['lo']:+.5f}, {cell['hi']:+.5f}]"


def test_all_models_and_metrics_in_the_study():
    models = {
        "Trailing 20-day RMS": "hist",
        "EWMA": "ewma",
        "HAR ridge": "har_ridge",
        "GJR-GARCH": "gjr",
        "Symmetric": "symmetric",
        "Own": "own",
        "Peers": "peers",
        "Peers delayed one day": "lag1",
        "Peers delayed 252 days": "stale",
    }
    panels = _panels(PRIMARY / "evidence")
    assert set(panels[0]["metrics"]) == set(models.values())
    scores = {
        label: [
            *(f"{p['metrics'][name]['qlike']:.5f}" for p in panels),
            *(f"{p['metrics'][name]['mae_pp']:.3f}" for p in panels[:2]),
        ]
        for label, name in models.items()
    }
    assert list(_table(STUDY, "Model | Value")) == [[label, *row] for label, row in scores.items()]


def test_primary_contrasts_and_robustness():
    contrasts = []
    diagnostics = []
    for p in _panels(PRIMARY / "evidence")[:2]:
        h = p["horizon"]
        for name, label in [("own", "Own"), ("gjr", "GJR")]:
            c = p["contrasts"][name]
            test = c["tests"][0]
            contrasts.append(
                [
                    str(h),
                    label,
                    f"{c['delta']:+.5f}",
                    f"{c['pct']:+.2f}%",
                    _interval(test),
                    f"{test['p']:.4f}",
                    f"{c['adjusted_p']:.4f}",
                ]
            )
            omitted = [y["omit"][name] for y in p["yearly"]]
            counts = []
            for group in [p["industry"], p["yearly"]]:
                wins = sum(row["qlike"][name] > row["qlike"]["peers"] for row in group)
                counts.append(f"{wins}/{len(group)}")
            diagnostics.append(
                [
                    f"{h} vs {label}",
                    *counts,
                    f"{sum(x > 0 for x in c['offsets'])}/{h}",
                    f"[{min(omitted):+.5f}, {max(omitted):+.5f}]",
                ]
            )
    assert list(_table(STUDY, "Horizon | Comparator")) == contrasts
    assert list(_table(STUDY, "Value-weighted comparison")) == diagnostics


def test_simulated_control_scores():
    sim = json.loads((PRIMARY / "controls.json").read_bytes())
    expected = []
    for scenario, label in [
        ("signal", "Driving innovation plus noise"),
        ("null", "Unrelated innovation plus noise"),
    ]:
        row = [label]
        for s in sim["results"]:
            if s["scenario"] == scenario:
                row.extend([f"{s['mean']:+.5f}", f"{s['positive']}/{sim['replications']}"])
        expected.append(row)
    assert list(_table(STUDY, "Signal to the peers")) == expected


def test_calibration_tables_and_homepage_claims():
    rows, errors, choices, gaps, home = [], [], [], [], []
    for era in ("earlier", "recent"):
        for p in _panels(FOLLOWUP / "evidence" / era):
            key = [era.capitalize(), str(p["horizon"])]
            c = p["contrasts"]["har_ridge"]
            t = c["tests"][0]
            adj = f"{c['adjusted_p']:.4f}" if c["adjusted_p"] is not None else "—"
            rows.append([*key, f"{c['delta']:+.5f}", f"{c['pct']:.2f}%", _interval(t), f"{t['p']:.4f}", adj])
            m = p["metrics"]
            raw, fixed = m["har_ridge"], m["har_ridge_504"]
            errors.append([*key, *(f"{raw[k]:.3f} → {fixed[k]:.3f}" for k in ["mae_pp", "variance_ratio"])])
            for model, label in [("har_ridge", "HAR"), ("gjr", "GJR")]:
                choices.append(
                    [*key, label, *(f"{m[model + w]['qlike']:.5f}" for w in ("", "_504", "_252", "_126"))]
                )
            gaps.append(
                [*key, *(f"{p['scale'][k]:.5f}" for k in ("raw_gap", "removable_gap", "residual_gap"))]
            )
            if era == "earlier":
                home.append(
                    [
                        key[1] + " sessions",
                        f"{raw['qlike']:.5f}",
                        f"{fixed['qlike']:.5f}",
                        f"{fixed['mae_pp'] - raw['mae_pp']:+.3f} pp",
                        adj,
                        f"{m['gjr']['qlike']:.5f}",
                    ]
                )
    assert list(_table(HOME, "Test horizon")) == home
    assert list(_table(SCALE, "Sample | Days | D |")) == rows
    assert list(_table(SCALE, "Sample | Days | Volatility")) == errors
    assert list(_table(SCALE, "Sample | Days | Model")) == choices
    assert list(_table(SCALE, "Sample | Days | Raw HAR")) == gaps


@pytest.mark.parametrize("file", [HOME, STUDY, SCALE, PRIMARY / "protocol.md", FOLLOWUP / "design.md"])
def test_local_research_links_and_sections_exist(file):
    for link in re.findall(r"\]\(([^()]+)\)", file.read_text(encoding="utf-8")):
        if link.startswith(("https://", "http://")):
            continue
        path, _, section = link.partition("#")
        target = (file.parent / path).resolve() if path else file
        assert target.is_file() and target.is_relative_to(ROOT), link
        if section:
            headings = re.findall(r"^#+ (.*)$", target.read_text(encoding="utf-8"), flags=re.MULTILINE)
            slugs = [re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-") for h in headings]
            assert section in slugs, link


def test_download_contains_only_the_two_published_files():
    import zipfile

    docs = ROOT / "docs"
    with zipfile.ZipFile(docs / "VolatilityLab-Study.zip") as bundle:
        expected = ["VolatilityLab-Study.html", "VolatilityLab-Study.pdf"]
        assert bundle.namelist() == expected
        for name in expected:
            assert bundle.read(name) == (docs / f"industry-study{Path(name).suffix}").read_bytes()
