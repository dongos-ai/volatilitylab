"""The product name people see is VolatilityLab (API metadata, page titles, CLI, docs, favicon).

Internal identifiers keep the original ``aqrt`` prefix on purpose (``AQRT_*`` settings, the
``aqrt_dark`` Plotly template, the ``aqrt-web`` package, storage keys): renaming them would only
invalidate caches and saved preferences, so these tests also pin that they did not change.
"""

from __future__ import annotations

import importlib.util
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api import forms
from src.api.__main__ import parse_args
from src.api.app import NOT_BUILT_HTML, create_app
from src.settings import Settings
from src.visualization.theme import TEMPLATE_NAME

ROOT = Path(__file__).resolve().parent.parent
NAME = "VolatilityLab"
OLD_NAME = re.compile(r"AI Quant|Quant Research Terminal", re.IGNORECASE)
TAGLINE = ("Reproducible volatility forecasts and risk experiments across crypto spot markets, "
           "US industries, stocks and ETFs.")
#: Private notes that are git-ignored (never published) and keep their original wording.
PRIVATE = {ROOT / "docs" / "ui-redesign-prompt.md"}


def _client(tmp_path: Path) -> TestClient:
    settings = Settings(cache_dir=tmp_path / "cache", artifact_dir=tmp_path / "artifacts", default_mode="market")
    return TestClient(create_app(settings, dist_dir=tmp_path / "missing"))


def test_api_reports_the_product_name(tmp_path: Path) -> None:
    assert forms.APP_NAME == NAME
    c = _client(tmp_path)
    assert c.get("/api/meta").json()["app"]["name"] == NAME
    info = c.get("/openapi.json").json()["info"]
    assert info["title"] == f"{NAME} API"
    assert info["description"].startswith(f"JSON API of {NAME}. Research and education only; not investment advice.")
    assert "<title>VolatilityLab</title>" in NOT_BUILT_HTML and "Not investment advice" in NOT_BUILT_HTML


def test_command_line_banners(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        parse_args(["--help"])
    assert f"Serve {NAME} (API + built frontend)." in capsys.readouterr().out
    spec = importlib.util.spec_from_file_location("run_research_branding", ROOT / "scripts" / "run_research.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    description = module.build_parser().description
    assert description.startswith(f"Run the {NAME} volatility-forecasting protocol") and "no trading" in description


def test_readme_title_tagline_and_working_demo() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    lines = readme.splitlines()
    assert lines[0] == f"# {NAME}"
    assert lines[2] == f"**{TAGLINE}**"
    assert TAGLINE in (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    assert "docs/intraday-study.png" in readme and "python -I scripts/verify_intraday.py" in readme
    assert "python -m src.api" in readme and "Synthetic demo data (offline)" in readme
    for asset in ("docs/volatility-landscape.png", "docs/synthetic-report.md"):
        assert f"({asset})" in readme
        assert (ROOT / asset).is_file()
    assert "**Research and education only. Not investment advice.**" in readme


def test_favicon_is_an_original_token_coloured_mark() -> None:
    svg_path = ROOT / "web" / "public" / "favicon.svg"
    root = ET.fromstring(svg_path.read_text(encoding="utf-8"))
    assert root.tag == "{http://www.w3.org/2000/svg}svg" and root.get("viewBox") == "0 0 32 32"
    tokens = json.loads((ROOT / "design" / "tokens.json").read_text(encoding="utf-8"))["color"]
    fills = {el.get(attr).upper() for el in root.iter() for attr in ("fill", "stroke")
             if el.get(attr) not in (None, "none")}
    assert fills == {tokens["bg"].upper(), tokens["teal"].upper()}
    tags = {el.tag.split("}")[-1] for el in root.iter()}
    assert tags <= {"svg", "title", "rect", "polyline"}            # no images, scripts, styles or links
    assert not any(k.endswith("href") for el in root.iter() for k in el.attrib)
    index = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    assert '<link rel="icon" type="image/svg+xml" href="/favicon.svg" />' in index
    assert "<title>VolatilityLab</title>" in index


def test_internal_identifiers_are_unchanged() -> None:
    assert TEMPLATE_NAME == "aqrt_dark"
    assert json.loads((ROOT / "web" / "package.json").read_text(encoding="utf-8"))["name"] == "aqrt-web"
    assert 'DISPLAY_STORAGE_KEY = "aqrt.display.v1"' in (ROOT / "web" / "src" / "lib" / "storage.ts").read_text(
        encoding="utf-8")


def _user_facing_files() -> list[Path]:
    files = [ROOT / "README.md", ROOT / ".env.example", ROOT / "web" / "index.html", ROOT / "web" / "package.json",
             ROOT / "scripts" / "run_research.py",
             # Published with the repository (package metadata, image, default config, design tokens
             # that the frontend bundles into the public JavaScript).
             ROOT / "pyproject.toml", ROOT / "Dockerfile", ROOT / "configs" / "default.yaml",
             ROOT / "design" / "tokens.json", ROOT / "web" / "build" / "tokensPlugin.ts"]
    files += sorted((ROOT / "docs").glob("*.md"))
    for folder, patterns in ((ROOT / "src", ("*.py",)), (ROOT / "web" / "src", ("*.ts", "*.tsx", "*.css", "*.md"))):
        for pattern in patterns:
            files += sorted(folder.rglob(pattern))
    return [f for f in files if f not in PRIVATE]


def test_no_user_facing_file_shows_the_old_name() -> None:
    offenders = [str(f.relative_to(ROOT)) for f in _user_facing_files()
                 if OLD_NAME.search(f.read_text(encoding="utf-8"))]
    assert offenders == []


def test_messages_name_the_product_not_the_terminal() -> None:
    """Error messages and glossary entries say "VolatilityLab never ...", not "the terminal"."""
    terminal = re.compile(r"\b(?:the|this) terminal (?:never|analyses)\b", re.IGNORECASE)
    files = sorted((ROOT / "src").rglob("*.py")) + sorted((ROOT / "docs").glob("*.md"))
    offenders = [str(f.relative_to(ROOT)) for f in files
                 if f not in PRIVATE and terminal.search(f.read_text(encoding="utf-8"))]
    assert offenders == []
    from src.api.glossary import GLOSSARY
    from src.api.jobs import PROVIDER_ADVICE

    assert "VolatilityLab never shows live prices" in GLOSSARY["End-of-day data"]
    assert PROVIDER_ADVICE[-1].endswith("VolatilityLab never switches to synthetic data on its own.")
