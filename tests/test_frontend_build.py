"""Frontend checks: TypeScript type check, the frontend unit tests and a production build.

The build goes into a temporary directory (never into ``web/dist``), and the test then checks
the output:

* ``index.html`` and the ``assets/`` directory exist, with at least one JS and one CSS file;
* plotly.js and three.js each live in their own lazily loaded chunk: no chunk holds both, and
  neither is in the entry chunk or in a chunk that ``index.html`` preloads;
* the app works offline: ``index.html`` loads no remote script or stylesheet, no CSS file
  imports or references a remote URL, and no JS chunk except the plotly bundle names a remote
  font, script or stylesheet. The plotly bundle carries inert strings (map-tile and
  map-font servers used only by map traces, which this app never draws, and help links), so
  it is exempt from the JS scan.

Skipped with a clear reason when Node.js/npm are not installed (looked up on ``PATH`` and in
``C:/Program Files/nodejs``) or when ``web/node_modules`` is missing (``npm --prefix web ci``).
Nothing is installed or downloaded: ``npx --no`` refuses to fetch packages.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
WINDOWS_NODE_DIR = Path("C:/Program Files/nodejs")
TIMEOUT_S = 600

pytestmark = pytest.mark.slow

# Library fingerprints that survive minification (string literals of the libraries themselves).
PLOTLY_MARKERS = ("js-plotly-plot", "_fullLayout")  # graph-div class and plotly's layout state
THREE_MARKERS = ("__THREE__",)  # three.js registers its revision under this global key

# A remote font, script or stylesheet: a URL ending in one of these extensions, or a known
# font/CDN host. (XML namespaces such as http://www.w3.org/2000/svg and documentation links in
# library error messages are not resources and do not match.)
REMOTE_RESOURCE = re.compile(
    r"""https?://[^\s"'`()<>]+?\.(?:woff2?|ttf|otf|eot|css|m?js)(?=[?#"'`()\s<>]|$)"""
    r"""|https?://(?:fonts\.googleapis\.com|fonts\.gstatic\.com|use\.typekit\.net|cdn\.jsdelivr\.net"""
    r"""|unpkg\.com|cdnjs\.cloudflare\.com|cdn\.plot\.ly|esm\.sh|cdn\.skypack\.dev)\b""",
    re.IGNORECASE,
)
CSS_REMOTE = re.compile(
    r"""@import\s+(?:url\(\s*)?["']?\s*(?:https?:)?//|url\(\s*["']?\s*(?:https?:)?//""",
    re.IGNORECASE,
)
HTML_REMOTE = re.compile(
    r"""<(?:script|link|img|iframe)\b[^>]*\b(?:src|href)\s*=\s*["']?\s*(?:https?:)?//""",
    re.IGNORECASE,
)
HTML_ENTRY = re.compile(r"""<script\b[^>]*\btype=["']module["'][^>]*\bsrc=["']([^"']+)["']""", re.IGNORECASE)
HTML_PRELOAD = re.compile(r"""<link\b[^>]*\brel=["']modulepreload["'][^>]*\bhref=["']([^"']+)["']""", re.IGNORECASE)


def _find_tool(name: str) -> str | None:
    """Full path of ``npm``/``npx`` (``.cmd`` on Windows) on PATH or in the default Node dir."""
    found = shutil.which(name)
    if found:
        return found
    for candidate in (WINDOWS_NODE_DIR / f"{name}.cmd", WINDOWS_NODE_DIR / name):
        if candidate.is_file():
            return str(candidate)
    return None


@pytest.fixture(scope="module")
def node_env() -> dict[str, str]:
    npm, npx = _find_tool("npm"), _find_tool("npx")
    if npm is None or npx is None:
        pytest.skip("Node.js/npm not found on PATH or in C:/Program Files/nodejs; "
                    "install Node.js 22+ to run the frontend type check, tests and build")
    if not (WEB / "node_modules").is_dir():
        pytest.skip("web/node_modules is missing; run `npm --prefix web ci` first")
    env = dict(os.environ)
    # npm scripts call `node`, `tsc` and `vite`: make sure the Node directory is on PATH.
    env["PATH"] = str(Path(npm).parent) + os.pathsep + env.get("PATH", "")
    env["NO_COLOR"] = "1"
    env["npm_config_update_notifier"] = "false"
    env["npm_config_fund"] = "false"
    env["npm_config_audit"] = "false"
    env["_AQRT_NPM"], env["_AQRT_NPX"] = npm, npx
    return env


def _run(args: list[str], env: dict[str, str], cwd: Path) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(args, cwd=cwd, env=env, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=TIMEOUT_S, check=False)
    assert proc.returncode == 0, (
        f"{' '.join(args[1:])} failed with exit code {proc.returncode}\n"
        f"--- stdout ---\n{proc.stdout[-4000:]}\n--- stderr ---\n{proc.stderr[-4000:]}"
    )
    return proc


@pytest.fixture(scope="module")
def built_dist(node_env: dict[str, str], tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("web_dist")
    _run([node_env["_AQRT_NPX"], "--no", "vite", "build", "--outDir", str(out), "--emptyOutDir"],
         node_env, WEB)
    return out


def test_typecheck(node_env: dict[str, str]) -> None:
    _run([node_env["_AQRT_NPM"], "--prefix", "web", "run", "typecheck"], node_env, ROOT)


def test_frontend_unit_tests(node_env: dict[str, str]) -> None:
    proc = _run([node_env["_AQRT_NPM"], "--prefix", "web", "test"], node_env, ROOT)
    summary = proc.stdout + proc.stderr
    # Node's test runner ends with "ℹ pass N" / "ℹ fail N" (spec reporter) or "# pass N" /
    # "# fail N" (TAP). A run that found no test files would be meaningless, so pass must be > 0.
    failed = re.search(r"^\s*(?:\S+\s+)?fail\s+(\d+)\s*$", summary, re.MULTILINE)
    passed = re.search(r"^\s*(?:\S+\s+)?pass\s+(\d+)\s*$", summary, re.MULTILINE)
    assert failed and int(failed.group(1)) == 0, summary[-2000:]
    assert passed and int(passed.group(1)) > 0, summary[-2000:]


def test_build_output_exists(built_dist: Path) -> None:
    index = built_dist / "index.html"
    assert index.is_file()
    assets = built_dist / "assets"
    assert assets.is_dir()
    assert list(assets.glob("*.js")), "no JS chunks were built"
    assert list(assets.glob("*.css")), "no CSS was built"
    # Fonts are bundled (Fira Sans / Fira Code via @fontsource), not downloaded at runtime.
    assert list(assets.glob("*.woff2")), "no bundled web fonts"
    # Every asset index.html points to was built.
    html = index.read_text(encoding="utf-8")
    for ref in re.findall(r"""(?:src|href)=["'](/assets/[^"']+)["']""", html):
        assert (built_dist / ref.lstrip("/")).is_file(), ref


def test_plotly_and_three_are_separate_lazy_chunks(built_dist: Path) -> None:
    chunks = {p.name: p.read_text(encoding="utf-8", errors="replace")
              for p in (built_dist / "assets").glob("*.js")}
    plotly = {n for n, src in chunks.items() if all(m in src for m in PLOTLY_MARKERS)}
    three = {n for n, src in chunks.items() if all(m in src for m in THREE_MARKERS)}
    assert plotly, "plotly.js was not found in any chunk"
    assert three, "three.js was not found in any chunk"
    assert not plotly & three, f"plotly.js and three.js share a chunk: {sorted(plotly & three)}"

    html = (built_dist / "index.html").read_text(encoding="utf-8")
    eager = {Path(s).name for s in HTML_ENTRY.findall(html) + HTML_PRELOAD.findall(html)}
    assert eager, "index.html has no module entry script"
    assert not eager & plotly, f"plotly.js is loaded eagerly: {sorted(eager & plotly)}"
    assert not eager & three, f"three.js is loaded eagerly: {sorted(eager & three)}"


def test_build_loads_nothing_from_the_network(built_dist: Path) -> None:
    html = (built_dist / "index.html").read_text(encoding="utf-8")
    assert not HTML_REMOTE.search(html), HTML_REMOTE.search(html).group(0)  # type: ignore[union-attr]

    for css in (built_dist / "assets").glob("*.css"):
        text = css.read_text(encoding="utf-8", errors="replace")
        hit = CSS_REMOTE.search(text)
        assert hit is None, f"{css.name}: {text[max(hit.start() - 60, 0):hit.end() + 80]}"  # type: ignore[union-attr]

    for js in (built_dist / "assets").glob("*.js"):
        text = js.read_text(encoding="utf-8", errors="replace")
        if all(m in text for m in PLOTLY_MARKERS):
            continue  # inert map-tile/help URLs inside plotly.js (see the module docstring)
        hits = sorted(set(REMOTE_RESOURCE.findall(text)))
        assert hits == [], f"{js.name} references remote resources: {hits[:10]}"
