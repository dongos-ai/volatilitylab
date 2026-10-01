"""Static scan of every ``src/**/*.py`` file for code patterns that commonly leak the future.

Forbidden anywhere in executable code under ``src/``:

* ``center=True``          -- centred rolling windows use observations after row t;
* ``.bfill(`` / ``backfill`` / ``method="bfill"`` / ``method='bfill'`` -- backward filling
  copies a later observation into an earlier row;
* ``shift(-`` (also ``shift(periods=-``) -- a forward shift moves future values onto row t.
  The single permitted forward shift is the target construction in ``src/features/targets.py``
  (docs/architecture.md §3), and that file must contain exactly one.

Comments and bare string statements (docstrings) are blanked before scanning so that
documentation such as "no backward filling" is not reported; string *arguments* in code
(e.g. ``fillna(method="bfill")``) are still scanned. Matching is whitespace-tolerant. A file
that cannot be tokenised is scanned as raw text (stricter, never weaker).

A hit in a file written by another module owner is a genuine finding: fix the code, do not
weaken this test.
"""

from __future__ import annotations

import io
import re
import tokenize
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
TARGETS_FILE = "src/features/targets.py"

FORBIDDEN: dict[str, re.Pattern[str]] = {
    "center=True": re.compile(r"center\s*=\s*True"),
    ".bfill(": re.compile(r"\.\s*bfill\s*\("),
    "backfill": re.compile(r"backfill", re.IGNORECASE),
    'method="bfill"': re.compile(r'method\s*=\s*"bfill"'),
    "method='bfill'": re.compile(r"method\s*=\s*'bfill'"),
    "shift(-": re.compile(r"shift\s*\(\s*(?:periods\s*=\s*)?-"),
}
ALLOWED: dict[str, set[str]] = {"shift(-": {TARGETS_FILE}}

_SKIP_TOKENS = {tokenize.NL, tokenize.COMMENT, tokenize.INDENT, tokenize.DEDENT, tokenize.ENCODING}


def _split_lines(text: str) -> list[str]:
    """Split on ``"\\n"`` only, exactly like :mod:`tokenize` counts rows.

    ``str.splitlines`` also breaks on form feeds, ``\\x1c``-``\\x1e``, ``\\x85``, U+2028 and
    U+2029. Using it here would shift the rows relative to the tokenizer's (row, col) positions,
    so blanking would hit the wrong lines and could hide a real violation.
    """
    return text.split("\n")


def strip_comments_and_docstrings(source: str) -> str:
    """Return ``source`` with comments and bare string statements replaced by spaces.

    Line structure (every ``"\\n"``) is preserved so that reported line numbers match the file.
    """
    lines = [line + "\n" for line in _split_lines(source)]
    lines[-1] = lines[-1][:-1]
    blank: list[tuple[tuple[int, int], tuple[int, int]]] = []
    statement: list[tokenize.TokenInfo] = []

    def close_statement() -> None:
        significant = [t for t in statement if t.type not in _SKIP_TOKENS]
        if significant and all(t.type == tokenize.STRING for t in significant):
            blank.extend((t.start, t.end) for t in significant)
        statement.clear()

    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        if tok.type == tokenize.COMMENT:
            blank.append((tok.start, tok.end))
        if tok.type in (tokenize.NEWLINE, tokenize.ENDMARKER):
            close_statement()
        elif tok.type not in (tokenize.INDENT, tokenize.DEDENT):
            statement.append(tok)
    close_statement()

    chars = [list(line) for line in lines]
    for (r0, c0), (r1, c1) in blank:
        for row in range(r0, r1 + 1):
            line = chars[row - 1]
            start = c0 if row == r0 else 0
            end = c1 if row == r1 else len(line)
            for i in range(start, min(end, len(line))):
                if line[i] not in "\r\n":
                    line[i] = " "
    return "".join("".join(line) for line in chars)


def scan_source(source: str) -> list[tuple[str, int, str]]:
    """``(pattern_name, line_number, line_text)`` for every forbidden pattern in executable code."""
    try:
        code = strip_comments_and_docstrings(source)
    except (tokenize.TokenError, SyntaxError, IndentationError):
        code = source  # cannot tokenise: scan everything (stricter)
    hits = []
    code_lines, raw_lines = _split_lines(code), _split_lines(source)
    assert len(code_lines) == len(raw_lines), "blanking must preserve the line structure"
    for lineno, (code_line, raw_line) in enumerate(zip(code_lines, raw_lines), start=1):
        for name, pattern in FORBIDDEN.items():
            if pattern.search(code_line):
                hits.append((name, lineno, raw_line.strip()))
    return hits


def _src_files() -> list[Path]:
    return sorted(p for p in SRC_DIR.rglob("*.py") if "__pycache__" not in p.parts)


def _rel(path: Path) -> str:
    return path.relative_to(PROJECT_ROOT).as_posix()


# --------------------------------------------------------------------------------------
# the scanner itself must work (otherwise the repository scan proves nothing)
# --------------------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("snippet", "expected"),
    [
        ("x = s.rolling(5, center=True).mean()\n", "center=True"),
        ("x = s.rolling(5, center = True).mean()\n", "center=True"),
        ("x = s.bfill()\n", ".bfill("),
        ("x = s.bfill(limit=2)\n", ".bfill("),
        ("x = s.fillna(method='backfill')\n", "backfill"),
        ('x = s.fillna(method="bfill")\n', 'method="bfill"'),
        ("x = s.fillna(method='bfill')\n", "method='bfill'"),
        ("x = s.shift(-1)\n", "shift(-"),
        ("x = s.shift( -h)\n", "shift(-"),
        ("x = s.shift(periods=-5)\n", "shift(-"),
        ("def f(s):\n    '''doc'''\n    return s.shift(-1)\n", "shift(-"),
    ],
)
def test_scanner_detects_forbidden_code(snippet: str, expected: str) -> None:
    assert expected in {name for name, _, _ in scan_source(snippet)}


def test_scanner_ignores_comments_and_docstrings_only() -> None:
    snippet = (
        '"""Module doc: never use center=True, .bfill(, backfill or shift(-1)."""\n'
        "def f(s):\n"
        "    '''No method=\"bfill\" and no shift(-h) here.'''\n"
        "    # s.shift(-1) and center=True in a comment\n"
        "    return s.shift(1)  # not s.bfill()\n"
    )
    assert scan_source(snippet) == []


def test_scanner_reports_correct_line_numbers() -> None:
    snippet = '"""doc\nspanning lines"""\n\nimport pandas as pd\ny = x.shift(-2)\n'
    assert scan_source(snippet) == [("shift(-", 5, "y = x.shift(-2)")]


@pytest.mark.parametrize("odd_char", ["\x0c", " ", "\x1c", "\x85"])
def test_scanner_not_fooled_by_non_newline_line_breaks(odd_char: str) -> None:
    # str.splitlines() treats these characters as line breaks but tokenize does not. A scanner
    # mixing the two would blank the wrong rows: here it used to blank line 3 (the real code)
    # and report nothing.
    snippet = f'"""a{odd_char}b"""\n# comment\ny = s.shift(-1)\nz = 1  # x\n'
    assert scan_source(snippet) == [("shift(-", 3, "y = s.shift(-1)")]
    # a page break between definitions (common in Emacs-edited code)
    snippet2 = f'x = 1\n{odd_char}\n# c\ndef f(s):\n    """doc"""\n    return s.shift(-1)\n'
    assert scan_source(snippet2) == [("shift(-", 6, "return s.shift(-1)")]


def test_scanner_handles_crlf_and_missing_final_newline() -> None:
    assert scan_source('"""doc"""\r\ny = s.bfill()') == [(".bfill(", 2, "y = s.bfill()")]
    assert scan_source("y = s.shift(-1)") == [("shift(-", 1, "y = s.shift(-1)")]


# --------------------------------------------------------------------------------------
# repository scan
# --------------------------------------------------------------------------------------

def test_src_tree_is_scanned() -> None:
    files = {_rel(p) for p in _src_files()}
    assert TARGETS_FILE in files
    assert "src/features/engineering.py" in files


def test_no_lookahead_patterns_in_src() -> None:
    violations = []
    for path in _src_files():
        rel = _rel(path)
        for name, lineno, text in scan_source(path.read_text(encoding="utf-8")):
            if rel in ALLOWED.get(name, set()):
                continue
            violations.append(f"{rel}:{lineno}: forbidden '{name}': {text}")
    assert not violations, "Look-ahead-prone code found:\n" + "\n".join(violations)


def test_targets_module_has_exactly_one_forward_shift() -> None:
    source = (PROJECT_ROOT / TARGETS_FILE).read_text(encoding="utf-8")
    hits = scan_source(source)
    forward = [h for h in hits if h[0] == "shift(-"]
    assert len(forward) == 1, forward
    assert "rolling(h, min_periods=h).sum()" in forward[0][2]
    assert [h for h in hits if h[0] != "shift(-"] == []
