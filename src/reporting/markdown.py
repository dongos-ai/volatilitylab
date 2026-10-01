"""Small, dependency-free formatting helpers shared by the reporting layer.

``pandas.DataFrame.to_markdown`` needs the optional ``tabulate`` package, which is not a
project dependency, so Markdown tables are built here. All number formatting used by the
reports, the research notes, the overview cards and the CLI summary lives in this module so
that the same quantity is always shown the same way:

* volatility (decimal internally, e.g. ``0.2``) -> ``"20.0%"`` (:func:`fmt_vol`);
* decimal fractions such as returns or coverage -> ``"12.3%"`` (:func:`fmt_pct`);
* values that are already percentages (relative improvements) -> :func:`fmt_pct_value`;
* forecast losses (MAE, RMSE, QLIKE) -> 4 decimals (:func:`fmt_loss`);
* p-values -> 3 decimals, ``"<0.001"`` below that (:func:`fmt_p`).

Missing or non-finite values are rendered as :data:`NA` (``"n/a"``), never as ``"nan"``.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

NA: str = "n/a"
EN_DASH: str = "\u2013"
EM_DASH: str = "\u2014"


# ---------------------------------------------------------------------------------------
# Scalars
# ---------------------------------------------------------------------------------------
def as_float(value: Any) -> float | None:
    """``float(value)`` if it is a finite real number, else ``None`` (bools are rejected)."""
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def is_finite(value: Any) -> bool:
    """True if ``value`` is a finite real number."""
    return as_float(value) is not None


def fmt_vol(value: Any, dp: int = 1) -> str:
    """Annualised decimal volatility -> percentage (``0.1234 -> "12.3%"``)."""
    x = as_float(value)
    return NA if x is None else f"{x * 100:.{dp}f}%"


def fmt_pct(value: Any, dp: int = 1, signed: bool = False) -> str:
    """Decimal fraction -> percentage (``0.0123 -> "1.2%"``, signed: ``"+1.2%"``)."""
    x = as_float(value)
    if x is None:
        return NA
    return f"{x * 100:+.{dp}f}%" if signed else f"{x * 100:.{dp}f}%"


def fmt_pct_value(value: Any, dp: int = 1, signed: bool = False) -> str:
    """A number that is already in percent units (``25.87 -> "25.9%"``)."""
    x = as_float(value)
    if x is None:
        return NA
    return f"{x:+.{dp}f}%" if signed else f"{x:.{dp}f}%"


def fmt_pp(value: Any, dp: int = 1) -> str:
    """Decimal difference -> signed percentage points (``-0.032 -> "-3.2 pp"``)."""
    x = as_float(value)
    return NA if x is None else f"{x * 100:+.{dp}f} pp"


def fmt_loss(value: Any, dp: int = 4) -> str:
    """Forecast loss (MAE / RMSE / QLIKE) with 4 decimals."""
    x = as_float(value)
    return NA if x is None else f"{x:.{dp}f}"


def fmt_p(value: Any) -> str:
    """p-value with 3 decimals; ``"<0.001"`` for smaller values.

    Near the 0.05 verdict threshold, extra decimals are shown until the side of the threshold is
    visible (0.0497 rather than "0.050", which would read as not below 0.05).
    """
    x = as_float(value)
    if x is None:
        return NA
    if x < 0.001:
        return "<0.001"
    dp = 3
    while dp < 6 and round(x, dp) == 0.05 and x != 0.05:
        dp += 1
    return f"{x:.{dp}f}"


def fmt_num(value: Any, dp: int = 2) -> str:
    """Plain number with ``dp`` decimals and thousands separators."""
    x = as_float(value)
    return NA if x is None else f"{x:,.{dp}f}"


def fmt_int(value: Any) -> str:
    """Integer with thousands separators."""
    x = as_float(value)
    return NA if x is None else f"{int(round(x)):,}"


def fmt_date(value: Any) -> str:
    """ISO date (``YYYY-MM-DD``) of a timestamp / date / ISO string; ``"n/a"`` if missing."""
    if value is None:
        return NA
    if isinstance(value, str):
        text = value.strip()
        if not text or text.lower() in {"nat", "nan", "none"}:
            return NA
        try:
            return pd.Timestamp(text).strftime("%Y-%m-%d")
        except (ValueError, TypeError):
            return text
    try:
        if pd.isna(value):
            return NA
    except (TypeError, ValueError):
        pass
    try:
        return pd.Timestamp(value).strftime("%Y-%m-%d")
    except (ValueError, TypeError):
        return str(value)


def fmt_range(start: Any, end: Any) -> str:
    """``"2020-01-02 to 2024-08-15"`` (``"n/a"`` if both are missing)."""
    s, e = fmt_date(start), fmt_date(end)
    if s == NA and e == NA:
        return NA
    return f"{s} to {e}"


# ---------------------------------------------------------------------------------------
# Money in the listing currency
# ---------------------------------------------------------------------------------------
#: Minor-unit codes as Yahoo Finance reports them -> (major ISO code, minor units per major unit,
#: plural name used in sentences, description). Prices of these listings are quoted in the minor
#: unit: 122.70 GBp is 122.70 pence, i.e. 1.227 GBP.
MINOR_CURRENCIES: dict[str, tuple[str, int, str, str]] = {
    "GBp": ("GBP", 100, "pence", "British pence (1/100 of a pound)"),
    "GBX": ("GBP", 100, "pence", "British pence (1/100 of a pound)"),
    "ZAc": ("ZAR", 100, "South African cents", "South African cents (1/100 of a rand)"),
    "ILA": ("ILS", 100, "agorot", "Israeli agorot (1/100 of a shekel)"),
}
#: ISO 4217 currencies whose minor unit is not 1/100 (decimal places used when writing amounts),
#: so server text agrees with the frontend's Intl formatting ("2,920 JPY", "1.250 KWD"). Every
#: other code is written with 2 decimals.
ISO_MINOR_DIGITS: dict[str, int] = {
    "JPY": 0, "KRW": 0, "VND": 0, "CLP": 0, "ISK": 0, "UGX": 0, "PYG": 0, "XOF": 0, "XAF": 0,
    "BHD": 3, "KWD": 3, "OMR": 3, "JOD": 3, "TND": 3, "IQD": 3, "LYD": 3,
}
DEFAULT_MONEY_DIGITS = 2
SIMULATED_PRICE_UNITS = "simulated price units"
CURRENCY_NOT_REPORTED = "currency not reported"
UNKNOWN_CURRENCY_UNITS = "unknown currency units"


def currency_label(currency: str | None, synthetic: bool = False) -> str:
    """Reader-facing name of a listing currency.

    ``"USD"``, ``"GBp (British pence, 1/100 of a pound)"``, ``"simulated price units"`` for
    synthetic data and ``"not reported by the provider"`` when the provider gave no currency.
    The provider's code is never rewritten (``"GBp"`` stays ``"GBp"``).
    """
    if synthetic:
        return SIMULATED_PRICE_UNITS
    code = (currency or "").strip()
    if not code:
        return "not reported by the provider"
    minor = MINOR_CURRENCIES.get(code)
    return f"{code} ({minor[3].replace(' (', ', ').rstrip(')')})" if minor else code


def money_digits(currency: str | None, synthetic: bool = False) -> int:
    """Decimal places for amounts in ``currency``: :data:`ISO_MINOR_DIGITS` (0 for JPY, 3 for KWD),
    else 2 (also for synthetic data, minor units such as GBp and an unknown currency)."""
    if synthetic:
        return DEFAULT_MONEY_DIGITS
    return ISO_MINOR_DIGITS.get((currency or "").strip(), DEFAULT_MONEY_DIGITS)


def fmt_money(value: Any, currency: str | None, synthetic: bool = False, dp: int | None = None,
              short: bool = False) -> str:
    """An amount in the listing currency, for text.

    * ``"USD"`` -> ``"$1,234.56"`` (the only currency written with a symbol);
    * minor units -> ``"122.70 pence"`` (``short``: ``"122.70p"`` for pence, else ``"122.70 ZAc"``);
    * any other code -> ``"1,234.56 EUR"`` (the provider's code after the number), with the
      currency's own decimal places (:func:`money_digits`): ``"2,920 JPY"``, ``"1.250 KWD"``;
    * synthetic data -> ``"1,234.56 in simulated price units"`` (``short``: the number alone);
    * no reported currency -> ``"1,234.56 in unknown currency units"`` (``short``: the number alone).

    ``dp`` overrides the decimal places. Missing values give :data:`NA`. The value is formatted as
    given (callers pass ``abs`` for "±" amounts).
    """
    x = as_float(value)
    if x is None:
        return NA
    digits = money_digits(currency, synthetic) if dp is None else int(dp)
    number = f"{x:,.{digits}f}"
    if synthetic:
        return number if short else f"{number} in {SIMULATED_PRICE_UNITS}"
    code = (currency or "").strip()
    if not code:
        return number if short else f"{number} in {UNKNOWN_CURRENCY_UNITS}"
    if code == "USD":
        return f"-${number[1:]}" if number.startswith("-") else f"${number}"
    minor = MINOR_CURRENCIES.get(code)
    if minor is not None:
        if short:
            return f"{number}p" if minor[2] == "pence" else f"{number} {code}"
        return f"{number} {minor[2]}"
    return f"{number} {code}"


def describe_change(improvement_pct: Any, noun: str = "") -> str:
    """Relative-improvement wording for a loss: positive = lower (better).

    ``describe_change(25.9) -> "25.9% lower"``, ``describe_change(-12.0) -> "12.0% higher"``.
    """
    x = as_float(improvement_pct)
    suffix = f" {noun}" if noun else ""
    if x is None:
        return f"not comparable{suffix}".strip()
    if x > 0:
        return f"{abs(x):.1f}% lower{suffix}"
    if x < 0:
        return f"{abs(x):.1f}% higher{suffix}"
    return f"equal{suffix}"


# ---------------------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------------------
def md_escape(value: Any) -> str:
    """Make a value safe inside a Markdown table cell (pipes escaped, newlines removed)."""
    text = "" if value is None else str(value)
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\r", " ").replace("\n", " ").strip()


_NUMERIC_CELL = re.compile(r"^[<>]?[+\-−]?\$?[\d,]*\.?\d+(\s?(%|x|pp|bps))?$")


def _looks_numeric(cell: str) -> bool:
    return cell == NA or bool(_NUMERIC_CELL.match(cell.strip()))


def md_table(headers: Sequence[Any], rows: Iterable[Sequence[Any]], align: Sequence[str] | None = None) -> str:
    """GitHub-flavoured Markdown table.

    ``align`` holds one of ``"l"``, ``"r"``, ``"c"`` per column. By default the first column is
    left-aligned and every other column is right-aligned if all its cells look numeric
    (numbers, percentages, currency, ``n/a``), else left-aligned. Every row must have
    ``len(headers)`` cells.
    """
    head = [md_escape(h) for h in headers]
    n = len(head)
    if n == 0:
        raise ValueError("a table needs at least one column")
    body: list[list[str]] = []
    for row in rows:
        cells = [md_escape(c) for c in row]
        if len(cells) != n:
            raise ValueError(f"row has {len(cells)} cells, expected {n}: {cells}")
        body.append(cells)
    if align is None:
        align = ["l"] + ["r" if all(_looks_numeric(r[j]) for r in body if r[j]) else "l" for j in range(1, n)]
    if len(align) != n:
        raise ValueError(f"align has {len(align)} entries for {n} columns")
    marks = {"l": ":---", "r": "---:", "c": ":---:"}
    lines = ["| " + " | ".join(head) + " |",
             "| " + " | ".join(marks.get(a, "---") for a in align) + " |"]
    lines += ["| " + " | ".join(cells) + " |" for cells in body]
    return "\n".join(lines)


def frame_to_markdown(
    frame: pd.DataFrame,
    columns: Sequence[str] | None = None,
    formatters: Mapping[str, Callable[[Any], str]] | None = None,
    headers: Mapping[str, str] | None = None,
    index: bool = True,
    index_label: str | None = None,
    index_formatter: Callable[[Any], str] | None = None,
) -> str:
    """Render ``frame`` as a Markdown table with per-column formatters.

    Columns without a formatter are shown with :func:`default_cell`. ``headers`` renames
    columns for display only.
    """
    cols = list(columns) if columns is not None else [str(c) for c in frame.columns]
    formatters = dict(formatters or {})
    headers = dict(headers or {})
    head = ([index_label or (frame.index.name or "")] if index else []) + [headers.get(c, c) for c in cols]
    rows = []
    for idx, rec in zip(frame.index, frame.to_dict(orient="records")):
        cells: list[str] = []
        if index:
            cells.append(index_formatter(idx) if index_formatter else default_cell(idx))
        for c in cols:
            fn = formatters.get(c, default_cell)
            cells.append(fn(rec.get(c)))
        rows.append(cells)
    return md_table(head, rows)


def default_cell(value: Any) -> str:
    """Generic cell text: 4 decimals for floats, ISO dates for timestamps, ``n/a`` for missing."""
    if value is None:
        return NA
    if isinstance(value, (bool, np.bool_)):
        return "yes" if bool(value) else "no"
    if isinstance(value, (int, np.integer)):
        return f"{int(value):,}"
    if isinstance(value, (float, np.floating)):
        x = as_float(value)
        return NA if x is None else f"{x:.4f}"
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        return fmt_date(value)
    try:
        if pd.isna(value):
            return NA
    except (TypeError, ValueError):
        pass
    return str(value)


def bullet_list(items: Iterable[Any]) -> str:
    """Markdown bullet list (one ``- item`` per line); empty string for no items."""
    return "\n".join(f"- {str(item).strip()}" for item in items if str(item).strip())


__all__ = [
    "CURRENCY_NOT_REPORTED",
    "EM_DASH",
    "EN_DASH",
    "DEFAULT_MONEY_DIGITS",
    "ISO_MINOR_DIGITS",
    "MINOR_CURRENCIES",
    "NA",
    "SIMULATED_PRICE_UNITS",
    "UNKNOWN_CURRENCY_UNITS",
    "as_float",
    "bullet_list",
    "currency_label",
    "default_cell",
    "describe_change",
    "fmt_date",
    "fmt_int",
    "fmt_loss",
    "fmt_money",
    "money_digits",
    "fmt_num",
    "fmt_p",
    "fmt_pct",
    "fmt_pct_value",
    "fmt_pp",
    "fmt_range",
    "fmt_vol",
    "frame_to_markdown",
    "is_finite",
    "md_escape",
    "md_table",
]
