"""Helpers that turn pipeline objects into typed API tables and JSON-safe values.

Values are passed through unchanged (no rounding, no unit conversion, no "%" strings): floats
stay full precision, non-finite floats and missing values become ``None``, timestamps become ISO
dates. How a column is displayed is described by its :class:`~src.api.models.Column`.
"""

from __future__ import annotations

import datetime as _dt
import math
import numbers
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from src.api.models import Column, Table

Row = dict[str, Any]


def iso_date(value: Any) -> str | None:
    """``YYYY-MM-DD`` of a timestamp / date / ISO string; ``None`` when missing."""
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text or text.lower() in {"nat", "nan", "none", "n/a"}:
            return None
        try:
            return pd.Timestamp(text).strftime("%Y-%m-%d")
        except (ValueError, TypeError):
            return text
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    try:
        return pd.Timestamp(value).strftime("%Y-%m-%d")
    except (ValueError, TypeError):
        return str(value)


def num(value: Any) -> float | None:
    """``float(value)`` if finite, else ``None`` (bools and strings are not numbers here)."""
    if value is None or isinstance(value, (bool, np.bool_, str)):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def integer(value: Any) -> int | None:
    x = num(value)
    return None if x is None else int(round(x))


def cell(value: Any) -> str | bool | int | float | None:
    """A JSON-safe table cell: python scalars, ISO dates for timestamps, ``None`` for missing."""
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, str):
        return value
    if isinstance(value, (pd.Timestamp, _dt.datetime, _dt.date, np.datetime64)):
        return iso_date(value)
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        out = float(value)
        return out if math.isfinite(out) else None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return str(value)


def jsonable(obj: Any) -> Any:
    """Recursively convert mappings / sequences of pipeline values into JSON-safe values."""
    if isinstance(obj, Mapping):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, (pd.Series, pd.Index, np.ndarray)):
        return [jsonable(v) for v in list(obj)]
    return cell(obj)


def col(key: str, label: str, kind: str = "text", digits: int | None = None, signed: bool = False,
        better: str | None = None, help: str | None = None) -> Column:  # noqa: A002 - mirrors the contract
    return Column(key=key, label=label, kind=kind, digits=digits, signed=signed, better=better, help=help)


def make_table(table_id: str, columns: Sequence[Column], rows: Iterable[Mapping[str, Any]], title: str | None = None,
               caption: str | None = None, notes: Mapping[str, str] | None = None,
               provenance: str | None = None) -> Table:
    """A :class:`Table` whose cells are sanitised with :func:`cell` (extra row keys are kept)."""
    clean_rows = [{str(k): cell(v) for k, v in row.items()} for row in rows]
    return Table(id=table_id, title=title, caption=caption, columns=list(columns), rows=clean_rows,
                 notes=dict(notes) if notes else None, provenance=provenance)


def frame_rows(frame: pd.DataFrame | None, keys: Sequence[str] | None = None, index_name: str | None = None) -> list[Row]:
    """Rows of ``frame`` as dicts (``keys`` limits the columns; ``index_name`` adds the index)."""
    if frame is None or len(frame) == 0:
        return []
    out: list[Row] = []
    cols = [c for c in (keys or list(frame.columns)) if c in frame.columns]
    for idx, row in frame.iterrows():
        rec: Row = {}
        if index_name is not None:
            rec[index_name] = idx
        for c in cols:
            rec[str(c)] = row[c]
        out.append(rec)
    return out


def note_key(row_index: int, column_key: str) -> str:
    """Key of :attr:`Table.notes` for the cell ``rows[row_index][column_key]``: ``"<row>.<column>"``."""
    return f"{int(row_index)}.{column_key}"


__all__ = ["cell", "col", "frame_rows", "integer", "iso_date", "jsonable", "make_table", "note_key", "num"]
