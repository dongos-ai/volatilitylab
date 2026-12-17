"""Reproduce the strict source failures before the separate four-minute sensitivity."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import digest
from .replication_sources import Cohort, _validate_removed, unpack
from .sources import COLUMNS, validate_bars
from .verify import require

# Exact start, reported inclusive end and following start, in UTC milliseconds.
OVERRUNS = {
    "LINKUSDT-1m-2021-04.zip": (1619323200000, 1619323260132, 1619340300000),
    "TRXUSDT-1m-2021-04.zip": (1619323200000, 1619323262102, 1619340300000),
    "TRXUSDT-1m-2021-12.zip": (1640321940000, 1640322001217, 1640322000000),
}


def affected(payload: bytes, name: str) -> pd.DataFrame:
    """Return the unfiltered monthly rows only after reproducing the planned stop."""
    require(name in OVERRUNS, "unknown clock exception")
    try:
        unpack(payload, name)
    except ValueError as exc:
        if str(exc) != "invalid bar boundaries or non-monotonic archive":
            raise
    else:
        raise ValueError("expected the strict clock check to fail")

    # The strict reader has already checked ZIP inventory, ordered UTC starts,
    # millisecond units, the calendar month and any abbreviated records.
    with zipfile.ZipFile(io.BytesIO(payload)) as z, z.open(name[:-4] + ".csv") as stream:
        frame = pd.read_csv(stream, header=None, names=COLUMNS, float_precision="round_trip")
    late = np.flatnonzero(frame.end >= frame.start + 60_000)
    require(len(late) == 1 and late[0] + 1 < len(frame), "unexpected overrun count")
    i = late[0]
    identity = (frame.start.iat[i], frame.end.iat[i], frame.start.iat[i + 1])
    require(identity == OVERRUNS[name], "changed overrun interval")
    return frame


def exclude(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    start, stop, following = OVERRUNS[name]
    overlap = frame.start.between(start, stop)
    expected = [start, following] if following <= stop else [start]
    require(frame.start[overlap].tolist() == expected, "changed overlap")
    require((frame.end[frame.start == following] == following + 59_999).all(), "next bar duration")
    omit = overlap | (frame.end < frame.start + 59_999)
    _validate_removed(frame.loc[omit])
    return validate_bars(frame.loc[~omit].copy(), 1)


def sensitivity(period: Cohort, symbol: str, cache: Path, pins: dict):
    """Leave the affected minutes empty. No trade or alternative price enters the refit."""
    frames = []
    for name in period.files(symbol):
        path = cache / name
        require(digest(path) == pins[name], "source digest mismatch for " + name)
        payload = path.read_bytes()
        if name in OVERRUNS:
            frames.append(exclude(affected(payload, name), name))
        else:
            frames.append(unpack(payload, name))
    return pd.concat(frames, verify_integrity=True)
