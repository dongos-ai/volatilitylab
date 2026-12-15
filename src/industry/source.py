"""Read one pinned French daily archive without redistributing its contents."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd

PROTOCOL = Path(__file__).resolve().parents[2] / "research" / "industry" / "protocol.json"
_ARCHIVE_LIMIT = 8 * 1024 * 1024


@dataclass(frozen=True)
class Primary:
    weighting: str
    model: str
    comparators: tuple[str, ...]
    block: int


@dataclass(frozen=True)
class Study:
    study: str
    source: str
    sha256: str
    members: tuple[str, ...]
    weightings: tuple[str, ...]
    start: str
    test_start: str
    end: str
    horizons: tuple[int, ...]
    train: int
    refit: int
    alpha: float
    models: tuple[str, ...]
    primary: Primary
    sensitivity_blocks: tuple[int, ...]
    bootstrap_draws: int
    seed: int

    @classmethod
    def load(cls) -> Study:
        raw = json.loads(PROTOCOL.read_text(encoding="utf-8"))
        for key in ("members", "weightings", "horizons", "models", "sensitivity_blocks"):
            raw[key] = tuple(raw[key])
        raw["primary"]["comparators"] = tuple(raw["primary"]["comparators"])
        return cls(**{**raw, "primary": Primary(**raw["primary"])})

    @property
    def digest(self) -> str:
        canonical = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()


def _read_section(lines: list[str], weighting: str, plan: Study) -> pd.DataFrame:
    label = f"Average {weighting.title()} Weighted Returns -- Daily"
    if lines.count(label) != 1:
        raise ValueError(f"expected one section named {label}")
    start = lines.index(label) + 1
    stop = lines.index("", start) if "" in lines[start:] else len(lines)
    rows = csv.reader(lines[start:stop], strict=True, skipinitialspace=True)
    header = tuple(cell.strip() for cell in next(rows, []))
    if header != ("", *plan.members):
        raise ValueError(f"unexpected industries in {label}")
    dates, values = [], []
    for row in rows:
        if len(row) != len(header):
            raise ValueError(f"wrong number of columns in {label}")
        if len(row[0]) != 8 or not row[0].isdigit():
            raise ValueError(f"invalid date in {label}")
        dates.append(row[0])
        values.append(row[1:])
    index = pd.DatetimeIndex(pd.to_datetime(dates, format="%Y%m%d"), name="date")
    if not index.is_unique or not index.is_monotonic_increasing:
        raise ValueError(f"duplicate or unordered dates in {label}")
    data = pd.DataFrame(values, columns=plan.members, index=index).loc[plan.start : plan.end]
    if (
        data.empty
        or data.index[0] > pd.Timestamp(plan.start) + pd.Timedelta(days=7)
        or data.index[-1] != pd.Timestamp(plan.end)
    ):
        raise ValueError(f"archive does not span the requested dates in {label}")
    data = data.replace("", np.nan).astype(float)
    if (not np.isfinite(data.to_numpy()).all()) or data.isin([-99.99, -999]).any().any():
        raise ValueError(f"missing returns in {label}")
    if (data <= -100).any().any():
        raise ValueError(f"invalid simple return in {label}")
    return data / 100


def parse_archive(raw: bytes, plan: Study) -> dict[str, pd.DataFrame]:
    digest = hashlib.sha256(raw).hexdigest()
    if digest != plan.sha256:
        raise ValueError(f"archive SHA-256 mismatch (got {digest}, expected {plan.sha256})")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        members = z.infolist()
        if (
            len(members) != 1
            or members[0].filename.lower() != "10_industry_portfolios_daily.csv"
            or members[0].file_size > _ARCHIVE_LIMIT
        ):
            raise ValueError("expected the single daily industry CSV")
        lines = [line.strip() for line in z.read(members[0]).decode("latin1").splitlines()]
    result = {key: _read_section(lines, key, plan) for key in plan.weightings}
    first = result[plan.weightings[0]].index
    if any(not frame.index.equals(first) for frame in result.values()):
        raise ValueError("daily tables have different session calendars")
    return result


def load_archive(plan: Study, path: Path, *, download: bool) -> dict[str, pd.DataFrame]:
    """Network use is opt-in. Never replace an existing snapshot on a mismatch."""
    if path.exists():
        if path.stat().st_size > _ARCHIVE_LIMIT:
            raise ValueError("archive exceeds size limit")
        return parse_archive(path.read_bytes(), plan)
    if not download:
        raise FileNotFoundError(f"no archive at {path}. Use --download once or provide --archive.")
    with urlopen(plan.source, timeout=45) as response:
        raw = response.read(_ARCHIVE_LIMIT + 1)
    tables = parse_archive(raw, plan)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(raw)
    return tables


def peer_returns(simple: pd.DataFrame, member: str) -> pd.Series:
    """Leave one industry out *before* averaging. Never reweight around missing rows."""
    peers = simple.drop(columns=[member])
    if peers.empty or not np.isfinite(peers.to_numpy()).all():
        raise ValueError("missing peer returns")
    return np.log1p(peers.mean(axis=1)).rename("peer_return")
