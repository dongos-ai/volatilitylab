"""Point-in-time intraday research. No orders, account access or background jobs."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "research" / "intraday"
PLAN = json.loads((STUDY / "design.json").read_bytes())
ASSETS = tuple(PLAN["assets"])
MODELS = tuple(PLAN["models"])
HORIZONS = tuple(PLAN["horizons"])
ANNUAL = PLAN["annual_hours"]
FLOOR = PLAN["variance_floor"]


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def encode(data) -> bytes:
    return (json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n").encode()
