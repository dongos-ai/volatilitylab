"""Append-only forecast and outcome records. A trusted external head is needed to detect truncation."""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import re
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import ANNUAL, ASSETS, FLOOR, HORIZONS, MODELS, ROOT, STUDY, digest, encode
from .features import HOUR, MINUTE, clock
from .walk import LAG, QUANTILES, build_table, last_refit, scores, warmup

GENESIS = "0" * 64
HISTORY_HOURS = 270 * 24


def _require(condition: bool, reason: str = "invalid record") -> None:
    if not condition:
        raise ValueError(reason)


def _shape(obj, fields):
    _require(isinstance(obj, dict) and set(obj) == set(fields), "unexpected record fields")


def _stamp(value: str) -> pd.Timestamp:
    _require(isinstance(value, str) and value.endswith("+00:00"), "need UTC timestamp")
    ts = pd.Timestamp(value)
    _require(ts.isoformat() == value, "noncanonical time")
    return ts


def _positive(x) -> bool:
    return type(x) in (float, int) and 0 < x < 1e100 and math.isfinite(x)


def _sha(value, n: int = 64) -> bool:
    return isinstance(value, str) and re.fullmatch(f"[0-9a-f]{{{n}}}", value) is not None


def _validate_issue(body: dict, stamp: pd.Timestamp) -> None:
    _shape(
        body, ("cutoff", "start", "study_sha256", "code_sha256", "commit", "versions", "inputs", "forecasts")
    )
    T, S = _stamp(body["cutoff"]), _stamp(body["start"])
    _require(
        T.floor("h") == T and S == T + LAG * HOUR and T + MINUTE <= stamp < S,
        "issue outside prospective window",
    )
    _require(_sha(body["commit"], 40) and _sha(body["study_sha256"]) and _sha(body["code_sha256"]))
    _shape(body["versions"], ("python", "numpy", "pandas"))
    _require(
        all(isinstance(v, str) and re.fullmatch(r"[0-9.]+[a-z0-9.+-]*", v) for v in body["versions"].values())
    )
    _shape(body["inputs"], ASSETS)
    _require(all(_sha(v) for v in body["inputs"].values()))
    expected = [(asset, h) for asset in ASSETS for h in HORIZONS]
    forecasts = body["forecasts"]
    _require(isinstance(forecasts, list) and len(forecasts) == len(expected), "incomplete forecast panel")
    for row, (asset, h) in zip(forecasts, expected, strict=True):
        _shape(row, ("symbol", "horizon", "state", "fit", "models"))
        _require(row["symbol"] == asset and type(row["horizon"]) is int and row["horizon"] == h)
        _require(row["state"] in ("ordinary", "high") and _stamp(row["fit"]) == last_refit(T))
        _shape(row["models"], MODELS)
        for m in row["models"].values():
            _shape(m, ("variance", "quantiles"))
            q = m["quantiles"]
            _require(
                _positive(m["variance"])
                and isinstance(q, list)
                and len(q) == len(QUANTILES)
                and all(_positive(x) for x in q)
                and q == sorted(q),
                "invalid prediction",
            )


def inputs_hash(frame: pd.DataFrame) -> str:
    """Hash UTC Unix microseconds and only fields used in the estimator, always little endian."""
    h = hashlib.sha256()
    h.update(frame.index.as_unit("us").asi8.astype("<i8").tobytes())
    h.update(frame[["close", "quote", "buy"]].to_numpy(dtype="<f8").tobytes())
    return h.hexdigest()


def code_hash() -> str:
    names = (
        "src/intraday/__init__.py",
        "src/intraday/sources.py",
        "src/intraday/features.py",
        "src/intraday/walk.py",
        "src/intraday/record.py",
        "src/intraday/live.py",
        "src/models/variance.py",
        "research/intraday/design.json",
    )
    return hashlib.sha256(encode({n: digest(ROOT / n) for n in names})).hexdigest()


def issue(cutoff: pd.Timestamp, bars: dict[str, pd.DataFrame], commit: str) -> dict:
    """Fit directly on complete past hours. No future or partial window may be supplied."""
    T = cutoff
    S = T + LAG * HOUR
    begin = T - HISTORY_HOURS * HOUR
    rows = []
    hashes = {}
    for asset in ASSETS:
        frame = bars[asset]
        _require(
            frame.index[0] == begin - MINUTE and frame.index[-1] == T - MINUTE,
            "incorrect live snapshot bounds",
        )
        hashes[asset] = inputs_hash(frame)
        table = clock(frame, start=begin, end=T)
        for h in HORIZONS:
            p, _ = build_table(table, h, warmup(S))
            cur = p.loc[T]
            rows.append(
                {
                    "symbol": asset,
                    "horizon": h,
                    "fit": cur["fit"].isoformat(),
                    "state": cur["state"],
                    "models": {
                        k: {
                            "variance": float(cur[k]),
                            "quantiles": [float(cur[k + "_" + q]) for q in QUANTILES],
                        }
                        for k in MODELS
                    },
                }
            )
    return {
        "cutoff": T.isoformat(),
        "start": S.isoformat(),
        "forecasts": rows,
        "study_sha256": digest(STUDY / "design.json"),
        "inputs": hashes,
        "code_sha256": code_hash(),
        "commit": commit,
        "versions": {"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__},
    }


def _losses(row: dict, y: float) -> dict:
    return {k: float(scores(y, model["variance"])) for k, model in row["models"].items()}


def settle(event: dict, h: int, prices: dict[str, pd.Series]) -> dict:
    """An outcome file never replaces the corresponding forecast."""
    _require(h in HORIZONS)
    S = _stamp(event["body"]["start"])
    idx = pd.date_range(S - MINUTE, periods=60 * h + 1, freq="min")
    outcomes = []
    for row in event["body"]["forecasts"]:
        if row["horizon"] != h:
            continue
        a = row["symbol"]
        series = prices[a]
        x = series.to_numpy(dtype=float)
        _require(idx.equals(series.index) and np.isfinite(x).all() and (x > 0).all(), "incomplete outcome")
        r = np.log(x[1:] / x[:-1])
        y = max(FLOOR, float((r @ r) * ANNUAL / h))
        outcomes.append(
            {
                "symbol": a,
                "variance": y,
                "qlike": _losses(row, y),
                "input_sha256": hashlib.sha256(x.astype("<f8").tobytes()).hexdigest(),
            }
        )
    return {"issue": event["hash"], "horizon": h, "end": (S + h * HOUR).isoformat(), "results": outcomes}


def verify_score(event: dict, body: dict) -> None:
    _shape(body, ("issue", "horizon", "end", "results"))
    h = body["horizon"]
    _require(event["hash"] == body["issue"] and type(h) is int and h in HORIZONS)
    _require(_stamp(body["end"]) == _stamp(event["body"]["start"]) + h * HOUR, "incorrect outcome boundary")
    rows = [r for r in event["body"]["forecasts"] if r["horizon"] == h]
    _require(isinstance(body["results"], list) and len(body["results"]) == len(rows))
    for r, item in zip(rows, body["results"], strict=True):
        _shape(item, ("symbol", "variance", "input_sha256", "qlike"))
        y = item["variance"]
        _require(r["symbol"] == item["symbol"] and _sha(item["input_sha256"]) and _positive(y))
        _shape(item["qlike"], MODELS)
        for k, v in _losses(r, y).items():
            saved = item["qlike"][k]
            _require(
                type(saved) in (int, float) and math.isclose(v, saved, abs_tol=1e-13, rel_tol=1e-12),
                "wrong loss",
            )


def checkpoint(events: list[dict]) -> str:
    return events[-1]["hash"] if events else GENESIS


def _check(events: list[dict]) -> None:
    previous = GENESIS
    issued = {}
    starts = set()
    settled = set()
    last = None
    for n, ev in enumerate(events, 1):
        _shape(ev, ("seq", "type", "recorded", "prev", "hash", "body"))
        expected = hashlib.sha256(encode({k: v for k, v in ev.items() if k != "hash"})).hexdigest()
        _require(
            ev["hash"] == expected and type(ev["seq"]) is int and ev["seq"] == n and ev["prev"] == previous,
            "broken forecast chain",
        )
        stamp = _stamp(ev["recorded"])
        _require(last is None or stamp >= last, "record clock reversed")
        last = stamp
        body = ev["body"]
        if ev["type"] == "issue":
            _validate_issue(body, stamp)
            _require(body["start"] not in starts, "duplicate forecast")
            starts.add(body["start"])
            issued[expected] = ev
        elif ev["type"] == "score":
            _shape(body, ("issue", "horizon", "end", "results"))
            _require(_sha(body["issue"]) and body["issue"] in issued, "unknown issue")
            parent = issued[body["issue"]]
            verify_score(parent, body)
            pair = (body["issue"], body["horizon"])
            _require(pair not in settled, "duplicate outcome")
            _require(
                stamp >= _stamp(parent["body"]["start"]) + body["horizon"] * HOUR + MINUTE,
                "premature outcome",
            )
            settled.add(pair)
        else:
            raise ValueError("unknown event")
        previous = expected


def load(folder: Path, *, expected: str | None = None) -> list[dict]:
    events = []
    for i, path in enumerate(sorted(folder.glob("*.json")), 1):
        _require(
            path.name == f"{i:06d}.json" and path.is_file() and not path.is_symlink(), "invalid sequence"
        )
        payload = path.read_bytes()
        ev = json.loads(payload)
        _require(encode(ev) == payload, "noncanonical record")
        events.append(ev)
    _check(events)
    if expected is not None:
        _require(checkpoint(events) == expected, "external checkpoint mismatch")
    return events


def append(folder: Path, kind: str, body: dict, now: pd.Timestamp) -> dict:
    """Create one durable immutable name or fail if another writer reached the same slot."""
    events = load(folder)
    seq = len(events) + 1
    ev = {"seq": seq, "prev": checkpoint(events), "recorded": now.isoformat(), "type": kind, "body": body}
    ev["hash"] = hashlib.sha256(encode(ev)).hexdigest()
    _check([*events, ev])
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=folder, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(encode(ev))
            f.flush()
            os.fsync(f.fileno())
            os.link(tmp, folder / f"{seq:06d}.json")
        finally:
            tmp.unlink(missing_ok=True)
    return ev


def pending(events: list[dict], now: pd.Timestamp) -> list[tuple[dict, int]]:
    done = {(ev["body"]["issue"], ev["body"]["horizon"]) for ev in events if ev["type"] == "score"}
    return [
        (ev, h)
        for ev in events
        if ev["type"] == "issue"
        for h in HORIZONS
        if (ev["hash"], h) not in done and now >= _stamp(ev["body"]["start"]) + h * HOUR + MINUTE
    ]


def summary(events: list[dict]) -> dict:
    _check(events)
    issued = sum(e["type"] == "issue" for e in events) * len(HORIZONS) * len(ASSETS)
    settled = sum(e["type"] == "score" for e in events) * len(ASSETS)
    return {"head": checkpoint(events), "issued": issued, "settled": settled, "pending": issued - settled}
