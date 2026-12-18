"""Explicit, read-only market data access for nowcasts. No scheduled jobs and no trading credentials."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from urllib.parse import urlencode

import numpy as np
import pandas as pd

from . import ASSETS, PLAN, ROOT
from .features import HOUR, MINUTE
from .record import HISTORY_HOURS, append, issue, load, pending, settle
from .sources import COLUMNS, MARKET, load_bars, read_small, validate_bars

ARCHIVE_END = pd.Timestamp(PLAN["last_exclusive"], tz="UTC")


def now() -> pd.Timestamp:
    """Gate both issuance and settlement on a fresh exchange clock and a local sanity check."""
    ts = pd.Timestamp(json.loads(read_small(MARKET + "time"))["serverTime"], unit="ms", tz="UTC")
    if pd.isna(ts) or abs((pd.Timestamp.now(tz="UTC") - ts).total_seconds()) > 20:
        raise ValueError("exchange and local clock differ by over 20 seconds")
    return ts


def revision() -> str:
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    if git(
        "status",
        "--porcelain",
        "--",
        "src",
        "research/intraday/design.json",
        "scripts/forward.py",
        "requirements-lock.txt",
    ):
        raise ValueError("commit the estimator and data reader before recording a public forecast")
    return git("rev-parse", "HEAD")


def public_bars(symbol: str, start: pd.Timestamp, end: pd.Timestamp, cache: Path) -> pd.DataFrame:
    """Page closed [start,end) intervals. Reject silent truncation and never download an open bar."""
    if (
        symbol not in ASSETS
        or start >= end
        or any(str(t.tz) != "UTC" or t.floor("min") != t for t in (start, end))
    ):
        raise ValueError("invalid public data range")
    folder = cache / "rest"
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    t = start
    while t < end:
        stop = min(t + 960 * MINUTE, end)
        left = t.value // 1_000_000
        right = stop.value // 1_000_000
        file = folder / f"{symbol}-{left}-{right}.json"
        fresh = not file.exists()
        if fresh:
            params = urlencode(
                {"symbol": symbol, "interval": "1m", "startTime": left, "endTime": right - 1, "limit": 1000}
            )
            raw = read_small(MARKET + "klines?" + params)
        else:
            raw = file.read_bytes()
            if hashlib.sha256(raw).hexdigest() != file.with_suffix(".sha256").read_text().strip():
                raise ValueError("REST cache digest mismatch")
        frame = validate_bars(pd.DataFrame(json.loads(raw), columns=COLUMNS), 1)
        if not frame.index.equals(pd.date_range(t, stop, freq="min", inclusive="left")):
            raise ValueError(f"missing or out-of-window REST bar for {symbol} starting at {t}")
        if fresh:
            with file.with_suffix(".sha256").open("x") as f:
                f.write(hashlib.sha256(raw).hexdigest() + "\n")
            with file.open("xb") as f:
                f.write(raw)
        out.append(frame)
        t = stop
    return pd.concat(out, verify_integrity=True)


def snapshot(T: pd.Timestamp, cache: Path) -> dict[str, pd.DataFrame]:
    """Only the training prefix is reusable. Every REST request has an explicit upper bound."""
    begin = T - HISTORY_HOURS * HOUR - MINUTE
    answer = {}
    for name in ASSETS:
        pieces = []
        if begin < ARCHIVE_END:
            pieces.append(load_bars(name, cache, since=begin).loc[begin : T - MINUTE])
        if T > ARCHIVE_END:
            pieces.append(public_bars(name, max(begin, ARCHIVE_END), T, cache))
        answer[name] = pd.concat(pieces, verify_integrity=True)
    return answer


def publish(folder: Path, cache: Path) -> dict:
    """Issue a complete panel only in the hour before its target starts."""
    stamp = now()
    T = stamp.floor("h")
    if not T + MINUTE <= stamp < T + 55 * MINUTE:
        raise ValueError("issue between minutes 1 and 55 UTC to leave time for publication")
    if any(e["type"] == "issue" and e["body"]["cutoff"] == T.isoformat() for e in load(folder)):
        raise ValueError("already issued for this cutoff")
    commit = revision()
    body = issue(T, snapshot(T, cache), commit)
    if revision() != commit:
        raise ValueError("research revision changed while fitting")
    recorded = now()
    if recorded >= T + 55 * MINUTE or recorded < stamp:
        raise ValueError("no time left to publish safely")
    return append(folder, "issue", body, recorded)


def observe(event: dict, h: int, cache: Path) -> dict:
    start = pd.Timestamp(event["body"]["start"])
    prices = {s: public_bars(s, start - MINUTE, start + h * HOUR, cache).close for s in ASSETS}
    return settle(event, h, prices)


def update(folder: Path, cache: Path) -> int:
    """Score every outstanding mature batch at most once. Missing observations do not become zeros."""
    queue = pending(load(folder), now())
    for ev, h in queue:
        outcome = observe(ev, h, cache)
        append(folder, "score", outcome, now())
    return len(queue)


def reproduce(events: list[dict], cache: Path) -> None:
    """Refetch historical input windows and compare to the published hashes and model output."""
    previous = {}
    for ev in events:
        body = ev["body"]
        if ev["type"] == "issue":
            T = pd.Timestamp(body["cutoff"])
            replay = issue(T, snapshot(T, cache), body["commit"])
            if body["inputs"] != replay["inputs"] or body["study_sha256"] != replay["study_sha256"]:
                raise ValueError("source or protocol differs from the prospective record")
            for a, b in zip(body["forecasts"], replay["forecasts"], strict=True):
                for key in ("horizon", "symbol", "state", "fit"):
                    if a[key] != b[key]:
                        raise ValueError("wrong live clock or shock regime")
                for model, m in a["models"].items():
                    n = b["models"][model]
                    np.testing.assert_allclose(
                        [m["variance"], *m["quantiles"]],
                        [n["variance"], *n["quantiles"]],
                        rtol=1e-8,
                        atol=1e-12,
                    )
            previous[ev["hash"]] = ev
        else:
            replay = observe(previous[body["issue"]], body["horizon"], cache)
            for x, y in zip(body["results"], replay["results"], strict=True):
                if x["input_sha256"] != y["input_sha256"] or not np.isclose(
                    x["variance"], y["variance"], rtol=1e-10, atol=1e-12
                ):
                    raise ValueError("prospective outcome changed")
