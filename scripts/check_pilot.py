"""Check the fixed prospective trial. Only --online reads public GitHub metadata and uploaded bytes."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from urllib.request import Request, urlopen

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.intraday import STUDY, digest, encode
from src.intraday.record import code_hash, load, summary

REPO = "dongos-ai/volatilitylab"
ISSUER = "818758c064b11ec841c4c2df6cec938d4e07512e"
STARTS = tuple(f"2026-12-16T{h:02}:00:00+00:00" for h in (6, 7, 12, 13, 18, 19))
RECEIPTS = STUDY / "pilot.json"
# The schedule itself links the first issue and its public workflow.
FIRST_ISSUE = {
    "commit": "34933ca6d5b59abc42df8e51352539927c14fc93",
    "created": "2026-12-16T05:21:21Z",
    "run": 49725739565,
    "hash": "8bd2c3255229355c9cdcd6259fa1eefa5d710955b6863fad06ffbf7552ee16f4",
}
SCHEDULE = {
    "run": 49726017678,
    "commit": "99e7f77ddafa576ef03fffae2ba685493c198ecc",
    "created": "2026-12-16T05:23:19Z",
    "sha256": "14a439dda4a7ebc78ae6e5a4bfe7d54a27b7e0593bc4dc907ea0b694a617c227",
}


def require(ok: bool, label: str) -> None:
    if not ok:
        raise ValueError("pilot: " + label)


def retrieve(url: str) -> bytes:
    """No credentials. Endpoints are fixed here, not taken from the evidence."""
    with urlopen(Request(url, headers={"User-Agent": "VolatilityLab public replication"}), timeout=30) as r:
        data = r.read(1 << 20)
        require(len(data) < 1 << 20, "unexpected response size")
        return data


def check_remote(name: str, content: bytes, anchor: dict, runs: dict) -> None:
    run = anchor["run"]
    sha = anchor["commit"]
    if run not in runs:
        raw = retrieve(f"https://api.github.com/repos/{REPO}/actions/runs/{run}")
        runs[run] = json.loads(raw)
    response = runs[run]
    require(
        response["id"] == run
        and response["head_sha"] == sha
        and response["created_at"] == anchor["created"]
        and response["event"] == "pull_request"
        and response["path"] == ".github/workflows/verify.yml"
        and response["head_repository"]["full_name"] == REPO,
        "GitHub metadata mismatch",
    )
    uploaded = retrieve(f"https://raw.githubusercontent.com/{REPO}/{sha}/research/intraday/{name}")
    require(uploaded == content, f"{name} differs from the public commit")


def check(events: list[dict], proof: dict, *, online=False, final=False) -> dict:
    status = summary(events)
    require(set(proof) == {"head", "records"} and proof["head"] == status["head"], "head mismatch")
    records = proof["records"]
    require(isinstance(records, list) and len(records) == len(events) > 0, "missing receipts")
    runs = {}
    schedule = STUDY / "pilot.md"
    require(digest(schedule) == SCHEDULE["sha256"], "schedule digest")
    announced = pd.Timestamp(SCHEDULE["created"])
    require(announced + pd.Timedelta(seconds=1) <= pd.Timestamp(STARTS[0]), "schedule publication")
    if online:
        check_remote(schedule.name, schedule.read_bytes(), SCHEDULE, runs)
    starts = []
    before = []
    issuer = code_hash()
    last = None
    for event, row in zip(events, records, strict=True):
        require(
            set(row) == {"seq", "commit", "run", "created", "hash"}
            and type(row["seq"]) is int
            and row["seq"] == event["seq"]
            and row["hash"] == event["hash"]
            and type(row["run"]) is int
            and row["run"] > 0
            and re.fullmatch("[a-f0-9]{40}", row["commit"]) is not None
            and re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", row["created"]) is not None,
            "receipt fields",
        )
        timestamp = pd.Timestamp(row["created"])
        recorded = pd.Timestamp(event["recorded"])
        require(timestamp >= recorded.floor("s") and (last is None or timestamp >= last), "publication order")
        if last is None:
            require(
                all(row[k] == v for k, v in FIRST_ISSUE.items())
                and event["type"] == "issue"
                and event["body"]["start"] == STARTS[0],
                "first issue differs from the one linked in the schedule",
            )
            require(timestamp + pd.Timedelta(seconds=1) <= announced, "first issue after schedule")
        else:
            require(announced + pd.Timedelta(seconds=1) <= timestamp, "additional record before schedule")
        last = timestamp
        if event["type"] == "issue":
            b = event["body"]
            require(
                b["commit"] == ISSUER
                and b["code_sha256"] == issuer
                and b["study_sha256"] == digest(STUDY / "design.json"),
                "estimator differs from the pilot",
            )
            require(
                b["start"] in STARTS and recorded < pd.Timestamp(b["cutoff"]) + pd.Timedelta(minutes=55),
                "unplanned observation or late fit",
            )
            # A workflow timestamp has one-second precision. Use its *upper* boundary.
            slack = (pd.Timestamp(b["start"]) - timestamp).total_seconds() - 1
            require(slack >= 0, "no pre-outcome publication")
            before.append(int(slack))
            starts.append(b["start"])
        if online:
            check_remote(f"forward/{event['seq']:06d}.json", encode(event), row, runs)
    if final:
        require(status["pending"] == 0, "unsettled forecasts")
        require(tuple(starts) == STARTS, "missing planned start")
    return {
        **status,
        "unissued": [s for s in STARTS if s not in starts],
        "publication_lead_seconds_at_least": before,
        "schedule_published_utc": SCHEDULE["created"],
        "public_files_checked": (len(records) + 1) if online else 0,
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--online", action="store_true", help="fetch workflow timestamps and event bytes from GitHub"
    )
    p.add_argument("--final", action="store_true", help="require all six scheduled starts and every outcome")
    p.add_argument("--receipts", type=Path, default=RECEIPTS)
    args = p.parse_args(argv)
    raw = args.receipts.read_bytes()
    proof = json.loads(raw)
    require(raw == encode(proof), "noncanonical receipts")
    report = check(load(STUDY / "forward"), proof, online=args.online, final=args.final)
    print(json.dumps(report, indent=2))
    if not args.online:
        print("Checked local consistency only. Add --online to verify independent timestamps and files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
