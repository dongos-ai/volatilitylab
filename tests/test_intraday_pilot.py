"""Pilot receipts must bind the public bytes, issuer, workflow and publication time."""

from __future__ import annotations

import copy
import json

import pytest

from scripts import check_pilot as pilot
from scripts import forward
from src.intraday import STUDY, encode
from src.intraday.record import load


@pytest.fixture
def sample():
    # First two real batches. No dependency on future scores or a Git history.
    events = load(STUDY / "forward")[:2]
    rows = [
        {
            "seq": 1,
            "commit": "34933ca6d5b59abc42df8e51352539927c14fc93",
            "run": 49725739565,
            "created": "2026-12-16T05:21:21Z",
            "hash": events[0]["hash"],
        },
        {
            "seq": 2,
            "commit": "045ca95367e024fc791cd8eff379a5fef02cde28",
            "run": 49732998028,
            "created": "2026-12-16T06:13:44Z",
            "hash": events[1]["hash"],
        },
    ]
    return events, {"head": events[-1]["hash"], "records": rows}


@pytest.mark.parametrize("operation", ["issue", "score"])
@pytest.mark.parametrize(
    "argument",
    [
        [],
        ["--ledger", str(pilot.STUDY / "forward")],
        ["--ledger", str(pilot.STUDY / "forward" / ".." / "other")],
    ],
)
def test_write_attempts_in_published_research_tree_fail_before_fetch(operation, argument, monkeypatch):
    monkeypatch.setattr(forward.live, "now", lambda: pytest.fail("unexpected clock request"))
    with pytest.raises(SystemExit) as err:
        forward.main([operation, *argument])
    assert err.value.code == 2


def test_separate_prospective_records_can_still_be_scored(tmp_path, monkeypatch):
    asked = []
    monkeypatch.setattr(forward.live, "update", lambda folder, cache: asked.append(folder) or 0)
    assert forward.main(["score", "--ledger", str(tmp_path)]) == 0
    assert asked == [tmp_path.resolve()]


def test_reproduce_rejects_incompatible_code_or_public_cache_before_fetch(monkeypatch):
    monkeypatch.setattr(forward, "code_hash", lambda: "0" * 64)
    monkeypatch.setattr(forward.live, "reproduce", lambda *args: pytest.fail("unexpected data request"))
    with pytest.raises(SystemExit):
        forward.main(["reproduce", "--cache", str(pilot.STUDY)])
    with pytest.raises(ValueError, match="estimator differs"):
        forward.main(["reproduce"])


def test_check_receipts_offline(sample, monkeypatch):
    monkeypatch.setattr(pilot, "retrieve", lambda _: pytest.fail("network in offline check"))
    report = pilot.check(*sample)
    assert report["unissued"] == list(pilot.STARTS[2:])
    assert report["issued"] == report["pending"] == 16
    assert report["publication_lead_seconds_at_least"] == [2318, 2775]
    assert report["public_files_checked"] == 0
    with pytest.raises(ValueError, match="unsettled"):
        pilot.check(*sample, final=True)


@pytest.mark.parametrize(
    "field", ["head", "count", "hash", "seq", "commit", "run", "clock", "early", "extra", "issuer"]
)
def test_incomplete_or_late_receipt_fails(sample, field, monkeypatch):
    events, proof = sample
    first = proof["records"][0]
    if field == "head":
        proof["head"] = "0" * 64
    if field == "count":
        proof["records"].pop()
    if field == "hash":
        first["hash"] = proof["head"]
    if field == "seq":
        first["seq"] = True
    if field == "commit":
        first["commit"] = "../../other"
    if field == "run":
        first["run"] = True
    if field == "clock":
        first["created"] = "2026-12-16T06:00:00Z"
    if field == "early":
        first["created"] = "2026-12-16T05:20:49Z"
    if field == "extra":
        first["url"] = "invalid"
    if field == "issuer":
        monkeypatch.setattr(pilot, "ISSUER", "a" * 40)
    with pytest.raises(ValueError, match="pilot"):
        pilot.check(events, proof)


@pytest.mark.parametrize(
    "fault",
    [
        "head_sha",
        "id",
        "created_at",
        "path",
        "event",
        "head_repository",
        "bytes",
        "schedule",
        "schedule_time",
        None,
    ],
)
def test_public_metadata_and_raw_filenames_checked(sample, monkeypatch, fault):
    events, proof = sample
    urls = {}
    plan = pilot.SCHEDULE
    plan_time = plan["created"] if fault != "schedule_time" else "2026-12-16T06:00:00Z"
    urls[f"https://api.github.com/repos/{pilot.REPO}/actions/runs/{plan['run']}"] = json.dumps(
        {
            "id": plan["run"],
            "head_sha": plan["commit"],
            "created_at": plan_time,
            "event": "pull_request",
            "path": ".github/workflows/verify.yml",
            "head_repository": {"full_name": pilot.REPO},
        }
    ).encode()
    path = f"https://raw.githubusercontent.com/{pilot.REPO}/{plan['commit']}/research/intraday/pilot.md"
    urls[path] = b"different plan" if fault == "schedule" else (STUDY / "pilot.md").read_bytes()
    for event, row in zip(events, proof["records"], strict=True):
        payload = {
            "id": row["run"],
            "head_sha": row["commit"],
            "created_at": row["created"],
            "event": "pull_request",
            "path": ".github/workflows/verify.yml",
            "head_repository": {"full_name": "dongos-ai/volatilitylab"},
        }
        if fault in payload:
            payload[fault] = {"full_name": "another/repo"} if fault == "head_repository" else "wrong"
        urls[f"https://api.github.com/repos/dongos-ai/volatilitylab/actions/runs/{row['run']}"] = json.dumps(
            payload
        ).encode()
        uploaded = copy.deepcopy(event)
        if fault == "bytes":
            uploaded["seq"] = 15
        urls[
            f"https://raw.githubusercontent.com/dongos-ai/volatilitylab/{row['commit']}/research/intraday/forward/{row['seq']:06d}.json"
        ] = encode(uploaded)
    monkeypatch.setattr(pilot, "retrieve", urls.pop)
    if fault is not None:
        with pytest.raises(ValueError, match="GitHub|public commit"):
            pilot.check(*sample, online=True)
    else:
        assert pilot.check(*sample, online=True)["public_files_checked"] == 3
        assert not urls


@pytest.mark.parametrize("command", ["verify", "reproduce"])
def test_missing_ledger_fails(tmp_path, command):
    with pytest.raises(ValueError, match="empty prospective record"):
        forward.main([command, "--ledger", str(tmp_path / "missing")])


@pytest.mark.parametrize("field,value", [("created", "2026-12-16T06:00:00Z"), ("sha256", "a" * 64)])
def test_check_schedule_offline(sample, monkeypatch, field, value):
    monkeypatch.setitem(pilot.SCHEDULE, field, value)
    with pytest.raises(ValueError, match="schedule"):
        pilot.check(*sample)


@pytest.mark.parametrize(
    "key,other",
    [
        ("commit", "a" * 40),
        ("run", 49725739566),
        ("created", "2026-12-16T05:59:59Z"),
        ("created", "2026-12-16T05:21:22Z"),
    ],
)
def test_schedule_names_the_exact_first_public_batch(sample, key, other):
    events, proof = sample
    proof["records"][0][key] = other
    with pytest.raises(ValueError, match="first issue"):
        pilot.check(events, proof)


def test_publication_of_first_issue_precedes_schedule(sample, monkeypatch):
    monkeypatch.setitem(pilot.SCHEDULE, "created", pilot.FIRST_ISSUE["created"])
    with pytest.raises(ValueError, match="first issue"):
        pilot.check(*sample)


def test_final_rejects_an_incomplete_schedule_even_if_remaining_issues_have_settled(sample, monkeypatch):
    # A clean-looking prefix cannot stand in for the entire declared schedule.
    events, proof = sample
    report = pilot.summary(events)
    monkeypatch.setattr(pilot, "summary", lambda _: {**report, "pending": 0, "settled": report["issued"]})
    with pytest.raises(ValueError, match="missing planned start"):
        pilot.check(events, proof, final=True)
