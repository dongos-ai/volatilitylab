"""Git history and GnuPG are needed only in the dedicated full-clone CI step."""

import json
from types import SimpleNamespace

import pytest

from scripts import verify_signatures as signed


def receipts():
    return json.loads((signed.DIRECTORY / "receipts.json").read_bytes())


def response(data, code=0):
    return SimpleNamespace(stdout=data, returncode=code)


@pytest.mark.parametrize("mutation", ["none", "missing", "bad", "twice", "key", "time", "hash", "class"])
def test_gpg_status_must_bind_the_key_time_and_payload(tmp_path, monkeypatch, mutation):
    sig = receipts()[1]["signature"]
    key = signed.SIGNER if mutation != "key" else "0" * 40
    when = 19 if mutation == "time" else 17
    digest = 2 if mutation == "hash" else 8
    kind = "01" if mutation == "class" else "00"
    status = f"[GNUPG:] VALIDSIG {key} 1970-01-01 {when} 0 4 0 1 {digest} {kind} {key}\n".encode()
    copies = {"missing": 0, "twice": 2}.get(mutation, 1)

    def run(cmd, **kw):
        assert cmd[0] == "gpgv" and cmd[-1] == "-" and kw["input"] == b"exact bytes"
        assert cmd[cmd.index("--keyring") + 1] == tmp_path / "key.gpg"
        assert cmd[-2].read_bytes() == sig.encode()
        return response(status * copies, int(mutation == "bad"))

    monkeypatch.setattr(signed.subprocess, "run", run)
    if mutation == "none":
        signed.verify(tmp_path, sig, b"exact bytes", 17)
    else:
        with pytest.raises(ValueError, match="invalid signature|unexpected signer"):
            signed.verify(tmp_path, sig, b"exact bytes", 17)


def test_signature_armor_rejects_a_second_message(tmp_path):
    with pytest.raises(ValueError, match="single detached signature"):
        signed.verify(tmp_path, receipts()[0]["signature"] * 2, b"", 0)


@pytest.mark.parametrize("change", ["truncated", "reordered", "duplicate", "late", "early", "date"])
def test_receipt_scope_and_chronology(tmp_path, monkeypatch, change):
    rows = receipts()
    if change == "truncated":
        rows.pop()
    elif change == "reordered":
        rows.reverse()
    elif change == "duplicate":
        rows[1] = rows[0]
    elif change == "late":
        rows[0]["committed"] = "2026-12-16T05:23:20Z"
    elif change == "early":
        rows[1]["committed"] = "2026-12-16T05:00:00Z"
    else:
        rows[0]["committed"] = "2026-12-16T05:23:17"
    key = signed.DIRECTORY / "github.asc"
    (tmp_path / "receipts.json").write_text(json.dumps(rows))
    monkeypatch.setattr(signed, "DIRECTORY", tmp_path)
    monkeypatch.setattr(signed.subprocess, "run", lambda *a, **kw: response(b"key"))
    monkeypatch.setattr(signed, "message", lambda *a: b"test")
    monkeypatch.setattr(signed, "verify", lambda *a: None)
    with pytest.raises(ValueError, match="all six|after workflow|before the recorded|UTC timestamp"):
        signed.audit(key)


def test_exact_merge_bytes_and_original_forecast(monkeypatch):
    tree = "a" * 40
    head = "b" * 40
    content = (signed.STUDY / "forward/000001.json").read_bytes()

    def fetch(*args):
        if args[:2] == ("cat-file", "blob"):
            assert args[2] == f"{head}:research/intraday/forward/000001.json"
            return content
        if args[0] == "rev-parse":
            assert args[1] == head + "^{tree}"
            return (tree + "\n").encode()
        assert args == ("cat-file", "commit", signed.BASE)
        return b"author A 100 -0500\ncommitter B 100 -0500\n\nold\n"

    monkeypatch.setattr(signed, "git", fetch)
    assert (
        signed.message(1, head, 200)
        == (
            f"tree {tree}\nparent {signed.BASE}\nparent {head}\n"
            f"author A 200 -0500\ncommitter B 200 -0500\n\nMerge {head} into {signed.BASE}\n"
        ).encode()
    )
    content += b"\n"
    with pytest.raises(ValueError, match="differs from its signed history"):
        signed.message(1, head, 200)


def test_missing_history_cannot_silently_skip_verification(monkeypatch):
    def missing(cmd, **kw):
        assert cmd[:2] == ["git", "--no-replace-objects"] and kw["env"]["GIT_NO_LAZY_FETCH"] == "1"
        return response(b"", 128)

    monkeypatch.setattr(signed.subprocess, "run", missing)
    with pytest.raises(ValueError, match="full Git clone"):
        signed.message(0, signed.SCHEDULE["commit"], 0)
