"""Verify GitHub's signatures on seven historical PR test merges using a full clone and GnuPG."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.check_pilot import RECEIPTS, SCHEDULE, STUDY, check, load, require

BASE = "1f2390110b750468e524e5b6ef00a666b3aff6a5"
SIGNER = "968479A1AFF927E37D1A566BB5690EEEBB952194"
DIRECTORY = STUDY / "signatures"


def git(*args: str) -> bytes:
    result = subprocess.run(
        ["git", "--no-replace-objects", *args],
        cwd=ROOT,
        capture_output=True,
        check=False,
        env={**os.environ, "GIT_NO_LAZY_FETCH": "1"},
    )
    require(result.returncode == 0, "original objects unavailable, use a full Git clone")
    return result.stdout


def message(seq: int, head: str, timestamp: int) -> bytes:
    """Recover the exact signed tree, parents, metadata and message. Never print the payload."""
    path = "pilot.md" if seq == 0 else f"forward/{seq:06d}.json"
    original = git("cat-file", "blob", f"{head}:research/intraday/{path}")
    require(original == (STUDY / path).read_bytes(), f"{path} differs from its signed history")
    tree = git("rev-parse", f"{head}^{{tree}}").strip().decode("ascii")
    header = git("cat-file", "commit", BASE).split(b"\n\n", 1)[0]
    lines = [f"tree {tree}".encode(), f"parent {BASE}".encode(), f"parent {head}".encode()]
    for role in (b"author ", b"committer "):
        (row,) = [line for line in header.splitlines() if line.startswith(role)]
        identity, _, offset = row.rsplit(b" ", 2)
        # The first test merge used the base offset. All subsequent merges used UTC.
        lines.append(b" ".join((identity, str(timestamp).encode(), offset if seq == 1 else b"+0000")))
    lines.extend([b"", f"Merge {head} into {BASE}".encode(), b""])
    return b"\n".join(lines)


def verify(home: Path, signature: str, payload: bytes, timestamp: int) -> None:
    require(
        re.fullmatch(
            r"-----BEGIN PGP SIGNATURE-----\n\n[A-Za-z0-9+/=\n]+\n-----END PGP SIGNATURE-----\n", signature
        )
        is not None,
        "expected a single detached signature",
    )
    receipt = home / "receipt.asc"
    receipt.write_bytes(signature.encode("ascii"))
    result = subprocess.run(
        ["gpgv", "--homedir", home, "--keyring", home / "key.gpg", "--status-fd", "1", receipt, "-"],
        input=payload,
        capture_output=True,
        check=False,
    )
    valid = [line.split() for line in result.stdout.splitlines() if line.startswith(b"[GNUPG:] VALIDSIG ")]
    require(result.returncode == 0 and len(valid) == 1, "invalid signature")
    # Match the full signing key, the signature creation time, SHA-256 and binary document class.
    status = valid[0]
    require(
        len(status) >= 11
        and status[2] == SIGNER.encode()
        and status[4] == str(timestamp).encode()
        and status[9:11] == [b"8", b"00"],
        "unexpected signer, signature time or type",
    )


def audit(key: Path) -> list[str]:
    events = load(STUDY / "forward")
    proof = json.loads(RECEIPTS.read_bytes())
    require(not check(events, proof)["unissued"], "missing scheduled forecasts")
    anchors = {0: SCHEDULE}
    for ev, row in zip(events, proof["records"], strict=True):
        if ev["type"] == "issue":
            anchors[ev["seq"]] = row
    signatures = json.loads((DIRECTORY / "receipts.json").read_bytes())
    require([r["seq"] for r in signatures] == list(anchors), "expected the schedule and all six issues")
    results = []
    with tempfile.TemporaryDirectory() as folder:
        home = Path(folder).resolve()
        decoded = subprocess.run(
            ["gpg", "--no-options", "--homedir", home, "--batch", "--dearmor"],
            input=sys.stdin.buffer.read() if key == Path("-") else key.read_bytes(),
            capture_output=True,
            check=False,
        )
        require(decoded.returncode == 0 and bool(decoded.stdout), "cannot read public key")
        (home / "key.gpg").write_bytes(decoded.stdout)
        for entry in signatures:
            seq = entry["seq"]
            require(type(seq) is int and set(entry) == {"seq", "committed", "signature"}, "receipt fields")
            anchor = anchors[seq]
            date = entry["committed"]
            require(re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", date) is not None, "UTC timestamp")
            stamp = datetime.fromisoformat(date)
            require(stamp <= datetime.fromisoformat(anchor["created"]), "signature after workflow record")
            if seq:
                recorded = datetime.fromisoformat(events[seq - 1]["recorded"])
                require(stamp >= recorded.replace(microsecond=0), "signature before the recorded issue")
            timestamp = int(stamp.timestamp())
            payload = message(seq, anchor["commit"], timestamp)
            verify(home, entry["signature"], payload, timestamp)
            label = "schedule" if seq == 0 else f"issue {seq:02d}"
            results.append(f"{label:10} {date}  {anchor['commit']}")
    return results


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--key", type=Path, default=DIRECTORY / "github.asc", help="ASCII GitHub public key or - for stdin"
    )
    try:
        rows = audit(p.parse_args(argv).key)
    except (OSError, KeyError, TypeError, ValueError) as error:
        p.error(str(error))
    print("Verified with", SIGNER)
    print(*rows, sep="\n")
    print("Signed times corroborate existence. Check workflow records separately for publication.")


if __name__ == "__main__":
    main()
