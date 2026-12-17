"""Refit the historical studies, keeping acquisition explicit and each private run separate."""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def plan(cache: Path, out: Path, *, download: bool, native: Path | None, extensions: bool):
    """Commands are ordered by their data dependencies. A failure stops the sequence."""
    primary = ("--cache", cache / "intraday")
    replica = ("--cache", cache / "replication")
    backend = ("--native", native) if native else ()
    # Only this first command can fetch data. Refits and independent audits
    # run against a complete cache, including on platforms with file locks.
    settings = ("--extensions",) if extensions else ()
    if download:
        settings += ("--download",)
    yield "cache_intraday.py", "--cache", cache, *settings
    yield "run_intraday.py", "run", *primary, "--out", out, "--check", *backend
    yield "run_intraday.py", "audit", "{run}", *primary
    yield "interval_audit.py", "--panel", "{panel}"
    yield "point_loss.py", "--panel", "{panel}"
    yield "observation_schedule.py", "--panel", "{panel}"
    if not extensions:
        return
    yield "audit_schedule.py", *primary
    yield "pairing.py", "replay", *primary, "--check"
    yield "audit_pairing.py", *primary
    yield "replication.py", "replay", *replica, "--check"
    yield "influence.py", "replay", *replica, "--check"
    yield "early_warning.py", *replica
    yield "audit_warning.py", *replica, "--refit"
    yield "reserve.py", *replica
    yield "audit_reserve.py", *replica
    # The AVAX tape and monthly minutes have already been checked by influence.py.
    yield "sampling.py", "replay", *replica, "--check"
    yield "venue.py", "replay", *replica, "--trades", cache / "venue", "--check"
    for study in ("constraint", "universe"):
        yield study + ".py", "replay", "--cache", cache / study, "--check"
    for study, directory in (("tape", cache / "intraday"), ("depth", cache / "intraday/depth")):
        settings = ("--cache", directory, "--workers", "2")
        yield study + ".py", "replay", *settings, "--check"
        yield study + ".py", "audit", *settings
    yield "quotes.py", "replay", *primary, "--quotes", cache / "quotes", "--panel", "{panel}", "--check"
    yield "quality.py", "--cache", cache


def private(path: Path):
    resolved = path.resolve()
    if resolved.is_relative_to((ROOT / "research").resolve()):
        raise ValueError("use a private directory outside research/")
    return resolved


def display_command(command: list[str], *, windows: bool) -> str:
    """Format the preview for PowerShell or a POSIX shell. Execution always uses an argument list."""
    if windows:
        return "& " + " ".join("'" + word.replace("'", "''") + "'" for word in command)
    return shlex.join(command)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "data_cache", help="root of all private caches")
    parser.add_argument(
        "--out", type=Path, default=ROOT / "artifacts" / "intraday", help="parent for a new run"
    )
    parser.add_argument("--download", action="store_true", help="allow missing public archives to be fetched")
    parser.add_argument("--extensions", action="store_true", help="also run market, event and quote studies")
    parser.add_argument("--native", type=Path, help="optional locally built library for the primary run")
    parser.add_argument("--plan", action="store_true", help="list commands without any I/O or model fits")
    args = parser.parse_args(argv)
    parent, cache = private(args.out), private(args.cache)
    out = parent / "{private}"
    if not args.plan:
        parent.mkdir(parents=True, exist_ok=True)
        out = Path(tempfile.mkdtemp(prefix="review-", dir=parent))
    jobs = list(
        plan(
            cache,
            out,
            download=args.download,
            native=args.native.resolve() if args.native else None,
            extensions=args.extensions,
        )
    )
    folders = {}
    for i, (script, *opts) in enumerate(jobs, 1):
        cmd = [sys.executable, "-I", str(ROOT / "scripts" / script), *[str(folders.get(k, k)) for k in opts]]
        print(f"[{i}/{len(jobs)}]", display_command(cmd, windows=sys.platform == "win32"), flush=True)
        if args.plan:
            continue
        result = subprocess.run(cmd, cwd=ROOT, check=False)
        if result.returncode:
            print(f"Stopped at {script}. Verified cache files can be reused.", file=sys.stderr)
            return 1
        if script == "run_intraday.py" and opts[0] == "run":
            runs = list(out.glob("*/panel"))
            if len(runs) != 1 or not runs[0].is_dir() or not runs[0].resolve().is_relative_to(out):
                raise ValueError("expected exactly one new private forecast panel")
            folders = {"{panel}": runs[0], "{run}": runs[0].parent}
    if not args.plan:
        print(
            "Reproduced",
            "the primary and additional historical studies."
            if args.extensions
            else "the primary historical study.",
        )
        print("Private output", folders["{run}"])
        print("Check prospective records and machine-specific timings separately.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
