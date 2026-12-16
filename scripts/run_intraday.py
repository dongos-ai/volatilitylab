"""Verify the public study offline or explicitly opt into a private, raw-data replication."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.intraday import HORIZONS, ROOT, encode
from src.intraday.diagnostics import check_simulation
from src.intraday.sources import fetch
from src.intraday.study import REFERENCE, fit, headline, integrity, private, report
from src.intraday.verify import compare, read_json, verify

CACHE = ROOT / "data_cache" / "intraday"
OUTPUT = ROOT / "artifacts" / "intraday"


def independent(panel: Path, cache: Path) -> None:
    subprocess.run(
        [
            sys.executable,
            "-I",
            str(ROOT / "scripts" / "audit_intraday.py"),
            "--panel",
            str(panel),
            "--cache",
            str(cache),
        ],
        check=True,
    )


def controls(save: Path | None) -> None:
    saved = read_json(REFERENCE / "controls.json")
    replicated = check_simulation(saved)
    for h in HORIZONS:
        trials = [r for r in saved["trials"] if r["h"] == h]
        print(f"{h}h, {len(trials)} paired trials")
        for suffix, gap in (("_gain", 0), ("_purged_gain", h - 1)):
            if not gap and suffix == "_purged_gain":
                continue
            print(f"  {saved['test'] - gap} test hours with {gap} leading hours removed")
            for name in ("null", "signal"):
                gains = [r[name + suffix] for r in trials]
                print(
                    f"    {name:<7} {sum(g > 0 for g in gains)} wins   mean gain {sum(gains) / len(gains):+.8f}"
                )
    if save:
        path = private(save)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            f.write(encode(replicated))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("verify", help="reconcile evidence and refit the paired simulations without any downloads")
    sim = sub.add_parser("simulate", help="replay all fixed-design synthetic trials")
    sim.add_argument("--out", type=Path, help="optionally save this replay in a new JSON file")
    data = sub.add_parser("download", help="fetch and verify 236 public monthly ZIPs")
    data.add_argument("--ticks", action="store_true", help="also download the 128 trade and quote files")
    data.add_argument("--workers", type=int, default=2, choices=range(1, 7))
    run = sub.add_parser("run", help="fit all models from the cache and reconcile self-financing accounts")
    run.add_argument("--out", type=Path, default=OUTPUT, help="parent directory for a unique private run")
    run.add_argument("--native", type=Path, help="local C++ shared library built by src.intraday.native")
    run.add_argument(
        "--check",
        action="store_true",
        help="compare every reported field and daily score with the public study",
    )
    audit = sub.add_parser(
        "audit", help="independently reconstruct a run from raw files, then recompute its report"
    )
    audit.add_argument("folder", type=Path, help="path printed by the run command")
    for command in (data, run, audit):
        command.add_argument("--cache", type=Path, default=CACHE, help="private cache of pinned source files")
    args = parser.parse_args(argv)

    if args.command == "download":
        for kind in ("minutes", "ticks") if args.ticks else ("minutes",):
            fetch(kind, private(args.cache), args.workers)
        return 0
    if args.command == "simulate":
        controls(args.out)
        return 0
    if args.command == "verify":
        result = verify()
        print(
            "Hashes, calendars, inference, account summaries, paired controls, tape and benchmark verified."
        )
        print("For a raw-data reconstruction use download, run --check and audit.")
    elif args.command == "run":
        folder = fit(args.cache, args.out, args.native)
        integrity(folder)
        result = report(folder / "panel", args.cache, folder / "aggregate")
        if args.check:
            verify()
            compare(folder / "aggregate")
            print("Run matches the public study.")
        print("Recorded", json.loads((folder / "manifest.json").read_bytes())["backend"], "backend")
    else:
        folder = args.folder
        integrity(folder)
        verify()
        independent(folder / "panel", args.cache)
        with tempfile.TemporaryDirectory() as d:
            fresh = Path(d) / "aggregate"
            result = report(folder / "panel", args.cache, fresh)
            compare(fresh, folder / "aggregate")
            compare(fresh)
        print("Independent forecasts, accounts and reports agree.")
    print(headline(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
