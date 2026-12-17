"""Run the complete intraday evidence checks with NumPy and pandas, offline by default."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Run each verifier in its own isolated interpreter. In particular, the independent
# inference check must not inherit imports from the implementation it is auditing.
CHECKS = (
    ("Primary study, simulations, accounts, tape and native measurements", "run_intraday.py", "verify"),
    ("Independent calendar and paired inference", "audit_intraday.py"),
    ("Exact bootstrap moments on the shared calendar", "bootstrap_moments.py"),
    ("Same-shock covariance, coefficient signs and refit scores", "pairing.py", "verify"),
    ("Extension to eight assets and the earlier clock failure", "replication.py", "verify"),
    ("Influence of the AVAX shock and omitted labels", "influence.py", "verify"),
    ("Extrapolation warnings, episodes and fallback losses", "early_warning.py"),
    ("QLIKE charges, delayed balances and every observed target", "reserve.py"),
    ("Hourly comparisons, trade counts and exclusion diagnostics", "quality.py"),
    ("Sampling offsets and measurement sensitivity", "sampling.py", "verify"),
    ("AVAX on two spot venues and eight loss substitutions", "venue.py", "verify"),
    ("Constrained weekly coefficient on six markets", "constraint.py", "verify"),
    ("Fixed market ranking and endpoint selection", "universe.py", "verify"),
    ("Quote depth and timing on two venues", "depth.py", "verify"),
    ("Displayed quantity and one-minute delay", "quotes.py", "verify"),
    ("Matched interval scores and coverage", "interval_audit.py"),
    ("Mean variance and median volatility on the same cases", "point_loss.py"),
    ("Six observation times versus a full UTC day", "observation_schedule.py"),
)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verbose", action="store_true", help="show the individual reports")
    parser.add_argument("--online", action="store_true", help="also check GitHub times and public bytes")
    parser.add_argument(
        "--interim", action="store_true", help="allow a partially settled pilot during collection"
    )
    args = parser.parse_args(argv)
    pilot = ["Prospective record, publication receipts and schedule", "check_pilot.py"]
    if not args.interim:
        pilot.append("--final")
    if args.online:
        pilot.append("--online")
    checks = (*CHECKS, pilot)
    for number, (title, command, *options) in enumerate(checks, 1):
        print(f"[{number:2}/{len(checks)}] {title}", flush=True)
        result = subprocess.run(
            [sys.executable, "-I", str(ROOT / "scripts" / command), *options],
            cwd=ROOT,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        if result.returncode or args.verbose:
            print(result.stdout.decode(errors="replace"), end="", flush=True)
        if result.returncode:
            print("Failed check. Reproduce from the project root with", file=sys.stderr)
            print("python -I scripts/" + command, *options, file=sys.stderr)
            return 1
    pilot_status = "pilot allowed to be incomplete" if args.interim else "all six batches settled"
    mode = "GitHub records retrieved" if args.online else "timestamps checked locally only"
    print(f"Verified published evidence, {pilot_status}, {mode}.")
    print("Raw market data, benchmark timings on this host and execution quality require separate work.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
