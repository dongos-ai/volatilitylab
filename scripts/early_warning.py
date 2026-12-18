"""Reconcile warning counts and losses offline. Pass --cache to refit from 472 pinned monthly ZIPs."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.intraday import ROOT, digest
from src.intraday.early_warning import REPORT, RULES, replay, summarize
from src.intraday.verify import match, read_json


def packet(episodes):
    paths = [
        "scripts/early_warning.py",
        "scripts/audit_warning.py",
        "scripts/audit_intraday.py",
        "src/intraday/early_warning.py",
        "src/intraday/influence.py",
        "src/intraday/replication_sources.py",
        "src/intraday/features.py",
        "src/intraday/walk.py",
        "src/models/variance.py",
        "research/intraday/warning-plan.md",
        "research/intraday/warning/episodes.json",
        "research/intraday/design.json",
        "research/intraday/replication/daily.csv.gz",
        "research/intraday/replication/minutes.json",
        "research/intraday/replication/summary.json",
    ]
    return {**summarize(episodes), "sha256": {p: digest(ROOT / p) for p in paths}}


def verify(cache: Path | None = None):
    episodes = read_json(REPORT / "episodes.json")
    expected = read_json(REPORT / "summary.json")
    match(packet(episodes), expected, "early warning")
    if cache:
        observed = replay(cache)
        match(observed, episodes, "refitted alert paths and loss contributions", replay=True)
        match(summarize(observed), {k: v for k, v in expected.items() if k != "sha256"}, "refit", replay=True)
    return expected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, help="replication cache for a full refit without downloads")
    args = parser.parse_args()
    result = verify(args.cache)
    print(
        "Compared all raw refits." if args.cache else "Checked the published spans and aggregate arithmetic."
    )
    for rule in RULES:
        full = result["periods"]["all"][rule]
        omit = result["periods"]["without_week"][rule]
        print(
            f"{rule}   {full['alerts']:,} alerts   {full['gain_pct']:+.4f}% vs Controls   "
            f"{omit['gain_pct']:+.4f}% omitting 12–18 October 2025"
        )
