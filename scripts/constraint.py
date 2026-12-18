"""Check or reconstruct the six-hour forecast study with one inequality."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.intraday import ROOT, STUDY
from src.intraday import constraint as study
from src.intraday.replication import save
from src.intraday.replication_sources import acquire


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    offline = commands.add_parser("verify", help="check daily results and recorded KKT conditions offline")
    offline.add_argument("--reference", type=Path, default=study.PUBLIC)
    raw = commands.add_parser("replay", help="refit the three methods from verified monthly archives")
    raw.add_argument("--cache", type=Path, default=ROOT / "data_cache" / "constraint")
    raw.add_argument("--download", action="store_true", help="fetch missing pinned ZIPs only")
    raw.add_argument("--workers", type=int, choices=range(1, 4), default=3, help="download workers")
    raw.add_argument("--out", type=Path, help="save a new aggregate copy")
    raw.add_argument("--check", action="store_true", help="compare with reference (default without --out)")
    args = parser.parse_args(argv)
    if args.command == "verify":
        result = study.verify(args.reference)
        print("Recomputed both comparisons and checked recorded gradients without reading market files.")
    else:
        if any(p and p.resolve().is_relative_to(STUDY.resolve()) for p in (args.out, args.cache)):
            parser.error("choose locations outside the study")
        if args.out and (args.out.exists() or args.cache.resolve().is_relative_to(args.out.resolve())):
            parser.error("use a new output directory separate from the cache")
        reference = study.verify()
        manifest = study.pins(study.PUBLIC / "minutes.json")
        if args.download:
            for cohort in (study.SAMPLE, study.DIAGNOSTIC):
                acquire(cohort, args.cache, manifest, args.workers)
        daily, coverage, fits, diagnostic = study.build(args.cache, manifest)
        result = study.summary(daily, coverage, fits, diagnostic, manifest)
        if args.check or not args.out:
            study.compare(daily, result, reference)
            print("Raw replay confirmed daily losses, statistics and per-fit diagnostics.")
        if args.out:
            save(args.out, {n: manifest[n] for n in study.SAMPLE.urls()}, daily, result)
    kkt = result["kkt"]
    print(
        f"{kkt['boundary']} boundary fits among {kkt['windows']}. Maximum KKT residual {kkt['max_kkt']:.3g}."
    )
    for name in study.PERIODS:
        s = result["periods"][name]
        for key, pct in s["pct"].items():
            gain = "undefined" if pct is None else f"{pct:+.4f}%"
            status = f"Holm p {s['tests'][key]['holm']:.5f}" if "tests" in s else "descriptive only"
            print(f"{name:7}  {s['n']:7,} cases vs {key:8}  {gain}  {status}")
    print("AVAX diagnosis only. Mean QLIKE", result["avax"]["means"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
