"""Replay the public evidence or rebuild the industry experiment from a pinned archive."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src.industry.audit import (  # noqa: E402
    audit_member_rows,
    compare_replay,
    read_packet,
    verify_packet,
    write_packet,
)
from src.industry.calibration import (  # noqa: E402
    DESIGN,
    CalibrationPlan,
    match_recent,
    run_era,
    verify_era,
)
from src.industry.scoring import score_study  # noqa: E402
from src.industry.source import PROTOCOL, Study, load_archive  # noqa: E402
from src.reporting.manifest import code_version, dependency_versions  # noqa: E402

REFERENCE = PROTOCOL.parent / "evidence"
CONTROLS = PROTOCOL.parent / "controls.json"
DEFAULT_ARCHIVE = ROOT / "data_cache" / "industry-202412.zip"
DEFAULT_OUTPUT = ROOT / "artifacts" / "industry"
TABLES = ("forecasts.parquet", "refits.parquet")


def positive(value: str) -> int:
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description=__doc__)
    actions = cli.add_subparsers(dest="action", required=True)
    verify = actions.add_parser("verify", help="recompute paired tests offline from public daily losses")
    verify.add_argument("--packet", type=Path, default=REFERENCE)
    run = actions.add_parser("run", help="fit all models, audit rows and write a new run directory")
    calibration = actions.add_parser("calibrate", help="rebuild the disjoint-era scale study")
    for cmd in (run, calibration):
        cmd.add_argument("--download", action="store_true", help="fetch and pin the archive if absent")
        cmd.add_argument("--out", type=Path, default=DEFAULT_OUTPUT, help="parent directory for the new run")
        cmd.add_argument(
            "--check", action="store_true", help="compare with the published scores and decisions"
        )
    audit = actions.add_parser("audit", help="reconcile a saved run to the archive without refitting")
    audit.add_argument("folder", type=Path)
    for cmd in (run, calibration, audit):
        cmd.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE, help="local December 2024 ZIP")
    simulate = actions.add_parser("simulate", help="paired synthetic signal and null controls, offline")
    simulate.add_argument("--replications", type=positive, default=32)
    simulate.add_argument("--check", action="store_true", help="reproduce all published control paths")
    simulate.add_argument("--out", type=Path, help="new JSON file for all simulation results")
    for cmd in (run, calibration, simulate):
        cmd.add_argument("--jobs", type=positive, default=1, help="number of independent workers")
    return cli


def _json(value: dict) -> str:
    return json.dumps(value, indent=2, allow_nan=False) + "\n"


def _hashes(folder: Path) -> dict:
    return {name: hashlib.sha256((folder / name).read_bytes()).hexdigest() for name in TABLES}


def _replicate(args: argparse.Namespace, plan: Study) -> tuple[dict, Path]:
    from src.industry.walk import forecast_panel

    tables = load_archive(plan, args.archive, download=args.download)
    frames, fits = [], []
    for key, panel in tables.items():
        print(f"Fitting and auditing {key}-weighted portfolios on {len(panel):,} sessions.", flush=True)
        result = forecast_panel(panel, plan, jobs=args.jobs)
        audit_member_rows(panel, result.predictions, result.refits, plan)
        frames.append(result.predictions.assign(weighting=key))
        fits.append(result.refits.assign(weighting=key))
    forecasts = pd.concat(frames, ignore_index=True)
    refits = pd.concat(fits, ignore_index=True)
    summary, daily = score_study(forecasts, plan)
    args.out.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix=plan.study + "-", dir=args.out))
    forecasts.to_parquet(folder / TABLES[0], index=False)
    refits.to_parquet(folder / TABLES[1], index=False)
    write_packet(folder / "public", summary, daily)
    verify_packet(folder / "public", plan)
    manifest = {
        "study": plan.study,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source": plan.source,
        "archive_sha256": plan.sha256,
        "protocol_sha256": plan.digest,
        "versions": dependency_versions(),
        "code": code_version(),
        "jobs": args.jobs,
        "forecast_rows": len(forecasts),
        "refit_rows": len(refits),
        "files": _hashes(folder),
    }
    (folder / "manifest.json").write_text(_json(manifest), encoding="utf-8")
    return summary, folder


def _audit(folder: Path, archive: Path, plan: Study) -> dict:
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if manifest["protocol_sha256"] != plan.digest or manifest["archive_sha256"] != plan.sha256:
        raise ValueError("run inputs differ from the protocol")
    if manifest["files"] != _hashes(folder):
        raise ValueError("run ledger checksum mismatch")
    forecasts, refits = (pd.read_parquet(folder / name) for name in TABLES)
    if len(forecasts) != manifest["forecast_rows"] or len(refits) != manifest["refit_rows"]:
        raise ValueError("record counts differ from the manifest")
    for key, panel in load_archive(plan, archive, download=False).items():
        audit_member_rows(panel, forecasts[forecasts.weighting == key], refits[refits.weighting == key], plan)
    saved = verify_packet(folder / "public", plan)
    replay, _ = score_study(forecasts, plan)
    compare_replay(replay, saved, "full ledger")
    return saved


def _check(summary: dict, plan: Study, reference: dict | None = None) -> None:
    """A portable full-run check for arithmetic and discrete bootstrap counts."""
    if reference is None:
        reference = verify_packet(REFERENCE, plan)
    for got, want in zip(summary["panels"], reference["panels"], strict=True):
        for key in ("horizon", "weighting", "dates", "observations", "start", "end", "last_label"):
            if got[key] != want[key]:
                raise ValueError(f"reference mismatch for {key}")
        if (
            got["metrics"].keys() != want["metrics"].keys()
            or got["contrasts"].keys() != want["contrasts"].keys()
        ):
            raise ValueError("reference model or comparator mismatch")
        for model, metrics in want["metrics"].items():
            for key, value in metrics.items():
                if not math.isclose(got["metrics"][model][key], value, abs_tol=1e-5, rel_tol=0):
                    raise ValueError(f"reference mismatch for {model} {key}")
        # Permit at most two changed tail counts on a different platform.
        tolerance = 2 / (plan.bootstrap_draws + 1) + 1e-15
        family = len(plan.horizons) * len(plan.primary.comparators)
        for name, c in want["contrasts"].items():
            cell = got["contrasts"][name]
            for a, b in zip(cell["tests"], c["tests"], strict=True):
                if a["block"] != b["block"] or any(
                    not math.isclose(a[k], b[k], abs_tol=1e-5, rel_tol=0) for k in ("delta", "lo", "hi", "se")
                ):
                    raise ValueError(f"reference interval mismatch for {name}")
                if not math.isclose(a["p"], b["p"], abs_tol=tolerance, rel_tol=0):
                    raise ValueError(f"reference p-value mismatch for {name}")
            p, expected = cell["adjusted_p"], c["adjusted_p"]
            if (p is None) != (expected is None) or (
                p is not None
                and (
                    not math.isclose(p, expected, abs_tol=family * tolerance, rel_tol=0)
                    or (p < 0.05) != (expected < 0.05)
                )
            ):
                raise ValueError(f"reference decision mismatch for {name}")


def _print(summary: dict, plan: Study) -> None:
    print(
        f"{sum(x['observations'] for x in summary['panels']):,} industry-date-horizon rows across both weightings."
    )
    print("Positive gain means lower peer-model QLIKE. Only the planned comparisons get Holm adjustment.")
    print("Weight    Days   Comparator    Gain        95% interval for loss difference     Raw p    Holm p")
    for panel in summary["panels"]:
        for name in plan.primary.comparators:
            contrast = panel["contrasts"][name]
            test = contrast["tests"][0]
            adjusted = contrast["adjusted_p"]
            adj = f"{adjusted:.4f}" if adjusted is not None else "     —"
            pct = contrast["pct"]
            gain = f"{pct:+.2f}%" if pct is not None else "n/a"
            print(
                f"{panel['weighting']:8} {panel['horizon']:4}   {name:10} {gain:>8}     "
                f"[{test['lo']:+.5f}, {test['hi']:+.5f}]                  {test['p']:.4f}   {adj}"
            )


def _simulate(args: argparse.Namespace) -> None:
    from src.industry.simulation import REPLICATIONS, run_controls

    if args.check and args.replications != REPLICATIONS:
        raise ValueError(f"--check needs exactly {REPLICATIONS} paired trials")

    if args.out and args.out.exists():
        raise FileExistsError(f"choose a new output file, {args.out} already exists")
    results = run_controls(args.replications, args.jobs)
    if args.check:
        compare_replay(results, json.loads(CONTROLS.read_text(encoding="utf-8")), "controls")
        print(f"Verified all {args.replications} paired trials, both horizons and latent-state diagnostics.")
    print(results["data"])
    for x in results["results"]:
        print(
            f"{x['scenario']:7} {x['horizon']:2} days    mean gain {x['mean']:+.5f}    "
            f"positive in {x['positive']}/{args.replications} trials"
        )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8") as stream:
            stream.write(_json(results))


def _calibration(base: Study, args: argparse.Namespace | None = None) -> None:
    """Rebuild from source when args are present. Otherwise verify the saved evidence offline."""
    plan = CalibrationPlan.load(base)
    output = None
    if args is not None:
        if not args.archive.exists() and not args.download:
            raise FileNotFoundError(
                f"no archive at {args.archive}. Use --download once or provide --archive."
            )
        args.out.mkdir(parents=True, exist_ok=True)
        output = Path(tempfile.mkdtemp(prefix=plan.study + "-", dir=args.out))
        print(f"Saving private calibration ledgers in {output}")
    print("Delayed HAR variance correction. Earlier is the test sample and recent is descriptive.")
    print("Era       Days     Raw      Scaled   QLIKE gain     Raw p    Holm p   MAE change (pp)")
    for era in plan.eras:
        published = DESIGN.parent / "evidence" / era.name
        spec = plan.scoring_plan(base, era)
        if output is not None and args is not None:
            result = run_era(
                output / era.name, args.archive, base, plan, era, download=args.download, jobs=args.jobs
            )
            if args.check:
                _check(result, spec, verify_era(published, base, plan, era))
        else:
            result = verify_era(published, base, plan, era)
            if era.name == "recent":
                _, daily = read_packet(published, spec)
                match_recent(daily, base, plan, REFERENCE)
        for panel in result["panels"]:
            raw = panel["metrics"]["har_ridge"]
            scaled = panel["metrics"][spec.primary.model]
            c = panel["contrasts"]["har_ridge"]
            adjusted = c["adjusted_p"]
            adj = f"{adjusted:.4f}" if adjusted is not None else "     —"
            print(
                f"{era.name:8} {panel['horizon']:4}   {raw['qlike']:.4f}     {scaled['qlike']:.4f}   "
                f"{c['pct']:+8.2f}%    {c['tests'][0]['p']:.4f}    {adj}         "
                f"{scaled['mae_pp'] - raw['mae_pp']:+.3f}"
            )
    if output is not None and args is not None:
        manifest = {
            "study": plan.study,
            "design_sha256": plan.digest,
            "base_protocol": base.digest,
            "archive_sha256": base.sha256,
            "source": base.source,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "jobs": args.jobs,
            "versions": dependency_versions(),
            "code": code_version(),
            "files": {era.name: _hashes(output / era.name) for era in plan.eras},
        }
        (output / "manifest.json").write_text(_json(manifest), encoding="utf-8")
        if args.check:
            print("Both eras match the published metrics and primary decisions.")


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        plan = Study.load()
        if args.action == "simulate":
            _simulate(args)
            return 0
        if args.action == "calibrate":
            _calibration(plan, args)
            return 0
        if args.action == "verify":
            summary = verify_packet(args.packet, plan)
            print("Verified the public daily losses and paired tests offline. No refits performed.")
        elif args.action == "run":
            summary, folder = _replicate(args, plan)
            print(f"Audited run saved in {folder}")
            if args.check:
                _check(summary, plan)
                print("All aggregate scores and primary decisions match the published reference.")
        else:
            summary = _audit(args.folder, args.archive, plan)
            print("Verified the saved ledgers, targets, benchmark recursions and paired tests.")
        _print(summary, plan)
        if args.action == "verify" and args.packet == REFERENCE:
            _calibration(plan)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        print(f"Industry study failed. {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
