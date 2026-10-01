"""Command-line research run: pipeline -> artifacts -> export bundle -> experiment store.

Examples (from any working directory)::

    python scripts/run_research.py --synthetic --ticker SPY
    python scripts/run_research.py --ticker AAPL --horizon 5 --benchmark SPY --start 2016-01-01
    python scripts/run_research.py --config configs/default.yaml --no-tune --out ./my_artifacts
    python scripts/run_research.py --config <exported config JSON>      # reproduce a run's configuration

Market mode reads/writes the local Parquet cache (``AQRT_CACHE_DIR``); ``--refresh`` downloads
again. Synthetic mode (``--synthetic``) never touches the network. The run is recorded in the
SQLite experiment store (``<AQRT_ARTIFACT_DIR>/experiments.sqlite`` unless ``--db`` is given).

The depth of the analysis follows the available history (full / short-history / basic, see
``src.pipeline``); a shorter history is not an error. The summary and the closing lines print
the analysis tier and the listing currency of the prices.

Exit codes: 0 success; 2 for expected research errors (invalid ticker, provider failure,
fewer than 63 usable sessions, invalid configuration), with the message on stderr.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import SUPPORTED_HORIZONS, ResearchConfig, load_default_config  # noqa: E402

MODEL_CHOICES: tuple[str, ...] = ("gbm_qlike", "gbm_logvol", "har_ridge")
EXIT_OK = 0
EXIT_RESEARCH_ERROR = 2

logger = logging.getLogger("run_research")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="run_research.py",
        description="Run the VolatilityLab volatility-forecasting protocol from the command line "
                    "(educational research; no trading).",
    )
    p.add_argument("--ticker", help="ticker symbol, e.g. SPY or AAPL (default: from the configuration)")
    p.add_argument("--benchmark", help="benchmark ticker for the optional benchmark features; 'none' disables them")
    p.add_argument("--start", help="first date, YYYY-MM-DD")
    p.add_argument("--end", help="last date, YYYY-MM-DD (default: latest completed session)")
    p.add_argument("--horizon", type=int, choices=SUPPORTED_HORIZONS, help="forecast horizon in sessions")
    p.add_argument("--model", choices=MODEL_CHOICES, help="forecasting model")
    p.add_argument("--synthetic", action="store_true",
                   help="use deterministic SYNTHETIC DEMO DATA instead of market data (offline)")
    p.add_argument("--seed", type=int, help="seed of the synthetic-data generator (used with --synthetic)")
    p.add_argument("--config", type=Path, help="YAML configuration (or an exported config JSON from a bundle)")
    p.add_argument("--refresh", action="store_true", help="re-download market data instead of using the cache")
    p.add_argument("--no-tune", action="store_true", help="skip the development-period hyper-parameter search")
    p.add_argument("--out", type=Path, help="artifact directory (default: settings.artifact_dir)")
    p.add_argument("--db", type=Path, help="experiment store path (default: settings.experiment_db)")
    p.add_argument("-v", "--verbose", action="store_true", help="log progress at INFO level")
    return p


def _load_config_file(path: Path) -> ResearchConfig:
    import yaml

    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path} does not contain a configuration mapping")
    if isinstance(raw.get("config"), dict) and "config_hash" in raw:  # exported config JSON
        raw = raw["config"]
    return ResearchConfig.from_dict(raw)


def build_config(args: argparse.Namespace) -> ResearchConfig:
    """Configuration from ``--config`` (or configs/default.yaml) with command-line overrides applied.

    Raises ``ValueError`` for an invalid configuration.
    """
    cfg = _load_config_file(args.config) if args.config is not None else load_default_config()
    data: dict[str, Any] = {}
    if args.ticker is not None:
        data["ticker"] = args.ticker
    if args.benchmark is not None:
        data["benchmark"] = None if args.benchmark.strip().lower() in {"none", ""} else args.benchmark
    if args.start is not None:
        data["start"] = args.start
    if args.end is not None:
        data["end"] = args.end
    if args.synthetic:
        data["mode"] = "synthetic"
    if args.seed is not None:
        data["synthetic_seed"] = int(args.seed)
    updates: dict[str, Any] = {}
    if data:
        updates["data"] = data
    model: dict[str, Any] = {}
    if args.model is not None:
        model["model"] = args.model
    if args.no_tune:
        model["tune"] = False
    if model:
        updates["model"] = model
    if args.horizon is not None:
        updates["horizon"] = int(args.horizon)
    return cfg.with_updates(**updates) if updates else cfg


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")  # e.g. a legacy Windows console code page
        except (AttributeError, ValueError):
            pass
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")

    from src.data.cache import ParquetCache
    from src.data.errors import ResearchError
    from src.pipeline import run_research
    from src.reporting.artifacts import save_run_artifacts
    from src.reporting.exports import bundle_filename
    from src.reporting.store import ExperimentStore
    from src.reporting.summary import currency_text, next_tier_hint, plain_text_summary, tier_label_of
    from src.settings import get_settings

    try:
        config = build_config(args)
    except (ValueError, TypeError, OSError) as exc:
        print(f"error: invalid configuration: {exc}", file=sys.stderr)
        return EXIT_RESEARCH_ERROR
    if args.seed is not None and config.data.mode != "synthetic":
        print("note: --seed only affects synthetic data and is ignored in market mode", file=sys.stderr)

    settings = get_settings()
    out_dir = args.out if args.out is not None else settings.artifact_dir
    db_path = args.db if args.db is not None else settings.experiment_db
    cache = ParquetCache(settings.cache_dir) if config.data.mode == "market" else None

    def progress(frac: float, msg: str) -> None:
        if args.verbose:
            print(f"[{frac:5.1%}] {msg}", file=sys.stderr)

    try:
        result = run_research(config, cache=cache, refresh=args.refresh, progress=progress)
    except ResearchError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_RESEARCH_ERROR

    directory = save_run_artifacts(result, out_dir, include_bundle=True)
    store = ExperimentStore(db_path)
    store.record_run(result.manifest)

    print(plain_text_summary(result))
    print("")
    print(f"Artifacts:        {directory}")
    print(f"Export bundle:    {directory / bundle_filename(result)}")
    print(f"Report:           {directory / 'report.md'}")
    print(f"Experiment store: {db_path} (run {result.run_id})")
    print(f"Analysis tier:    {tier_label_of(result)}")
    print(f"{'Price units' if result.is_synthetic else 'Currency'}:{' ' * (6 if result.is_synthetic else 9)}"
          f"{currency_text(result)}")
    hint = next_tier_hint(result)
    if hint:
        print(f"Next tier:        {hint}")
    if result.is_synthetic:
        print("SYNTHETIC DEMO DATA — simulated prices, not real market data.")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
