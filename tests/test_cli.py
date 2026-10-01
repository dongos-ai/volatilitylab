"""Tests for scripts/run_research.py: argument handling (in-process) and end-to-end runs (subprocess).

The subprocess runs use SYNTHETIC data, a temporary --out directory and a temporary
AQRT_ARTIFACT_DIR / AQRT_CACHE_DIR, so the real artifact directory and cache are never touched.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from src.config import ResearchConfig
from src.reporting.store import ExperimentStore

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = PROJECT_ROOT / "scripts" / "run_research.py"


def _load_cli():
    spec = importlib.util.spec_from_file_location("run_research_cli", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


cli = _load_cli()


def _env(tmp_path: Path) -> dict[str, str]:
    env = dict(os.environ)
    env["AQRT_ARTIFACT_DIR"] = str(tmp_path / "artifact_home")
    env["AQRT_CACHE_DIR"] = str(tmp_path / "cache_home")
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def _run(args: list[str], tmp_path: Path, timeout: int = 600) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(SCRIPT), *args], cwd=tmp_path, env=_env(tmp_path),
                          capture_output=True, text=True, encoding="utf-8", timeout=timeout)


# ---------------------------------------------------------------------------------------
# Argument handling (fast, no pipeline run)
# ---------------------------------------------------------------------------------------
def test_build_config_applies_overrides() -> None:
    args = cli.build_parser().parse_args([
        "--synthetic", "--ticker", "AAPL", "--benchmark", "none", "--start", "2017-01-01", "--end", "2025-12-31",
        "--horizon", "5", "--model", "har_ridge", "--no-tune", "--seed", "3",
    ])
    cfg = cli.build_config(args)
    assert cfg.data.mode == "synthetic" and cfg.data.ticker == "AAPL" and cfg.data.benchmark is None
    assert cfg.data.start == "2017-01-01" and cfg.data.end == "2025-12-31" and cfg.data.synthetic_seed == 3
    assert cfg.horizon == 5 and cfg.model.model == "har_ridge" and cfg.model.tune is False
    default = cli.build_config(cli.build_parser().parse_args([]))
    assert default.data.mode == "market" and default.model.tune is True     # configs/default.yaml


def test_config_file_yaml_and_exported_json(tmp_path) -> None:
    yml = tmp_path / "cfg.yaml"
    yml.write_text("horizon: 5\ndata:\n  ticker: MSFT\n  mode: synthetic\nmodel:\n  refit_every: 42\n", encoding="utf-8")
    cfg = cli.build_config(cli.build_parser().parse_args(["--config", str(yml), "--ticker", "QQQ"]))
    assert cfg.horizon == 5 and cfg.model.refit_every == 42 and cfg.data.mode == "synthetic"
    assert cfg.data.ticker == "QQQ"                                          # CLI flag overrides the file
    original = ResearchConfig().with_updates(data={"mode": "synthetic", "ticker": "IWM"}, model={"refit_every": 63})
    exported = tmp_path / "config.json"
    exported.write_text(json.dumps({"data_mode": "SYNTHETIC DEMO DATA", "run_id": "x",
                                    "config_hash": original.config_hash(), "config": original.to_dict()}),
                        encoding="utf-8")
    rebuilt = cli.build_config(cli.build_parser().parse_args(["--config", str(exported)]))
    assert rebuilt == original and rebuilt.config_hash() == original.config_hash()


def test_invalid_config_and_arguments_exit_2(tmp_path, capsys) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("model:\n  not_a_field: 1\n", encoding="utf-8")
    assert cli.main(["--config", str(bad), "--out", str(tmp_path / "out")]) == 2
    assert "invalid configuration" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()
    with pytest.raises(SystemExit) as exc:
        cli.build_parser().parse_args(["--horizon", "7"])
    assert exc.value.code == 2


# ---------------------------------------------------------------------------------------
# End to end (subprocess, from a different working directory)
# ---------------------------------------------------------------------------------------
@pytest.mark.slow
def test_cli_end_to_end_synthetic(tmp_path) -> None:
    out = tmp_path / "out"
    proc = _run(["--synthetic", "--ticker", "SPY", "--out", str(out)], tmp_path)
    assert proc.returncode == 0, proc.stderr
    stdout = proc.stdout
    assert stdout.startswith("=" * 78 + "\nSYNTHETIC DEMO DATA")
    assert "Out-of-sample comparison" in stdout and "Latest forecast" in stdout and "Backtest (SIMULATED" in stdout
    assert "Analysis tier:    Full analysis" in stdout and "Price units:      simulated price units" in stdout
    run_dirs = [p for p in out.iterdir() if p.is_dir()]
    assert len(run_dirs) == 1
    run_dir = run_dirs[0]
    run_id = run_dir.name
    assert "-SYN-" in run_id and run_id in stdout
    for name in ("predictions_h20.parquet", "latest_forecasts.json", "regime_probabilities.parquet",
                 "backtest_equity.parquet", "backtest_trades.parquet", "manifest.json", "report.md",
                 "SYNTHETIC_DEMO_DATA.txt"):
        assert (run_dir / name).is_file(), name
    bundles = list(run_dir.glob("SYNTHETIC_DEMO_DATA_research_bundle_*.zip"))
    assert len(bundles) == 1
    with zipfile.ZipFile(bundles[0]) as zf:
        assert "README.txt" in zf.namelist() and len(zf.namelist()) >= 12
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["run_id"] == run_id and manifest["data_mode"] == "SYNTHETIC DEMO DATA"
    db = tmp_path / "artifact_home" / "experiments.sqlite"
    assert db.is_file()
    runs = ExperimentStore(db).list_runs()
    assert runs["run_id"].tolist() == [run_id]


def test_cli_invalid_ticker_exits_2(tmp_path) -> None:
    out = tmp_path / "out"
    proc = _run(["--synthetic", "--ticker", "!!!", "--out", str(out)], tmp_path, timeout=300)
    assert proc.returncode == 2
    assert "error:" in proc.stderr and "not a valid ticker" in proc.stderr
    assert proc.stdout.strip() == ""
    assert not out.exists()
    assert not (tmp_path / "artifact_home" / "experiments.sqlite").exists()


def test_cli_basic_analysis_synthetic(tmp_path) -> None:
    """A history too short for a tested model is a basic analysis, not an error: exit 0, the tier
    and the price units are printed, and only the basic files are written."""
    out = tmp_path / "out"
    proc = _run(["--synthetic", "--ticker", "NEWCO", "--start", "2025-09-01", "--end", "2026-09-29",
                 "--out", str(out)], tmp_path, timeout=300)
    assert proc.returncode == 0, proc.stderr
    stdout = proc.stdout
    assert "Analysis tier: Basic analysis" in stdout and "BASIC ANALYSIS - no machine-learning model" in stdout
    assert "Analysis tier:    Basic analysis" in stdout and "Price units:      simulated price units" in stdout
    # the synthetic history starts at the chosen start date, so the hint is an earlier start date
    assert "Next tier:        An earlier start date would allow" in stdout
    assert "Latest forecast" not in stdout and "Backtest (SIMULATED" not in stdout
    run_dir = next(p for p in out.iterdir() if p.is_dir())
    names = {p.name for p in run_dir.iterdir()}
    assert {"basic_analysis.parquet", "basic_summary.json", "manifest.json", "report.md",
            "SYNTHETIC_DEMO_DATA.txt"} <= names
    assert not any(n.startswith(("predictions_", "backtest_", "regime_")) for n in names)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["tier"] == "basic" and manifest["basic"]["ewma_vol"] > 0
    bundles = list(run_dir.glob("SYNTHETIC_DEMO_DATA_research_bundle_*.zip"))
    with zipfile.ZipFile(bundles[0]) as zf:
        readme = zf.read("README.txt").decode("utf-8")
    assert "Analysis tier: Basic analysis" in readme and "Not included in this bundle, and why:" in readme
    runs = ExperimentStore(tmp_path / "artifact_home" / "experiments.sqlite").list_runs()
    assert runs["tier"].tolist() == ["basic"]
