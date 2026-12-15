"""Exercise command-line verification from outside the repository and a tiny full replication."""

import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from scripts.run_industry import main
from src.industry.audit import verify_packet
from tests.test_industry_walk import example_panel

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_industry.py"


def test_checked_in_packet_replays_from_an_unrelated_directory(tmp_path) -> None:
    result = subprocess.run([sys.executable, str(SCRIPT), "verify"], cwd=tmp_path, capture_output=True,
                            text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    assert "200,820" in result.stdout and "0.1540" in result.stdout
    assert "Holm" in result.stdout
    assert not list(tmp_path.iterdir())


def test_no_network_fallback_and_errors_are_short(tmp_path, capsys) -> None:
    assert main(["run", "--archive", str(tmp_path / "none.zip"), "--out", str(tmp_path / "out")]) == 2
    assert "--download" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()
    with pytest.raises(SystemExit):
        main(["run", "--jobs", "0"])


def test_replicate_to_isolated_folder_and_detect_corruption(tmp_path) -> None:
    panel, plan = example_panel()
    with (patch("scripts.run_industry.Study.load", return_value=plan),
          patch("scripts.run_industry.load_archive", return_value={"value": panel})):
        assert main(["run", "--out", str(tmp_path)]) == 0
        folder, = tmp_path.iterdir()
        manifest = json.loads((folder / "manifest.json").read_text())
        assert manifest["protocol_sha256"] == plan.digest
        assert manifest["archive_sha256"] == plan.sha256
        assert manifest["code"]["source_sha256"]
        assert "numpy" in manifest["versions"]
        assert verify_packet(folder / "public", plan)["study"] == plan.study
        assert main(["audit", str(folder)]) == 0
        (folder / "forecasts.parquet").write_bytes(b"invalid")
        assert main(["audit", str(folder)]) == 2
        assert main(["run", "--out", str(tmp_path)]) == 0
        assert len(list(tmp_path.iterdir())) == 2


def test_simulation_mode_needs_no_network(tmp_path, capsys) -> None:
    with patch("scripts.run_industry.load_archive", side_effect=AssertionError("network")):
        output = tmp_path / "control.json"
        assert main(["simulate", "--replications", "1", "--out", str(output)]) == 0
        assert "SYNTHETIC DEMO DATA" in capsys.readouterr().out
        assert json.loads(output.read_text())["replications"] == 1
        assert main(["simulate", "--replications", "1", "--out", str(output)]) == 2
