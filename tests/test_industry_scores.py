"""The quick check must work without the app, source data or installed packages."""

import subprocess
import sys
from datetime import date
from pathlib import Path

import pytest

from scripts.check_industry_scores import compare, read_panels, spaced_gains

ROOT = Path(__file__).resolve().parents[1]


def test_published_losses_without_site_packages(tmp_path):
    result = subprocess.run(
        [sys.executable, "-IS", str(ROOT / "scripts/check_industry_scores.py")],
        cwd=tmp_path, text=True, capture_output=True, check=True,
    )
    output = " ".join(result.stdout.split())
    assert "value 5 5028 OWN +0.68% +0.00251 [+0.00194, +0.00317]" in output
    assert "value 20 5013 GJR -10.62% -0.02999 [-0.03550, -0.01626]" in output
    assert "equal 5 5028 OWN -0.04%" in output
    assert "value 5 OWN 4/5 [-0.06%, +1.44%]" in output
    assert "value 20 OWN 6/20 [-5.01%, +3.49%]" in output
    assert "equal 20 GJR 0/20 [-19.51%, -0.58%]" in output


def test_omission_excludes_forecasts_maturing_in_the_omitted_year():
    rows = [
        (date(2019, 1, 3), date(2019, 1, 10), {"own": 2, "peers": 1}),
        (date(2019, 12, 31), date(2020, 1, 8), {"own": 2, "peers": 5}),
        (date(2020, 2, 3), date(2020, 2, 10), {"own": 2, "peers": 0}),
    ]
    panel = {
        "contrasts": {"own": {"delta": 0, "pct": 0}},
        "yearly": [{"year": 2019, "omit": {"own": 2}}, {"year": 2020, "omit": {"own": 1}}],
    }
    assert compare(panel, rows, "own") == (0, 0, 1, 2)
    panel["yearly"][1]["omit"]["own"] = -1
    with pytest.raises(ValueError, match="omitting 2020"):
        compare(panel, rows, "own")


def test_rejects_changed_evidence_before_scoring(tmp_path):
    (tmp_path / "SHA256SUMS").write_text("bad  daily-loss.csv.gz\n", encoding="ascii")
    (tmp_path / "daily-loss.csv.gz").write_bytes(b"altered")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        list(read_panels(tmp_path))


def test_spaced_gains_use_each_offsets_paired_means_and_short_tail():
    # Rows 0, 2 and 4 form one path. Its relative gain is 1/6, not the mean
    # of individual percentage changes. Rows 1 and 3 form the shorter path.
    rows = [(i, i + 2, {"own": a, "peers": b}) for i, (a, b) in enumerate(
        [(1, 0), (1, 2), (2, 2), (3, 4), (3, 3)]
    )]
    assert spaced_gains(rows, 2, "own") == pytest.approx([100 / 6, -50])


@pytest.mark.parametrize("end", [1, 3])
def test_spaced_gains_reject_missing_or_overlapping_targets(end):
    scores = {"own": 2, "peers": 1}
    rows = [(0, end, scores), (1, 3, scores), (2, 4, scores)]
    with pytest.raises(ValueError, match="align"):
        spaced_gains(rows, 2, "own")


def test_spaced_gains_require_a_nonzero_reference_for_each_offset():
    rows = [(0, 2, {"own": 1, "peers": 2}), (1, 3, {"own": 0, "peers": 2})]
    with pytest.raises(ValueError, match="Zero baseline"):
        spaced_gains(rows, 2, "own")
    with pytest.raises(ValueError, match="horizon"):
        spaced_gains(rows, 3, "own")
