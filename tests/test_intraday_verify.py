"""The offline proof is more than checksums. Try plausible, deliberately resealed revisions."""

from __future__ import annotations

import copy
import shutil
from pathlib import Path

import pytest

from scripts.run_intraday import main
from src.intraday import STUDY, encode
from src.intraday.study import REFERENCE, private
from src.intraday.verify import (
    _panel,
    checksums,
    compare,
    match,
    read_daily,
    read_json,
    verify,
    verify_summary,
)


@pytest.fixture(scope="module")
def public():
    return read_json(REFERENCE / "summary.json"), read_daily(REFERENCE / "daily.csv.gz")


def test_verified_report_without_downloads(monkeypatch, capsys):
    monkeypatch.setattr("socket.socket.connect", lambda *args: pytest.fail("unexpected network access"))
    assert main(["verify"]) == 0
    output = capsys.readouterr().out
    assert "tape and benchmark verified" in output
    assert output.count("1.0000") == 4


def test_fixed_manifest_disallows_missing_files_or_extra_disclosures(tmp_path):
    root = tmp_path / "copy"
    shutil.copytree(REFERENCE, root)
    (root / "extra.csv").write_text("private")
    with pytest.raises(ValueError, match="inventory"):
        verify(root)
    (root / "extra.csv").unlink()
    (root / "SHA256SUMS").write_bytes(b"")
    with pytest.raises(ValueError, match="SHA256SUMS"):
        verify(root)
    (root / "native.json").unlink()
    with pytest.raises(ValueError, match="inventory"):
        verify(root)


def test_resealed_report_does_not_override_observed_inference(tmp_path, public):
    root = tmp_path / "copy"
    shutil.copytree(REFERENCE, root)
    broken = copy.deepcopy(public[0])
    broken["periods"]["primary"]["panels"]["1"]["contrasts"]["controls"]["adjusted_p"] = 0.01
    (root / "summary.json").write_bytes(encode(broken))
    (root / "SHA256SUMS").write_bytes(checksums(root))
    with pytest.raises(ValueError, match="block inference"):
        verify(root)
    with pytest.raises(ValueError, match="adjusted_p"):
        compare(root)


@pytest.mark.parametrize(
    "path",
    [
        "markets.BTCUSDT.n",
        "offsets.1.n",
        "exclude_market.XRPUSDT.means.har",
        "states.high.means.reversal",
        "exclude_year.2024.n",
        "five_minute.deltas.jump",
        "weekly.controls.wins",
        "omit_day.jump.max",
        "decomposition.jump.linear",
        "distributions.jump.coverage.90.width_pp",
        "by_state.high.har.hit.q05",
        "distributions.unconditional.coverage.80.rate",
        "distributions.har.pinball.q25",
        "stale.gains.controls",
        "coefficients.ETHUSDT.count",
    ],
)
def test_subgroup_coverage_contrast_and_fit_must_reconcile(public, path):
    summary, d = public
    original = summary["periods"]["primary"]["panels"]["6"]
    p = copy.deepcopy(original)
    ref = p
    *fields, last = path.split(".")
    for k in fields:
        ref = ref[k]
    ref[last] += 1
    day = d[(d.period == "primary") & d.included & (d.horizon == 6)].set_index("date")
    with pytest.raises(ValueError):
        _panel(p, day[list(p["means"])], 6, original["contrasts"], 157)


def test_changed_calendar_preserving_total_date_count_is_rejected(public):
    summary, d = public
    day = d.copy()
    day.loc[day.date == day.date.min(), "date"] = day.date.max()
    with pytest.raises(ValueError, match="daily scores"):
        verify_summary(summary, day)


@pytest.mark.parametrize(
    ("actual", "expected"),
    [
        (True, 1),
        (1, True),
        (0.5, float("inf")),
        (float("nan"), 0.5),
        ([3, 4], [3]),
        ({"a": 2}, {"a": 2, "b": None}),
    ],
)
def test_types_missingness_and_shape_are_checked_even_for_private_replays(actual, expected):
    with pytest.raises(ValueError):
        match(actual, expected, replay=True)


def test_replay_checks_calendar_and_value_against_public_daily_scores(tmp_path, public):
    shutil.copytree(REFERENCE, tmp_path / "run")
    report = tmp_path / "run"
    compare(report)
    day = public[1].copy()
    day.loc[0, "jump"] += 0.01
    path = report / "daily.csv.gz"
    day.to_csv(path, index=False, date_format="%Y-%m-%d")
    with pytest.raises(ValueError, match="replayed losses"):
        compare(report)
    day.loc[0, "included"] = False
    day.to_csv(path, index=False, date_format="%Y-%m-%d")
    with pytest.raises(ValueError, match="calendar"):
        compare(report)


def test_private_output_never_published_even_through_symlink(tmp_path):
    (tmp_path / "alias").symlink_to(STUDY, target_is_directory=True)
    for root in (STUDY, STUDY / "forward", REFERENCE, tmp_path / "alias" / "raw"):
        with pytest.raises(ValueError, match="outside"):
            private(root)
    assert private(tmp_path / "my-study") == Path(tmp_path / "my-study").resolve()
