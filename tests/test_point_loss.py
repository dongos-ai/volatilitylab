"""Check both point decisions on the same observations and exercise the stand-alone example."""

import re
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from scripts import point_loss as audit


def test_the_first_published_forecast_runs_with_only_the_standard_library():
    doc = (audit.STUDY / "point-loss.md").read_text(encoding="utf-8")
    code = doc.split("```python\n", 1)[1].split("```", 1)[0]
    result = subprocess.run(
        [sys.executable, "-I", "-S", "-"],
        cwd=audit.STUDY.parents[1],
        input=code,
        capture_output=True,
        check=True,
        text=True,
    )
    assert result.stdout == doc.split("```text\n", 1)[1].split("```", 1)[0]
    assert "0.035990" in result.stdout


def test_small_wins_can_hide_a_large_loss():
    # The squared median is 1, the fitted variance is 4. Only the last target is large.
    y = np.array([1.0, 1.0, 1.0, 16.0])
    row = audit.score(y, np.full(4, 4.0), np.ones(4))
    assert row["mae_root_pp"] == 125
    assert row["mae_median_pp"] == 75
    assert row["n"] == row["lower"] == 4
    assert (row["wins"], row["losses"]) == (3, 1)
    expected = (y - 1 - np.log(y)) - (y / 4 - 1 - np.log(y / 4))
    assert row["saved"] == pytest.approx(-expected[:3].sum())
    assert row["added"] == pytest.approx(expected[-1])
    assert row["qlike_median"] > row["qlike_direct"]


def test_ties_and_a_median_above_the_root():
    row = audit.score(np.array([4.0, 16.0]), np.array([4.0, 4.0]), np.array([2.0, 4.0]))
    assert (row["wins"], row["losses"], row["lower"]) == (1, 0, 0)
    assert row["qlike_median"] == 0 and row["added"] == 0


@pytest.mark.parametrize("bad", [np.nan, np.inf, -1, 0])
@pytest.mark.parametrize("i", range(3))
def test_dont_drop_or_floor_invalid_rows(bad, i):
    args = [np.ones(2) for _ in range(3)]
    args[i][1] = bad
    with pytest.raises(ValueError):
        audit.score(*args)


def test_target_dates_include_the_information_gap_and_preserve_exclusions():
    dates = ["2023-01-01", "2023-01-03"]
    cuts = audit.cutoffs(dates)
    expected = pd.date_range("2022-12-31 23:00", periods=24, freq="h", tz="UTC")
    assert cuts.equals(expected.append(expected + pd.Timedelta(days=2)))


@pytest.mark.parametrize("column", ["mae_root_pp", "mae_median_pp", "qlike_median", "added", "wins", "model"])
def test_catch_a_corrupted_aggregate(column):
    evidence = audit.read()
    bad = evidence.copy()
    bad.loc[0, column] = "other" if column == "model" else bad.loc[0, column] + 1
    with pytest.raises(ValueError):
        audit.reconcile(bad)


def test_loss_totals_can_agree_after_an_edit_but_the_digest_must_change(tmp_path, monkeypatch):
    frame = audit.read()
    frame.loc[0, ["saved", "added"]] += 1
    audit.reconcile(frame)
    f = tmp_path / "edited.csv"
    frame.to_csv(f, index=False)
    monkeypatch.setattr(audit, "FILE", f)
    with pytest.raises(ValueError, match="digest"):
        audit.read()


def test_public_table_and_article():
    frame = audit.read()
    audit.reconcile(frame)
    assert len(frame) == 24
    assert (frame.lower == frame.n).all()
    assert (2 * frame.wins > frame.n).all()
    assert (frame.qlike_direct < frame.qlike_median).all()
    assert (frame.mae_median_pp < frame.mae_root_pp).all()
    assert (frame.wins + frame.losses == frame.n).all()
    assert frame.n.sum() == 1_626_624
    doc = (audit.STUDY / "point-loss.md").read_text(encoding="utf-8")
    rows = re.findall(r"^\| (2023–25|2026) \| (1|6) \| (.+?) \|$", doc, re.MULTILINE)
    expected = []
    for row in frame.itertuples():
        if row.model != "reversal":
            continue
        cells = [
            f"{row.mae_root_pp:.3f}",
            f"{row.mae_median_pp:.3f}",
            f"{row.qlike_direct:.6f}",
            f"{row.qlike_median:.6f}",
            f"{100 * row.wins / row.n:.2f}%",
            f"{row.saved:,.2f}",
            f"{row.added:,.2f}",
        ]
        expected.append(
            ("2023–25" if row.period == "primary" else "2026", str(row.horizon), " | ".join(cells))
        )
    assert expected == rows
    for fractions in (
        1 - frame.mae_median_pp / frame.mae_root_pp,
        frame.wins / frame.n,
        frame.qlike_median / frame.qlike_direct - 1,
    ):
        assert f"{fractions.min():.2%} to {fractions.max():.2%}" in doc
    example = frame.query("model == 'reversal' and horizon == 1 and period == 'primary'").iloc[0]
    for metric in (
        f"{1 - example.mae_median_pp / example.mae_root_pp:.2%}",
        f"{example.qlike_median / example.qlike_direct - 1:.2%}",
        f"{example.wins:,} wins saved {example.saved / example.wins:.3f}",
        f"{example.losses:,} losses added {example.added / example.losses:.3f}",
    ):
        assert metric in doc
