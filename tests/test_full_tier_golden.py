"""Regression checks for full-history synthetic runs.

Windows retains the original 17-digit SHA-256 checks. The portable reference uses macOS arm64
(d478b78, requirements-lock.txt), with separate values for two Linux x86-64 interval
refits and five roundoff cash balances measured on the unmodified release (3d87b27).
See scripts/check_platform.py for the additional same-runtime comparison. full_tier_portable.json.gz maps each table name to its CSV from
_csv() below. The two runs share their 20-session tables but use different importance tables.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import platform
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from src.config import ResearchConfig
from src.pipeline import run_research

FIXTURES = Path(__file__).parent / "fixtures"
GOLDEN = json.loads((FIXTURES / "full_tier_golden.json").read_text(encoding="utf-8"))["cases"]


def _csv(frame: pd.DataFrame) -> str:
    return frame.to_csv(float_format="%.17g", lineterminator="\n")


def _read(csv: str) -> pd.DataFrame:
    return pd.read_csv(io.StringIO(csv), index_col=0, float_precision="round_trip")


def _reference(name: str, tables: dict[str, str], *, linux_x86: bool) -> pd.DataFrame:
    """Choose reference cells solely by platform, before looking at any actual value."""
    expected = _read(tables[name])
    if linux_x86:
        source = FIXTURES / "full_tier_linux_x86_64.json"
        differences = json.loads(source.read_text(encoding="utf-8"))["tables"]
        for field, rows in differences.get(name, {}).items():
            expected.loc[list(rows), field] = list(rows.values())
    return expected


@pytest.mark.slow
@pytest.mark.parametrize("horizon", [20, 5])
def test_full_tier_outputs_are_unchanged(horizon: int) -> None:
    expected = GOLDEN[f"synthetic_spy_h{horizon}"]
    cfg = ResearchConfig().with_updates(
        data={"mode": "synthetic", "ticker": "SPY", "start": "2016-01-01", "end": "2026-09-29"}, horizon=horizon)
    r = run_research(cfg, today=date(2026, 9, 29))
    assert getattr(r, "tier", "full") == "full"
    assert r.data_meta.snapshot_hash == expected["snapshot_hash"]
    assert len(r.prices) == expected["n_sessions"]
    assert set(r.backtest.net) == set(expected["equity"])
    assert set(r.forecasts) == {int(k.removeprefix("latest_h")) for k in expected if k.startswith("latest_h")}

    portable = sys.platform != "win32"
    if portable:
        with gzip.open(FIXTURES / "full_tier_portable.json.gz", "rt", encoding="utf-8") as f:
            tables = json.load(f)

    def check(name: str, frame: pd.DataFrame, digest: str) -> None:
        actual = _csv(frame)
        if portable:
            # Compare the same serialized cells as the reference fingerprints, including
            # dates, column order, labels and verdicts. Integer and string fields are exact.
            linux_x86 = sys.platform == "linux" and platform.machine().lower() in {"x86_64", "amd64"}
            reference = _reference(name, tables, linux_x86=linux_x86)
            pd.testing.assert_frame_equal(_read(actual), reference, obj=name, rtol=1e-10, atol=1e-12)
        else:
            assert hashlib.sha256(actual.encode()).hexdigest() == digest, name

    for hh, wf in r.forecasts.items():
        cols = ["y_true", "pred_ml", "pred_hist", "pred_ewma", "lower", "upper"]
        check(f"predictions_h{hh}", wf.predictions[cols], expected[f"predictions_h{hh}"])
        latest = [wf.latest.point, wf.latest.lower, wf.latest.upper]
        reference = expected[f"latest_h{hh}"]
        if portable:
            assert latest == pytest.approx(reference, abs=1e-12, rel=0)
        else:
            assert latest == reference
        for field in ("holdout_losses", "holdout_comparison"):
            key = f"{field}_h{hh}"
            check(key, getattr(r.evaluations[hh], field), expected[key])
    check("regime_probabilities", r.regimes.probabilities, expected["regime_probabilities"])
    importance = r.importance.table[["feature", "mean_increase", "std_increase"]]
    check(f"{horizon}/importance", importance, expected["importance"])
    for strategy, result in r.backtest.net.items():
        cols = ["equity", "weight", "cash", "shares"]
        check(f"equity_{strategy}", result.daily[cols], expected["equity"][strategy])
    check("metrics_net", r.backtest.metrics_net, expected["metrics_net"])


def test_linux_reference_is_limited_to_two_previous_interval_blocks_and_roundoff_cash():
    """Never replace point estimates, dates or other holdout results with the Linux reference."""
    with gzip.open(FIXTURES / "full_tier_portable.json.gz", "rt", encoding="utf-8") as f:
        tables = json.load(f)
    linux = json.loads((FIXTURES / "full_tier_linux_x86_64.json").read_text(encoding="utf-8"))
    assert linux["base_commit"] == "3d87b276db5949c21751bbd998939c72f5d95312"
    assert set(linux["tables"]) == {"predictions_h5", "equity_vt_hist"}
    for name, cols, changed_rows in [
        ("predictions_h5", {"lower", "upper"}, slice(588, 630)),
        ("equity_vt_hist", {"cash"}, slice(128, 133)),
    ]:
        old = _read(tables[name])
        new = _reference(name, tables, linux_x86=True)
        assert set(linux["tables"][name]) == cols
        assert new.index.equals(old.index) and new.columns.equals(old.columns)
        pd.testing.assert_frame_equal(new.drop(columns=list(cols)), old.drop(columns=list(cols)), check_exact=True)
        for field in cols:
            assert new.index[new[field] != old[field]].equals(old.index[changed_rows])
        if name == "equity_vt_hist":
            assert new.cash.iloc[changed_rows].eq(0).all()
            assert old.cash.iloc[changed_rows].abs().max() < 4e-12
        else:
            # Each interval comes from its companion model's log-residual quantiles.
            for start in (588, 609):
                block = new.iloc[start:start + 21]
                for bound in ("lower", "upper"):
                    assert (block[bound] / block.pred_ml).std() < 2e-11
            broken = new.copy()
            broken.iloc[589, broken.columns.get_loc("lower")] += 0.00001
            with pytest.raises(AssertionError):
                pd.testing.assert_frame_equal(broken, new, rtol=1e-10, atol=1e-12)
