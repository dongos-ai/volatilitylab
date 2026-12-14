"""Regression checks for full-history synthetic runs.

Windows retains the original 17-digit SHA-256 checks. Other math libraries can differ in
the last bits, so compare every cell with the pre-change output on macOS arm64 (d478b78,
requirements-lock.txt). full_tier_portable.json.gz maps each table name to its CSV from
_csv() below. The two runs share their 20-session tables but use different importance tables.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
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
            pd.testing.assert_frame_equal(_read(actual), _read(tables[name]), obj=name, rtol=1e-10, atol=1e-12)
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
