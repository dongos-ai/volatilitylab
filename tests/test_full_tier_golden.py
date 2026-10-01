"""Full-history ("full" tier) analyses must stay bit-identical.

tests/fixtures/full_tier_golden.json holds SHA-256 fingerprints of the pipeline's outputs for a
fixed synthetic run, recorded before the analysis-tier change. Any change to the numbers a full
analysis produces (forecasts, intervals, evaluation tables, regimes, importance, backtest) fails
this test.
"""

from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path

import pytest

from src.config import ResearchConfig
from src.pipeline import run_research

GOLDEN = json.loads((Path(__file__).parent / "fixtures" / "full_tier_golden.json").read_text(encoding="utf-8"))["cases"]


def _h(frame) -> str:
    return hashlib.sha256(frame.to_csv(float_format="%.17g", lineterminator="\n").encode()).hexdigest()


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
    for hh, wf in r.forecasts.items():
        assert _h(wf.predictions[["y_true", "pred_ml", "pred_hist", "pred_ewma", "lower", "upper"]]) == expected[f"predictions_h{hh}"]
        assert [wf.latest.point, wf.latest.lower, wf.latest.upper] == expected[f"latest_h{hh}"]
        assert _h(r.evaluations[hh].holdout_losses) == expected[f"holdout_losses_h{hh}"]
        assert _h(r.evaluations[hh].holdout_comparison) == expected[f"holdout_comparison_h{hh}"]
    assert _h(r.regimes.probabilities) == expected["regime_probabilities"]
    assert _h(r.importance.table[["feature", "mean_increase", "std_increase"]]) == expected["importance"]
    assert {k: _h(v.daily[["equity", "weight", "cash", "shares"]]) for k, v in r.backtest.net.items()} == expected["equity"]
    assert _h(r.backtest.metrics_net) == expected["metrics_net"]
