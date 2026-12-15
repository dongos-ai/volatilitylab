"""Synthetic controls have the same outcome path while the peers change."""

import numpy as np
import pandas as pd
import pytest

from src.data.synthetic import SYNTHETIC_LABEL
from src.industry.simulation import control_panels, run_controls


def test_matched_paths_and_distinct_peers() -> None:
    signal, null = control_panels(4)
    assert signal.shape == null.shape == (2000, 5)
    pd.testing.assert_frame_equal(control_panels(4)[0], signal, check_exact=True)
    pd.testing.assert_series_equal(signal.Target, null.Target, check_exact=True)
    assert not signal.Peer1.equals(null.Peer1)
    assert np.isfinite(signal).all().all() and (signal > -1).all().all()


def test_control_scores_are_labelled_and_reconciled() -> None:
    summary = run_controls(2, jobs=1)
    assert summary["data"] == SYNTHETIC_LABEL and summary["replications"] == 2
    assert len(summary["results"]) == 4
    for item in summary["results"]:
        assert item["horizon"] in [5, 20]
        assert item["scenario"] in ["signal", "null"]
        assert len(item["deltas"]) == 2
        assert item["positive"] == sum(d > 0 for d in item["deltas"])
        assert item["mean"] == pytest.approx(np.mean(item["deltas"]))
    with pytest.raises(ValueError):
        run_controls(0)
