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


def test_oracle_matches_one_day_state_and_gaussian_quadrature() -> None:
    from src.industry.simulation import oracle_variance

    s = np.array([0.2, 0.7, -0.5])
    innovation = np.array([1.0, 0.0, -0.9])
    known = oracle_variance(s, 1, innovation)
    np.testing.assert_allclose(known, 252 * 1e-4 * np.exp(0.88 * s - 0.55 * innovation))
    # Integrate out the first extra piece of information, u_t, independently.
    nodes, weights = np.polynomial.hermite.hermgauss(32)
    for h in [1, 5, 20]:
        conditional = [oracle_variance(s, h, np.full_like(s, np.sqrt(2) * z)) for z in nodes]
        expectation = np.average(conditional, axis=0, weights=weights)
        np.testing.assert_allclose(oracle_variance(s, h), expectation, rtol=1e-13)
    with pytest.raises(ValueError):
        oracle_variance(s, 0)
