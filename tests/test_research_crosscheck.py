"""The deliberately direct cross-check never delegates resampling to the main estimator."""

import numpy as np
import pandas as pd
import pytest

from scripts.check_inference import audit_scale_path, check_family, direct_means
from src.evaluation.paired import circular_means


@pytest.mark.parametrize("n,b", [(21, 1), (43, 42), (44, 22), (45, 45), (46, 11)])
def test_direct_indices_and_prefix_aggregation_match(n, b):
    x = np.random.default_rng(68).normal(size=(n, 3))
    np.testing.assert_allclose(direct_means(x, b, 303, 41), circular_means(x, b, 303, 41), atol=1e-14)


def test_ordered_holm_replay_handles_ties_and_detects_a_changed_conclusion():
    check_family([(0.3, 0.3), (0.01, 0.04), (0.01, 0.04), (0.08, 0.16)])
    with pytest.raises(AssertionError):
        check_family([(0.3, 0.3), (0.01, 0.01), (0.01, 0.04), (0.08, 0.16)])


def test_reference_path_uses_raw_ratios_and_respects_first_available_label():
    sample = pd.DataFrame({"actual": [1.0, 2.0, 1.0, 1.0, 2.0, 3.0, 2.0], "m": [1.0] * 7})
    result = audit_scale_path(sample, "m", 2, 3, 4)
    q = np.array([2.0, 2.0, 2.0])
    target = np.array([2.0, 3.0, 2.0])
    ratio = target**2 / q
    np.testing.assert_allclose(result[:, 0], ratio - np.log(ratio) - 1)
    np.testing.assert_allclose(result[:, 1], abs(target - np.sqrt(q)) * 100)
    np.testing.assert_allclose(result[:, 2], target**2)
    np.testing.assert_allclose(result[:, 3], q)
