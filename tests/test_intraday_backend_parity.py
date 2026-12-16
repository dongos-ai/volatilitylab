"""A matching mean must not hide a per-cutoff disagreement between the native and vector paths."""

import numpy as np
import pandas as pd
import pytest

from scripts.audit_intraday import Comparisons
from scripts.compare_backends import compare_panel
from src.intraday import MODELS
from src.intraday.evaluate import QUANTILE_COLUMNS
from src.intraday.walk import last_refit


@pytest.fixture
def sample():
    index = pd.date_range("2024-01-06T21:00Z", periods=8, freq="h")
    x = pd.DataFrame(0.4, index=index, columns=[*MODELS, "y", "y5", *QUANTILE_COLUMNS])
    x["fit"] = last_refit(index)
    x["state"] = "ordinary"
    x.loc[index[:2], QUANTILE_COLUMNS] = np.nan
    x.loc[index[-1], ["y", "y5"]] = np.nan
    return x


def test_comparison_counts_only_finite_values_and_reports_roundoff(sample):
    other = sample.copy()
    other.loc[other.index[1], "controls"] += 1e-13
    errors = Comparisons()
    compare_panel(sample, other, "example", errors)
    assert errors.metrics["variance"]["n"] == 8 * len(MODELS)
    assert errors.metrics["variance"]["max_abs"] == pytest.approx(1e-13, abs=1e-16)
    assert errors.metrics["quantile"]["n"] == 6 * len(QUANTILE_COLUMNS)
    assert errors.metrics["outcome"]["n"] == 14


@pytest.mark.parametrize("defect", ["offset", "calendar", "mask", "state", "fit", "quantile", "outcome"])
def test_comparison_catches_shifted_values_and_changed_eligibility(sample, defect):
    other = sample.copy()
    t = other.index[4]
    if defect == "offset":
        # Equal and opposite errors in the same model, leaving its mean unchanged.
        other.loc[other.index[3:5], "reversal"] = [0.3, 0.5]
    elif defect == "calendar":
        other.index += pd.Timedelta(hours=1)
    elif defect == "mask":
        other.loc[t, list(MODELS)] = np.nan
    elif defect == "state":
        other.loc[t, "state"] = "high"
    elif defect == "fit":
        other.loc[t, "fit"] -= pd.Timedelta(days=7)
    elif defect == "quantile":
        other.loc[t, QUANTILE_COLUMNS[-1]] += 0.01
    else:
        other.loc[t, "y5"] = 0.5
    with pytest.raises(ValueError):
        compare_panel(sample, other, "example", Comparisons())


def test_native_run_cannot_silently_use_the_reference_backend(tmp_path, monkeypatch):
    import json

    from scripts import compare_backends as compare

    library = tmp_path / "lib.so"
    library.write_bytes(b"test library identity")
    monkeypatch.setattr(compare, "compile_engine", lambda _: library)
    monkeypatch.setattr(compare, "integrity", lambda _: None)
    runs = []

    def mislabeled(cache, out, backend=None):
        path = out / str(len(runs))
        path.mkdir()
        runs.append(path)
        (path / "manifest.json").write_text(json.dumps({"backend": "numpy", "library_sha256": None}))
        return path

    monkeypatch.setattr(compare, "fit", mislabeled)
    with pytest.raises(ValueError, match="backend identity"):
        compare.paired_run(tmp_path)
    assert len(runs) == 2
    assert not any(folder.exists() for folder in runs)
