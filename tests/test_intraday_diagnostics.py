import numpy as np
import pandas as pd
import pytest

from src.intraday import PLAN
from src.intraday.diagnostics import check_simulation, gain_identity, simulation, stale
from src.intraday.features import FEATURES, HOUR, design, targets
from src.intraday.walk import predict
from src.models.variance import VarianceFit
from tests.test_intraday_walk import hourly


def test_gain_identity_exact_even_when_forecasts_disagree():
    raw = np.array([0.01, 0.2, 1.8, 110.0])
    candidate = np.array([3.2, 0.19, 0.310, 2.4])
    y = np.array([0.05, 0.4, 1.7, 0.1])
    result = gain_identity(y, raw, candidate)
    assert result["penalty"] >= 0
    expected = np.mean(y / raw - y / candidate + np.log(raw / candidate))
    assert result["linear"] - result["penalty"] == pytest.approx(expected)
    assert gain_identity(y, raw, raw)["delta"] == 0


@pytest.mark.parametrize("h", [1, 6])
def test_extra_week_is_an_exact_refit(h):
    table = hourly()
    p, fits = predict(table, h, table.index[-1000])
    actual = stale(table, p, fits)
    t = p.index[-4]
    end = p.loc[t, "fit"] - 168 * HOUR - (1 + h) * HOUR
    X = design(table).loc[:, list(FEATURES["reversal"])]
    y = targets(table, h)
    f = VarianceFit.train(X.loc[:end].tail(4320).values, y.loc[:end].tail(4320).values, PLAN["alpha"])
    assert actual.loc[t, "old_reversal"] == pytest.approx(f.variance(X.loc[[t]].values)[0], rel=1e-12)
    assert pd.isna(actual.iloc[0]["old_reversal"])


def test_purged_simulation_excludes_exactly_five_shared_innovations(monkeypatch):
    from src.intraday import diagnostics

    captured = []
    original = diagnostics.scores

    def record(y, predictions):
        losses = original(y, predictions)
        captured.append(losses)
        return losses

    monkeypatch.setattr(diagnostics, "scores", record)
    row = diagnostics._trial(42001, 6)
    for label, i in (("null", 0), ("signal", 2)):
        diff = captured[i] - captured[i + 1]
        assert len(diff) == 1440
        assert row[label + "_gain"] == pytest.approx(diff.mean(), abs=1e-14)
        assert row[label + "_purged_gain"] == pytest.approx(diff[5:].mean(), abs=1e-14)
        assert abs(diff[5:].mean() - diff[4:].mean()) > 1e-12


def test_signal_and_null_are_controlled():
    data = simulation(3)
    check_simulation(data, 3)
    for r in data["trials"]:
        assert r["strength"] < 0
        assert r["signal_coef"] < r["null_coef"]
        if r["h"] == 1:
            for label in ("null", "signal"):
                assert r[label + "_purged_gain"] == r[label + "_gain"]
    data["trials"][0]["signal_coef"] = 20
    with pytest.raises(ValueError):
        check_simulation(data, 3)
