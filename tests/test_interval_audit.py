"""The post hoc comparison must preserve cutoffs, paired cases and date weights."""

import json

import numpy as np
import pandas as pd
import pytest

from scripts import interval_audit as audit


def test_proper_interval_score_includes_both_tails_and_closed_endpoints():
    y = np.array([5, 10, 15, 20, 40], float)
    result = audit.metrics(y, np.full(5, 10.0), np.full(5, 20.0))
    np.testing.assert_array_equal(result["covered"], [0, 1, 1, 1, 0])
    np.testing.assert_array_equal(result["below"], [50, 0, 0, 0, 0])
    np.testing.assert_array_equal(result["above"], [0, 0, 0, 0, 200])
    np.testing.assert_allclose(10 * (result["pin10"] + result["pin90"]), [60, 10, 10, 10, 210])
    with pytest.raises(ValueError, match="endpoints"):
        audit.metrics(y, y + 1, y)


@pytest.mark.parametrize("h", [1, 6])
def test_history_removes_missing_forecasts_without_reaching_back_or_using_immature_y(h):
    n = 1504
    y = np.linspace(0.01, 1.0, n)
    y[74] = np.nan
    scale = np.linspace(0.7, 0.5, n)
    scale[67:78] = np.nan
    p = pd.DataFrame(
        {"y": y, "reversal": scale, "har": scale**2},
        index=pd.date_range("2025-01-01", tz="UTC", periods=n, freq="h"),
    )
    # Independent literal windows, including the inclusive end at the latest maturity.
    for model in ("har", "reversal", "unconditional"):
        point = np.ones(n) if model == "unconditional" else p[model].to_numpy()
        estimates = np.full((n, 2), np.nan)
        for i in range(960 + h, n):
            history = slice(max(0, i - h - 1440), i - h)
            values = y[history] / point[history]
            if np.isfinite(values).sum() >= 960:
                estimates[i] = np.sqrt(point[i] * np.nanquantile(values, [0.1, 0.9]))
        p[model + "_q10"], p[model + "_q90"] = estimates.T
    bands, extra = audit.bands(p, h)
    assert extra.iloc[-1] == 10
    window = slice(n - 1 - h - 1440, n - 1 - h)
    reference = np.sqrt(np.nanquantile(y[window][np.isfinite(scale[window])], [0.1, 0.9]))
    np.testing.assert_allclose([x.iloc[-1] for x in bands["matched"]], reference)
    p.iloc[-h - 1 :, 0] *= 1e6
    shifted, _ = audit.bands(p, h)
    for k in audit.MODELS:
        np.testing.assert_equal(np.asarray(shifted[k]), np.asarray(bands[k]))
    p.iloc[-h - 2, 0] *= 1e-10
    with pytest.raises(ValueError, match="saved quantile"):
        audit.bands(p, h)
    with pytest.raises(ValueError, match="cutoff grid"):
        audit.bands(p.drop(p.index[35]), h)


def test_common_circular_draws_pool_case_totals_before_dividing():
    count = np.array([0, 3, 1, 20, 4, 6, 0, 4, 1, 10, 12], float)
    value = np.arange(len(count)) * count
    totals = np.stack((np.column_stack((count, value)), np.column_stack((count, -value))), axis=1)
    obs, bounds = audit.intervals(totals, draws=509, block=4)
    rng = np.random.default_rng(audit.SEED)
    sampled = []
    for _ in range(509):
        indices = [int(k + j) % len(count) for k in rng.integers(len(count), size=3) for j in range(4)][
            : len(count)
        ]
        sampled.append(value[indices].sum() / count[indices].sum())
    target = value.sum() / count.sum()
    expected = 2 * target - np.quantile(sampled, [0.975, 0.025])
    np.testing.assert_allclose(obs[:, 0], [target, -target])
    np.testing.assert_allclose(bounds[0, 0], expected)
    np.testing.assert_allclose(bounds[1, 0], -expected[::-1])
    with pytest.raises(ValueError, match="empty group"):
        audit.intervals(totals * 0, draws=50, block=4)


def test_daily_sufficient_statistics_reject_broken_gaps_counts_and_score_identity(tmp_path):
    cal = pd.DataFrame(
        {"date": ["2025-01-01", "2025-01-02"], "period": "primary", "horizon": 1, "included": [True, False]}
    )
    d = pd.DataFrame(index=audit.daily_index(cal))
    d["n"] = [8, 88, 0, 0]
    d["extra_cases"] = d["max_extra"] = 0
    for key in audit.MODELS:
        for suffix, value in zip(audit.TOTALS, (1, 20, 0, 0, 1, 1), strict=True):
            d[key + "_" + suffix] = value * d.n
    path = tmp_path / "daily.csv.gz"
    d.to_csv(path)
    audit.load_daily(path, cal)
    for i, col, amount in [
        (0, "n", 1),
        (0, "max_extra", 481),
        (2, "reversal_width", 10),
        (1, "har_covered", -1),
        (0, "matched_width", 1),
        (1, "reversal_pin90", 1),
    ]:
        changed = d.copy()
        changed.iloc[i, changed.columns.get_loc(col)] += amount
        changed.to_csv(path)
        with pytest.raises(ValueError):
            audit.load_daily(path, cal)


def test_offline_packet_reproduces_and_reconciles_with_published_endpoint_losses(monkeypatch):
    monkeypatch.setattr("socket.socket.connect", lambda *_: pytest.fail("network during offline audit"))
    assert audit.main([]) == 0
    summary = json.loads((audit.FOLDER / "summary.json").read_bytes())
    assert summary["post_hoc"]
    original, _ = audit.sources()
    for period, panels in summary["periods"].items():
        for h, results in panels.items():
            for state, data in results.items():
                panel = original[period]["panels"][h]
                old = panel["distributions"] if state == "all" else panel["by_state"][state]
                for model in ("reversal", "har", "unconditional"):
                    costs = old[model]["pinball"]
                    expected = 10 * (costs["q10"] + costs["q90"])
                    assert data["models"][model]["score_pp"] == pytest.approx(expected)
                if period == "transport":
                    assert data["extra_cases"] == 0
                    assert data["models"]["unconditional"] == data["models"]["matched"]
                for key, gap in data["score_gaps"].items():
                    expected = data["models"][key]["score_pp"] - data["models"]["reversal"]["score_pp"]
                    assert gap["mean_pp"] == pytest.approx(expected, abs=1e-10)
    with pytest.raises(SystemExit):
        audit.main(["--out", str(audit.FOLDER)])
