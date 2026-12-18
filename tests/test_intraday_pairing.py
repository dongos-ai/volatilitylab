"""Same-shock effects need two shocks, the correct window, and a fixed denominator."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from scripts import audit_pairing, pairing
from src.intraday import pairing as core


def test_separate_matches_direct_weighted_covariance():
    rng = np.random.default_rng(3)
    raw = rng.uniform(size=(20, 8))
    w = raw / raw.sum(axis=1, keepdims=True) * rng.uniform(size=(20, 1))
    p, a = rng.uniform(size=(2, *w.shape))
    mass = w.sum(axis=1)
    reversal = (w * p * a).sum(axis=1)
    product, covariance = core.separate(mass, (w * p).sum(axis=1), (w * a).sum(axis=1), reversal)
    indirect = []
    for weights, x, y in zip(w, p, a, strict=True):
        indirect.append(weights.sum() * np.cov(x, y, aweights=weights, ddof=0)[0, 1])
    np.testing.assert_allclose(covariance, indirect, atol=1e-15)
    np.testing.assert_allclose(product + covariance, reversal, atol=1e-15)
    assert (covariance < 0).any() and (covariance > 0).any()


def test_fixing_marginals_can_flip_the_covariance_without_changing_product():
    # Two equally weighted shocks. Pair high pressure with a high or a low unwind.
    masses = np.array([0, 0.4, 0.6, 0.6, np.nan])
    product, k = core.separate(masses, masses * 0.5, masses * 0.5, np.array([0, 0.1, 0.3, 0, np.nan]))
    np.testing.assert_allclose(product, [0, 0.1, 0.15, 0.15, np.nan])
    np.testing.assert_allclose(k, [0, 0, 0.15, -0.15, np.nan], atol=1e-16)
    x = np.zeros((len(masses), 18))
    x[:, 13:16] = np.column_stack((masses, masses * 0.5, masses * 0.5))
    x[:, -1] = product + k
    _, _, independent, split = audit_pairing.designs(x)
    np.testing.assert_allclose(independent[:-1, -1], product[:-1])
    np.testing.assert_allclose(split[:-1, -1], k[:-1], atol=1e-16)


def test_cutoff_excludes_old_boundary_and_unmatured_label():
    hours = pd.date_range("2022-01-01", periods=4322, tz="UTC", freq="h")
    good = np.full(len(hours), True)
    good[110] = False
    train = core.eligible(hours, good, hours[-2])
    assert train[0] == 1 and train[-1] == 4320 and len(train) == 4319 and 110 not in train
    with pytest.raises(ValueError, match="short pairing"):
        core.eligible(hours, good, hours[-4])
    with pytest.raises(ValueError, match="too few"):
        core.eligible(hours, ~good, hours[-2])


def test_weekly_reset_uses_hour_before_target_and_spans_period_boundary():
    d = pairing.read_daily(pairing.REFERENCE / "daily.csv.gz")
    grid = core.calendar(d, 1)
    assert grid.refit.iloc[0] == pd.Timestamp("2022-12-25", tz="UTC")
    assert grid.refit.iloc[1] == pd.Timestamp("2023-01-01", tz="UTC")
    assert (grid.refit <= grid.cutoff).all()
    assert (grid.cutoff < grid.refit + pd.Timedelta(days=7)).all()
    # The first quarter in 2026 starts on a Thursday, using the preceding Sunday.
    assert grid[grid.period == "transport"].refit.iloc[0] == pd.Timestamp("2025-12-28", tz="UTC")
    pd.testing.assert_series_equal(grid.cutoff, audit_pairing.scored_starts().origin, check_names=False)


def test_fixed_coefficients_use_training_center_and_original_scale():
    fit = SimpleNamespace(center=[0.4], scale=[0.1], slopes=[-0.3])
    c = np.array([0.7, 0.5])
    r = np.array([0.4, 0.5])
    p = np.array([0.1, 0.5])
    full = np.exp(-1 - 0.3 * (r - 0.4) / 0.1)
    out = core.substitutes(c, full, r, p, fit)
    np.testing.assert_allclose(out["neutral"], np.exp(-1))
    np.testing.assert_allclose(out["inserted"], c * np.exp(-0.3 * (r - 0.4) / 0.1))
    np.testing.assert_allclose(out["substituted"], np.exp(-1 - 0.3 * (p - 0.4) / 0.1))
    assert out["substituted"][1] == full[1]


def test_group_contributions_are_not_equal_weighted_percentages():
    data = pd.DataFrame({name: [1.0, 2.0] for name in core.LOSSES})
    data = data.assign(n=1, zero=0, one=0, many=1, slope=[-0.1, 0.0], reversal=[1.5, 1.5])
    record = pairing.partition(data)
    assert record["negative"]["gain"] == -50
    assert record["nonnegative"]["gain"] == 25
    assert record["reversal_vs_controls"] == 0
    assert record["negative"]["contribution_pp"] == pytest.approx(-100 / 6)
    assert record["nonnegative"]["contribution_pp"] == pytest.approx(100 / 6)
    assert pairing.partition(data.iloc[:1])["nonnegative"]["gain"] is None


def test_weekly_file_accounts_for_all_horizons_and_recovers_published_results():
    d, record = pairing.verify(pairing.PUBLIC)
    assert len(d) == 1656
    assert d.n.sum() == 271104
    for period in record["periods"].values():
        for row in period.values():
            for q in (row, *row["markets"].values()):
                groups = [q["negative"], q["nonnegative"]]
                assert sum(g["n"] for g in groups) == q["n"]
                assert sum(g["contribution_pp"] for g in groups) == pytest.approx(
                    q["reversal_vs_controls"], abs=1e-11
                )


@pytest.mark.parametrize("failure", ["calendar", "shake", "slope", "loss", "cross", "nan", "duplicate"])
def test_refuse_inconsistent_refits(failure):
    d = pd.read_csv(pairing.PUBLIC / pairing.DATA, parse_dates=["refit"], float_precision="round_trip")
    if failure == "calendar":
        d = d.iloc[1:]
    if failure == "shake":
        d.loc[0, "many"] += 1
    if failure == "slope":
        d.loc[d.refit == pd.Timestamp("2023-01-01", tz="UTC"), "slope"] = 42
        d.loc[d.asset == "BTCUSDT", "slope"] = 1.0
    if failure == "loss":
        d.loc[1, "controls"] += 2.0
    if failure == "cross":
        d.loc[0, ["one", "many"]] = [1, 0]
    if failure == "nan":
        d.loc[10, "split"] = np.nan
    if failure == "duplicate":
        d = pd.concat([d, d.iloc[:1]], ignore_index=True)
    with pytest.raises(ValueError, match="invalid intraday evidence"):
        pairing.summary(d)


def test_a_single_changed_new_fit_fails_raw_replay():
    d = pd.read_csv(pairing.PUBLIC / pairing.DATA, parse_dates=["refit"], float_precision="round_trip")
    wrong = d.copy()
    wrong.loc[40, "split"] += 1e-4
    with pytest.raises(ValueError, match="refit estimates"):
        pairing.check_replay(wrong, d)
