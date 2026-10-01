"""Tests for src.evaluation.metrics (losses, relative improvement, Diebold-Mariano, tables).

Hand-checked numbers are derived in the comments; they are not copied from the implementation.
The walk-forward result is a duck-typed ``types.SimpleNamespace`` following the contract
(docs/architecture.md §4), so these tests do not depend on src/models/walkforward.py.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.evaluation import losses
from src.evaluation import metrics as M


# --------------------------------------------------------------------------------------
# Builders
# --------------------------------------------------------------------------------------
def make_pred(n: int = 420, horizon: int = 5, n_holdout: int = 120, n_dev_folds: int = 3,
              seed: int = 0, ml_noise: float = 0.05, hist_noise: float = 0.25,
              ewma_noise: float = 0.20, start: str = "2019-01-01") -> pd.DataFrame:
    """Contract-shaped predictions frame: dev folds | gap(h) | holdout | unlabeled(h)."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, periods=n, name="date")
    y = 0.2 * np.exp(rng.normal(0.0, 0.3, n))
    pred_ml = y * np.exp(rng.normal(0.0, ml_noise, n))
    pred_hist = y * np.exp(rng.normal(0.0, hist_noise, n))
    pred_ewma = y * np.exp(rng.normal(0.0, ewma_noise, n))
    n_labelled = n - horizon
    n_dev = n_labelled - n_holdout - horizon
    segment = np.array(["dev"] * n_dev + ["gap"] * horizon + ["holdout"] * n_holdout + ["unlabeled"] * horizon)
    fold = np.array([""] * n, dtype=object)
    for k, chunk in enumerate(np.array_split(np.arange(n_dev), n_dev_folds), start=1):
        fold[chunk] = f"D{k}"
    fold[segment == "holdout"] = "H"
    y = y.copy()
    y[segment == "unlabeled"] = np.nan
    lower, upper = pred_ml * 0.85, pred_ml * 1.2
    in_interval = np.where(np.isfinite(y), ((lower <= y) & (y <= upper)).astype(float), np.nan)
    return pd.DataFrame({
        "y_true": y, "pred_ml": pred_ml, "pred_hist": pred_hist, "pred_ewma": pred_ewma,
        "lower": lower, "upper": upper, "refit_date": idx[0], "label_date": pd.NaT,
        "segment": segment, "fold": fold.astype(str), "in_interval": in_interval,
    }, index=idx)


def make_wf(pred: pd.DataFrame, horizon: int = 5, tuned: bool = True, coverage: float = 0.8) -> SimpleNamespace:
    tuning = pd.DataFrame({"candidate": [0, 1, 2], "dev_qlike": [0.1, 0.2, 0.3],
                           "selected": [True, False, False]}) if tuned else None
    return SimpleNamespace(
        horizon=horizon, model_name="gbm_qlike", params={}, feature_names=[], predictions=pred,
        refits=pd.DataFrame(), tuning=tuning, models={}, latest=SimpleNamespace(coverage=coverage),
        oos_start=pred.index[0], holdout_start=pred.index[pred["segment"] == "holdout"][0],
        dev_end=None, warnings=[],
    )


def manual_newey_west_dm(d: list[float], h: int) -> tuple[float, float]:
    """Independent, loop-based DM statistic (rectangular lag h-1, Bartlett fallback, HLN, t(n/h - 1))."""
    n = len(d)
    dbar = sum(d) / n
    lag = max(h - 1, 0)

    def gamma(k: int) -> float:
        total = 0.0
        for t in range(k, n):
            total += (d[t] - dbar) * (d[t - k] - dbar)
        return total / n

    lrv = gamma(0)
    for k in range(1, lag + 1):
        lrv += 2.0 * gamma(k)
    if lrv <= 0:
        lrv = gamma(0)
        for k in range(1, lag + 1):
            lrv += 2.0 * (1.0 - k / (lag + 1.0)) * gamma(k)
    dm = dbar / math.sqrt(lrv / n)
    stat = dm * math.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    df = n - 1 if h == 1 else max(n // h - 1, 1)
    p = 2.0 * stats.t.sf(abs(stat), df=df)
    return stat, p


# --------------------------------------------------------------------------------------
# Loss functions (re-exported)
# --------------------------------------------------------------------------------------
def test_losses_are_reexported() -> None:
    assert M.mae is losses.mae
    assert M.rmse is losses.rmse
    assert M.qlike is losses.qlike
    assert M.qlike_losses is losses.qlike_losses


def test_mae_rmse_qlike_hand_values() -> None:
    y = [0.2, 0.1, 0.3]
    p = [0.1, 0.1, 0.6]
    # MAE = (0.1 + 0 + 0.3) / 3 = 0.4 / 3
    assert M.mae(y, p) == pytest.approx(0.4 / 3, rel=1e-12)
    # RMSE = sqrt((0.01 + 0 + 0.09) / 3) = sqrt(0.1 / 3)
    assert M.rmse(y, p) == pytest.approx(math.sqrt(0.1 / 3), rel=1e-12)
    # QLIKE on variances: row1 ratio = 0.04/0.01 = 4 -> 4 - ln4 - 1 = 3 - ln4
    #                     row2 ratio = 1 -> 0
    #                     row3 ratio = 0.09/0.36 = 0.25 -> 0.25 - ln0.25 - 1 = -0.75 + ln4
    # sum = 2.25 (the ln4 terms cancel) -> mean 0.75
    per_row = M.qlike_losses(y, p)
    assert per_row == pytest.approx([3 - math.log(4), 0.0, -0.75 + math.log(4)], rel=1e-12)
    assert M.qlike(y, p) == pytest.approx(0.75, rel=1e-12)


def test_qlike_zero_at_perfect_forecast_and_asymmetric() -> None:
    y = np.array([0.1, 0.25, 0.4])
    assert M.qlike(y, y) == pytest.approx(0.0, abs=1e-15)
    assert M.qlike(y, y * 1.01) > 0
    # Variance under-predicted by a factor 2 (ratio s2/h2 = 2): 2 - ln 2 - 1 = 0.30685...
    # Variance over-predicted by a factor 2 (ratio 0.5):        0.5 + ln 2 - 1 = 0.19315...
    under = M.qlike([0.2], [0.2 / math.sqrt(2)])
    over = M.qlike([0.2], [0.2 * math.sqrt(2)])
    assert under == pytest.approx(1 - math.log(2), rel=1e-12)
    assert over == pytest.approx(math.log(2) - 0.5, rel=1e-12)
    assert under > over


# --------------------------------------------------------------------------------------
# Relative improvement and verdicts
# --------------------------------------------------------------------------------------
def test_relative_improvement_sign_and_value() -> None:
    assert M.relative_improvement(0.8, 1.0) == pytest.approx(20.0)   # 100*(1-0.8)/1
    assert M.relative_improvement(1.2, 1.0) == pytest.approx(-20.0)  # model worse -> negative
    assert M.relative_improvement(0.5, 0.5) == 0.0
    assert math.isnan(M.relative_improvement(1.0, 0.0))
    assert math.isnan(M.relative_improvement(float("nan"), 1.0))
    assert math.isnan(M.relative_improvement(1.0, float("inf")))


@pytest.mark.parametrize(
    ("impr", "p", "expected"),
    [
        (5.0, 0.01, "better"),
        (-5.0, 0.01, "worse"),
        (5.0, 0.05, "no clear difference"),   # p must be strictly below 0.05
        (-5.0, 0.20, "no clear difference"),
        (5.0, float("nan"), "no clear difference"),
        (0.0, 0.001, "no clear difference"),
    ],
)
def test_verdict_rule(impr: float, p: float, expected: str) -> None:
    assert M.verdict(impr, p) == expected


# --------------------------------------------------------------------------------------
# Diebold-Mariano
# --------------------------------------------------------------------------------------
def test_dm_identical_losses_returns_nan() -> None:
    losses_ = np.random.default_rng(1).uniform(0.1, 1.0, 200)
    stat, p = M.diebold_mariano(losses_, losses_.copy(), horizon=5)
    assert math.isnan(stat) and math.isnan(p)


def test_dm_too_few_observations_returns_nan() -> None:
    rng = np.random.default_rng(2)
    stat, p = M.diebold_mariano(rng.normal(size=29), rng.normal(size=29) + 5, horizon=1)
    assert math.isnan(stat) and math.isnan(p)
    stat30, p30 = M.diebold_mariano(rng.normal(size=30), rng.normal(size=30) + 5, horizon=1)
    assert np.isfinite(stat30) and np.isfinite(p30)


def test_dm_hand_example_alternating_differential() -> None:
    # d = loss_model - loss_base = [0, 2, 0, 2, ...] (n = 30): dbar = 1, e_t = -1, +1, -1, ...
    # gamma_0 = 1; gamma_1 = (1/30) * 29 * (-1) = -29/30.
    loss_base = np.ones(30)
    loss_model = loss_base + np.tile([0.0, 2.0], 15)
    # h = 1 (lag 0): LRV = 1, DM = 1 / sqrt(1/30) = sqrt(30); HLN factor sqrt((30+1-2+0)/30)
    #   -> stat = sqrt(30) * sqrt(29/30) = sqrt(29)
    stat1, p1 = M.diebold_mariano(loss_model, loss_base, horizon=1)
    assert stat1 == pytest.approx(math.sqrt(29), rel=1e-12)
    assert p1 == pytest.approx(2 * stats.t.sf(math.sqrt(29), df=29), rel=1e-9)
    # h = 2 (lag 1): rectangular LRV = 1 + 2 * (-29/30) = -28/30 < 0, so the Bartlett fallback
    #   is used: LRV = 1 + 2 * (1 - 1/2) * (-29/30) = 1/30, DM = 1 / sqrt((1/30)/30) = 30;
    #   HLN factor sqrt((30 + 1 - 4 + 2/30) / 30) = sqrt(406/450) -> stat = 30 * sqrt(406/450);
    #   df = floor(30/2) - 1 = 14 (one per non-overlapping 2-session window)
    stat2, p2 = M.diebold_mariano(loss_model, loss_base, horizon=2)
    assert stat2 == pytest.approx(30 * math.sqrt(406 / 450), rel=1e-12)
    assert p2 == pytest.approx(2 * stats.t.sf(30 * math.sqrt(406 / 450), df=14), rel=1e-6)
    # model has the HIGHER loss here -> positive statistic
    assert stat1 > 0 and stat2 > 0


def test_dm_horizon_one_equals_one_sample_t_test() -> None:
    # With lag 0 the HLN-corrected DM statistic is dbar / (s / sqrt(n)) with s the ddof=1
    # standard deviation, i.e. exactly the one-sample t-test of d against 0 with n-1 df.
    rng = np.random.default_rng(3)
    a = rng.gamma(2.0, 0.5, 250)
    b = a + rng.normal(0.05, 0.4, 250)
    stat, p = M.diebold_mariano(a, b, horizon=1)
    ref = stats.ttest_1samp(a - b, 0.0)
    assert stat == pytest.approx(float(ref.statistic), rel=1e-10)
    assert p == pytest.approx(float(ref.pvalue), rel=1e-8)


@pytest.mark.parametrize("h", [5, 20])
def test_dm_matches_independent_newey_west_computation(h: int) -> None:
    # Serially correlated differential (MA-type overlap like h-session targets).
    rng = np.random.default_rng(10 + h)
    eps = rng.normal(size=400 + h)
    d = np.convolve(eps, np.ones(h) / h, mode="valid")[:400] + 0.08
    base = rng.uniform(0.5, 1.5, 400)
    model = base + d
    stat, p = M.diebold_mariano(model, base, horizon=h)
    ref_stat, ref_p = manual_newey_west_dm(list(model - base), h)
    assert stat == pytest.approx(ref_stat, rel=1e-9)
    assert p == pytest.approx(ref_p, rel=1e-7)


def test_dm_hac_lag_widens_variance_for_overlapping_errors() -> None:
    # Positively autocorrelated d: ignoring the overlap (h=1) overstates significance.
    rng = np.random.default_rng(4)
    eps = rng.normal(size=520)
    d = np.convolve(eps, np.ones(20) / 20, mode="valid")[:500] + 0.05
    stat1, p1 = M.diebold_mariano(d, np.zeros(500), horizon=1)
    stat20, p20 = M.diebold_mariano(d, np.zeros(500), horizon=20)
    assert abs(stat20) < abs(stat1)
    assert p20 > p1


def test_dm_clearly_better_model_small_p_and_negative_stat() -> None:
    rng = np.random.default_rng(5)
    y = 0.2 * np.exp(rng.normal(0, 0.3, 300))
    good = M.qlike_losses(y, y * np.exp(rng.normal(0, 0.02, 300)))
    bad = M.qlike_losses(y, y * np.exp(rng.normal(0.4, 0.3, 300)))
    stat, p = M.diebold_mariano(good, bad, horizon=5)
    assert stat < 0
    assert p < 1e-6
    stat_rev, p_rev = M.diebold_mariano(bad, good, horizon=5)
    assert stat_rev == pytest.approx(-stat)
    assert p_rev == pytest.approx(p)


def test_dm_drops_non_finite_pairs() -> None:
    rng = np.random.default_rng(6)
    a, b = rng.normal(size=100), rng.normal(size=100)
    a_nan = a.copy()
    a_nan[17] = np.nan
    assert M.diebold_mariano(a_nan, b, 5) == pytest.approx(M.diebold_mariano(np.delete(a, 17), np.delete(b, 17), 5))


def test_dm_constant_vs_near_constant_differential() -> None:
    # An exactly constant differential has zero variance (up to rounding): no test possible.
    stat, p = M.diebold_mariano(np.full(200, 1.1), np.full(200, 1.0), horizon=5)
    assert math.isnan(stat) and math.isnan(p)
    # A differential of 0.1 with a tiny but genuine dispersion (coefficient of variation 1e-7)
    # is overwhelming evidence that the model's loss is higher; it must not be mistaken for a
    # zero-variance case (lrv / mean(d^2) is ~1e-14 here, far above rounding noise ~1e-31).
    rng = np.random.default_rng(12)
    d = 0.1 + 1e-8 * rng.normal(size=200)
    stat, p = M.diebold_mariano(d, np.zeros(200), horizon=5)
    assert stat > 1e6 and p < 1e-12


def test_dm_size_is_close_to_nominal_with_overlapping_errors() -> None:
    # Under H0 (mean-zero differential): an i.i.d. differential with h = 1 is exactly a t-test,
    # and an equal-weight MA(h-1) differential -- the dependence created by overlapping
    # h-session targets -- must also be rejected at close to the nominal 5% rate. The previous
    # Bartlett(h-1) + t(n-1) construction rejected ~13% here (true LRV h^2 s^2 vs Bartlett
    # population value h s^2 + (h-1)(2h-1) s^2 / 3, about 0.67 of the truth at h = 20).
    rng = np.random.default_rng(2024)
    n, reps = 221, 1500
    rej_iid = rej_ma = 0
    for _ in range(reps):
        rej_iid += M.diebold_mariano(rng.normal(size=n), np.zeros(n), horizon=1)[1] < 0.05
        d = np.convolve(rng.normal(size=n + 19), np.ones(20), mode="valid")
        rej_ma += M.diebold_mariano(d, np.zeros(n), horizon=20)[1] < 0.05
    assert 0.03 <= rej_iid / reps <= 0.075
    assert 0.02 <= rej_ma / reps <= 0.08


def test_dm_bartlett_lag_would_over_reject() -> None:
    # Guard against regressing to the Bartlett kernel: with an MA(19) differential the
    # rectangular estimate is systematically larger than the Bartlett one.
    rng = np.random.default_rng(7)
    ratios = []
    for _ in range(200):
        d = np.convolve(rng.normal(size=519), np.ones(20), mode="valid")
        ratios.append(M.rectangular_variance(d, 19) / M.newey_west_variance(d, 19))
    assert np.median(ratios) > 1.2


def test_newey_west_lag_zero_is_population_variance() -> None:
    x = np.array([1.0, 2.0, 4.0, 7.0])
    # mean 3.5; squared deviations 6.25 + 2.25 + 0.25 + 12.25 = 21 -> 21/4
    assert M.newey_west_variance(x, lag=0) == pytest.approx(21 / 4)


# --------------------------------------------------------------------------------------
# loss_table / comparison_table
# --------------------------------------------------------------------------------------
def test_loss_table_uses_identical_timestamps_for_all_models() -> None:
    pred = make_pred()
    hold = pred["segment"] == "holdout"
    hold_dates = pred.index[hold]
    victim = hold_dates[10]
    # Give the ML model a huge error on the victim row, then remove the hist forecast there:
    # the row must disappear for EVERY model, so the ML loss must not see the huge error.
    pred.loc[victim, "pred_ml"] = pred.loc[victim, "y_true"] * 5.0
    pred.loc[victim, "pred_hist"] = np.nan
    table = M.loss_table(pred, hold)
    assert list(table.index) == ["ml", "hist", "ewma"]
    assert list(table.columns) == ["MAE", "RMSE", "QLIKE", "n", "start", "end"]
    assert (table["n"] == hold.sum() - 1).all()
    kept = pred.loc[hold & (pred.index != victim)]
    for model, col in M.MODEL_COLUMNS.items():
        assert table.loc[model, "QLIKE"] == pytest.approx(M.qlike(kept["y_true"], kept[col]), rel=1e-12)
        assert table.loc[model, "MAE"] == pytest.approx(M.mae(kept["y_true"], kept[col]), rel=1e-12)
        assert table.loc[model, "RMSE"] == pytest.approx(M.rmse(kept["y_true"], kept[col]), rel=1e-12)
    with_victim = pred.loc[hold]
    assert table.loc["ml", "QLIKE"] < M.qlike(with_victim["y_true"], with_victim["pred_ml"])
    assert set(table["start"]) == {hold_dates[0].strftime("%Y-%m-%d")}
    assert set(table["end"]) == {hold_dates[-1].strftime("%Y-%m-%d")}


def test_loss_table_drops_unlabelled_rows_and_accepts_array_mask() -> None:
    pred = make_pred()
    table_all = M.loss_table(pred)
    assert table_all.loc["ml", "n"] == int(np.isfinite(pred["y_true"]).sum())
    mask = (pred["segment"] == "dev").to_numpy()
    assert M.loss_table(pred, mask).equals(M.loss_table(pred, pred["segment"] == "dev"))


def test_loss_table_empty_selection() -> None:
    pred = make_pred()
    table = M.loss_table(pred, pd.Series(False, index=pred.index))
    assert (table["n"] == 0).all()
    assert table["QLIKE"].isna().all()
    assert table["start"].isna().all()


def test_comparison_table_better_worse_and_no_clear_difference() -> None:
    # ML much more accurate than both baselines -> "better"
    pred = make_pred(ml_noise=0.03, hist_noise=0.35, ewma_noise=0.30)
    mask = pred["segment"] == "holdout"
    cmp_ = M.comparison_table(pred, horizon=5, mask=mask)
    assert list(cmp_.index) == ["ml vs hist", "ml vs ewma"]
    for col in ["mae_improvement_pct", "rmse_improvement_pct", "qlike_improvement_pct", "dm_stat_qlike",
                "dm_pvalue_qlike", "n", "verdict"]:
        assert col in cmp_.columns
    assert (cmp_["verdict"] == "better").all()
    assert (cmp_["qlike_improvement_pct"] > 0).all()
    assert (cmp_["dm_stat_qlike"] < 0).all()
    table = M.loss_table(pred, mask)
    expected = 100 * (table.loc["hist", "QLIKE"] - table.loc["ml", "QLIKE"]) / table.loc["hist", "QLIKE"]
    assert cmp_.loc["ml vs hist", "qlike_improvement_pct"] == pytest.approx(expected, rel=1e-12)
    rows = pred.loc[mask]
    stat, p = M.diebold_mariano(M.qlike_losses(rows["y_true"], rows["pred_ml"]),
                                M.qlike_losses(rows["y_true"], rows["pred_ewma"]), 5)
    assert cmp_.loc["ml vs ewma", "dm_stat_qlike"] == pytest.approx(stat)
    assert cmp_.loc["ml vs ewma", "dm_pvalue_qlike"] == pytest.approx(p)

    # ML much worse -> "worse", and the negative improvement stays visible
    worse = make_pred(ml_noise=0.40, hist_noise=0.03, ewma_noise=0.03)
    cmp_w = M.comparison_table(worse, horizon=5, mask=worse["segment"] == "holdout")
    assert (cmp_w["verdict"] == "worse").all()
    assert (cmp_w["qlike_improvement_pct"] < 0).all()

    # Same error distribution -> any difference is noise; ensure p >= 0.05 gives no verdict
    same = make_pred(ml_noise=0.2, hist_noise=0.2, ewma_noise=0.2, seed=11)
    cmp_s = M.comparison_table(same, horizon=5, mask=same["segment"] == "holdout")
    for _, row in cmp_s.iterrows():
        expected_verdict = M.verdict(row["qlike_improvement_pct"], row["dm_pvalue_qlike"])
        assert row["verdict"] == expected_verdict
        if row["dm_pvalue_qlike"] >= 0.05:
            assert row["verdict"] == "no clear difference"


def test_tables_are_invariant_to_row_order() -> None:
    # The DM long-run variance depends on the chronological order of the loss differentials
    # (lag h-1 autocovariances), so an unsorted predictions frame must be sorted first.
    pred = make_pred(seed=4)
    shuffled = pred.sample(frac=1.0, random_state=0)
    assert not shuffled.index.is_monotonic_increasing
    hold_sorted = pred["segment"] == "holdout"
    hold_shuffled = shuffled["segment"] == "holdout"
    pd.testing.assert_frame_equal(M.comparison_table(shuffled, 5, hold_shuffled),
                                  M.comparison_table(pred, 5, hold_sorted))
    pd.testing.assert_frame_equal(M.loss_table(shuffled, hold_shuffled), M.loss_table(pred, hold_sorted))
    pd.testing.assert_frame_equal(M.per_fold_table(shuffled), M.per_fold_table(pred))
    pd.testing.assert_frame_equal(M.per_year_table(shuffled), M.per_year_table(pred))
    # A boolean numpy mask is positional: it follows the rows of the frame it was built from.
    pd.testing.assert_frame_equal(M.loss_table(shuffled, hold_shuffled.to_numpy()),
                                  M.loss_table(pred, hold_sorted))


def test_comparison_table_positive_improvement_without_significance() -> None:
    # Construct QLIKE differentials with a small positive improvement but high noise.
    pred = make_pred(ml_noise=0.2, hist_noise=0.21, ewma_noise=0.21, seed=21)
    cmp_ = M.comparison_table(pred, horizon=5, mask=pred["segment"] == "holdout")
    insignificant = cmp_[cmp_["dm_pvalue_qlike"] >= 0.05]
    assert len(insignificant) > 0
    assert (insignificant["verdict"] == "no clear difference").all()


# --------------------------------------------------------------------------------------
# per_fold_table / per_year_table
# --------------------------------------------------------------------------------------
def test_per_fold_table_structure_and_values() -> None:
    pred = make_pred(n_dev_folds=3)
    table = M.per_fold_table(pred)
    assert list(table.index) == ["D1", "D2", "D3", "H"]
    assert list(table["segment"]) == ["dev", "dev", "dev", "holdout"]
    for col in ["start", "end", "n", "qlike_ml", "qlike_hist", "qlike_ewma", "mae_ml", "mae_hist", "mae_ewma",
                "rmse_ml", "rmse_hist", "rmse_ewma", "ml_vs_hist_pct", "ml_vs_ewma_pct"]:
        assert col in table.columns
    n_dev = int((pred["segment"] == "dev").sum())
    assert table.loc[["D1", "D2", "D3"], "n"].sum() == n_dev
    assert table.loc["H", "n"] == int((pred["segment"] == "holdout").sum())
    d2 = pred[pred["fold"] == "D2"]
    assert table.loc["D2", "start"] == d2.index[0].strftime("%Y-%m-%d")
    assert table.loc["D2", "end"] == d2.index[-1].strftime("%Y-%m-%d")
    q_ml, q_hist = M.qlike(d2["y_true"], d2["pred_ml"]), M.qlike(d2["y_true"], d2["pred_hist"])
    assert table.loc["D2", "qlike_ml"] == pytest.approx(q_ml, rel=1e-12)
    assert table.loc["D2", "ml_vs_hist_pct"] == pytest.approx(100 * (q_hist - q_ml) / q_hist, rel=1e-12)
    # gap / unlabeled rows are not in any fold
    assert table["n"].sum() == int(pred["segment"].isin(["dev", "holdout"]).sum())


def test_per_fold_table_numeric_fold_order_and_common_rows() -> None:
    pred = make_pred(n_dev_folds=11)
    table = M.per_fold_table(pred)
    assert list(table.index) == [f"D{k}" for k in range(1, 12)] + ["H"]
    # NaN in one baseline drops that row for every model within the fold
    d1_dates = pred.index[pred["fold"] == "D1"]
    pred.loc[d1_dates[0], "pred_ewma"] = np.nan
    table2 = M.per_fold_table(pred)
    assert table2.loc["D1", "n"] == table.loc["D1", "n"] - 1
    kept = pred.loc[d1_dates[1:]]
    assert table2.loc["D1", "qlike_ml"] == pytest.approx(M.qlike(kept["y_true"], kept["pred_ml"]), rel=1e-12)


def test_per_year_table_segments_and_best_baseline() -> None:
    # 2019-01-01 + 700 business days reaches 2021-09; holdout = last 250 labelled rows.
    pred = make_pred(n=700, n_holdout=250, horizon=5, start="2019-01-01")
    table = M.per_year_table(pred)
    assert table.index.name == "year"
    assert list(table.index) == [2019, 2020, 2021]
    hold_start = pred.index[pred["segment"] == "holdout"][0]
    assert hold_start.year == 2020  # so 2020 contains dev, gap and holdout rows
    assert list(table["segment"]) == ["dev", "mixed", "holdout"]
    scored = pred[pred["segment"].isin(["dev", "holdout"])]
    for year in (2019, 2020, 2021):
        rows = scored[scored.index.year == year]
        assert table.loc[year, "n"] == len(rows)  # gap and unlabeled rows excluded
        q = {m: M.qlike(rows["y_true"], rows[c]) for m, c in M.MODEL_COLUMNS.items()}
        best = "hist" if q["hist"] < q["ewma"] else "ewma"
        assert table.loc[year, "best_baseline"] == best
        assert table.loc[year, "qlike_ml"] == pytest.approx(q["ml"], rel=1e-12)
        assert table.loc[year, "ml_vs_best_baseline_pct"] == pytest.approx(
            100 * (q[best] - q["ml"]) / q[best], rel=1e-12)


# --------------------------------------------------------------------------------------
# evaluate_forecasts
# --------------------------------------------------------------------------------------
def test_evaluate_forecasts_headline_and_segments() -> None:
    pred = make_pred(ml_noise=0.03, hist_noise=0.35, ewma_noise=0.10)
    wf = make_wf(pred)
    summary = M.evaluate_forecasts(wf)
    hold = pred["segment"] == "holdout"
    dev = pred["segment"] == "dev"
    assert summary.horizon == 5
    assert summary.holdout_losses.equals(M.loss_table(pred, hold))
    assert summary.dev_losses.equals(M.loss_table(pred, dev))
    h = summary.headline
    assert h["n_holdout"] == int(hold.sum())
    assert h["holdout_start"] == pred.index[hold][0].strftime("%Y-%m-%d")
    assert h["holdout_end"] == pred.index[hold][-1].strftime("%Y-%m-%d")
    q = summary.holdout_losses["QLIKE"]
    assert h["beats_hist"] == bool(q["ml"] < q["hist"])
    assert h["beats_ewma"] == bool(q["ml"] < q["ewma"])
    assert h["verdict_vs_hist"] == summary.holdout_comparison.loc["ml vs hist", "verdict"]
    assert h["verdict_vs_ewma"] == summary.holdout_comparison.loc["ml vs ewma", "verdict"]
    assert h["holdout_qlike_improvement_vs_ewma_pct"] == pytest.approx(
        100 * (q["ewma"] - q["ml"]) / q["ewma"], rel=1e-12)
    assert "optimistic" in h["dev_note"].lower()
    assert any("optimistic" in note.lower() for note in summary.notes)
    assert summary.dev_intervals.segment == "dev" and summary.dev_intervals.n == int(dev.sum())
    assert summary.holdout_intervals.n == int(hold.sum())
    assert summary.holdout_intervals.nominal == pytest.approx(0.8)
    assert list(summary.per_fold.index)[-1] == "H"
    assert "holdout" in h["summary"].lower()


def test_evaluate_forecasts_reports_negative_result_honestly() -> None:
    pred = make_pred(ml_noise=0.40, hist_noise=0.05, ewma_noise=0.05, seed=3)
    summary = M.evaluate_forecasts(make_wf(pred, tuned=False))
    h = summary.headline
    assert h["beats_hist"] is False and h["beats_ewma"] is False
    assert h["verdict_vs_ewma"] == "worse"
    assert h["holdout_qlike_improvement_vs_ewma_pct"] < 0
    assert "higher (worse)" in h["summary"]
    assert "hyper-parameter" in h["dev_note"]


def test_evaluate_forecasts_notes_match_what_happened() -> None:
    pred = make_pred(seed=5)
    tuned = M.evaluate_forecasts(make_wf(pred, tuned=True))
    untuned = M.evaluate_forecasts(make_wf(pred, tuned=False))
    # With a hyper-parameter search, dev scores carry selection bias.
    assert "selected" in tuned.headline["dev_note"] and "optimistic" in tuned.headline["dev_note"]
    # Without one, the note must not claim that dev rows were used for model selection.
    note = untuned.headline["dev_note"]
    assert "default parameters" in note and "not used for model selection" in note
    assert "optimistic" not in note
    # The DM caveat discloses that the test is approximate and why (overlapping targets).
    for s in (tuned, untuned):
        assert M.DM_APPROXIMATION_NOTE in s.notes
        assert "non-overlapping" in s.headline["summary"] and "approximately" in s.headline["summary"]
    assert "approximation" in M.DM_APPROXIMATION_NOTE and "overlapping" in M.DM_APPROXIMATION_NOTE
    assert "not that they are equally good" in M.DM_APPROXIMATION_NOTE


def test_evaluate_forecasts_small_or_unscorable_holdout() -> None:
    pred = make_pred(seed=6)
    hold = pred.index[pred["segment"] == "holdout"]
    # Only 10 holdout rows: the DM test needs 30, so no verdict and the summary says why.
    small = pred.copy()
    small.loc[hold[:-10], "segment"] = "gap"
    h = M.evaluate_forecasts(make_wf(small)).headline
    assert h["n_holdout"] == 10
    assert math.isnan(h["dm_pvalue_vs_hist"]) and h["verdict_vs_hist"] == "no clear difference"
    assert "fewer than 30 forecasts" in h["summary"]
    # A baseline forecast missing everywhere: labelled holdout rows exist, but none is
    # comparable on identical timestamps, and the summary must not say "no labelled rows".
    no_hist = pred.copy()
    no_hist["pred_hist"] = np.nan
    s = M.evaluate_forecasts(make_wf(no_hist))
    assert s.headline["n_holdout"] == 0 and s.headline["beats_hist"] is False
    assert "all three forecasts" in s.headline["summary"]
    assert s.per_year.empty and (s.per_fold["n"] == 0).all()
    # Intervals are still scored (they only need the target and the ML interval).
    assert s.holdout_intervals.n == len(hold)


def test_evaluate_forecasts_ignores_gap_rows() -> None:
    pred = make_pred()
    base = M.evaluate_forecasts(make_wf(pred))
    wrecked = pred.copy()
    gap = wrecked["segment"] == "gap"
    wrecked.loc[gap, "pred_ml"] = wrecked.loc[gap, "y_true"] * 10.0
    after = M.evaluate_forecasts(make_wf(wrecked))
    assert after.holdout_losses.equals(base.holdout_losses)
    assert after.dev_losses.equals(base.dev_losses)
