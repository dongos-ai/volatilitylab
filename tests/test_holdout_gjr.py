"""GJR must be a genuine as-of challenger on the exact final-test dates."""

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from src.evaluation.challenger import compare_gjr
from src.evaluation.losses import qlike
from src.models.gjr import GjrFit, fit_gjr


def example(n=300, h=20, *, clustered=False):
    data = np.random.default_rng(534).normal(0, 0.012, 553 + n + h)
    if clustered:
        # With iid returns, an exact zero news coefficient is a valid optimum.
        # Give the positive control persistent variance and a downside response.
        variance = 0.012**2
        for i in range(1, len(data)):
            data[i] = data[i] / 0.012 * np.sqrt(variance)
            weight = 0.16 + 0.18 * (data[i] < 0)
            variance = 0.05 * 0.012**2 + 0.70 * variance + weight * data[i] ** 2
    data[0] = np.nan
    r = pd.Series(data, index=pd.bdate_range("2013-01-02", periods=len(data)))
    t = np.arange(553, 553 + n)
    first = 547
    refits = first + (t - first) // 21 * 21
    y = np.array([np.sqrt(252 * np.mean(data[k + 1 : k + h + 1] ** 2)) for k in t])
    frame = pd.DataFrame(
        {
            "y_true": y,
            "pred_ml": 0.20,
            "refit_date": r.index[refits],
            "label_date": r.index[t + h],
            "segment": "holdout",
        },
        index=r.index[t],
    )
    return r, frame


def test_gjr_uses_same_refits_including_first_partial_block_and_matching_maturities():
    r, frame = example()
    result = compare_gjr(r, frame, 20, 252)
    assert result.reason is None
    assert len(result.rows) == 300
    assert result.rows.date.tolist() == list(frame.index)
    assert result.rows.refit_date.equals(frame.refit_date.reset_index(drop=True))
    assert result.rows.label_date.equals(frame.label_date.reset_index(drop=True))
    row = result.rows.iloc[0]
    assert row.train_start == r.index[547 - 251]
    assert row.refit_date < row.date
    own = fit_gjr(r.iloc[547 - 251 : 548].to_numpy())
    assert row.pred_gjr == pytest.approx(own.forecast(r.iloc[548:554].to_numpy(), 20)[-1])
    assert result.summary["refits"] == frame.refit_date.nunique()
    assert result.summary["min_returns"] == result.summary["max_returns"] == 252
    assert result.summary["ml_qlike"] == pytest.approx(qlike(frame.y_true, frame.pred_ml))
    assert result.summary["gjr_qlike"] == pytest.approx(qlike(frame.y_true, result.rows.pred_gjr))
    assert result.summary["delta"] == pytest.approx(result.rows.difference.mean())
    assert result.summary["block"] == 63
    assert result.summary["lo"] < result.summary["hi"]
    assert result.summary["n"] == len(frame)


@pytest.mark.parametrize("clustered", [False, True])
def test_changing_future_only_cannot_affect_filter_or_fit(clustered):
    r, frame = example(n=70, clustered=clustered)
    earlier = compare_gjr(r, frame, 20, None)
    shock = frame.index[38]
    altered = r.copy()
    altered.loc[shock:] *= 9
    later = compare_gjr(altered, frame, 20, None)
    assert earlier.reason is None and later.reason is None
    before, after = earlier.rows.pred_gjr, later.rows.pred_gjr
    np.testing.assert_array_equal(before.iloc[:38], after.iloc[:38])
    # Irrespective of the news coefficient, later refits see a changed sample.
    assert after.iloc[-1] > before.iloc[-1] + 0.1
    assert earlier.summary["lo"] is None and earlier.summary["hi"] is None
    assert earlier.summary["min_returns"] == 547
    if clustered:
        # A mid-block shock changes the one-step variance by news * change in
        # squared returns. Compare the entire h-step projection with that identity.
        refit = frame.refit_date.loc[shock]
        assert refit < shock
        fitted = fit_gjr(r.loc[:refit].iloc[1:].to_numpy())
        news = fitted.alpha + fitted.gamma * (r.loc[shock] < 0)
        assert news > 0.05
        immediate = news * (altered.loc[shock] ** 2 - r.loc[shock] ** 2)
        projected = 252 / 20 * sum(immediate * fitted.persistence**k for k in range(20))
        assert after.iloc[38] ** 2 - before.iloc[38] ** 2 == pytest.approx(projected, rel=1e-10)


def test_zero_news_dynamics_can_legitimately_ignore_a_shock_between_refits():
    r, frame = example(n=15)
    assert frame.refit_date.nunique() == 1
    fixed = GjrFit(omega=2e-5, alpha=0.0, gamma=0.0, beta=0.8, next_var=1e-4)
    changed = r.copy()
    changed.loc[frame.index[3] :] *= 9
    with patch("src.evaluation.challenger.fit_gjr", return_value=fixed):
        baseline = compare_gjr(r, frame, 20, None)
        perturbed = compare_gjr(changed, frame, 20, None)
    assert baseline.reason is None and perturbed.reason is None
    np.testing.assert_array_equal(baseline.rows.pred_gjr, perturbed.rows.pred_gjr)
    np.testing.assert_allclose(perturbed.rows.pred_gjr, np.sqrt(252 * 1e-4), rtol=1e-12)


def test_challenger_never_scores_a_convenient_subset_or_silently_substitutes_a_model():
    r, frame = example(n=100)
    with patch(
        "src.evaluation.challenger.fit_gjr",
        side_effect=[fit_gjr(r.iloc[1:548].to_numpy()), RuntimeError("failed")],
    ):
        failed = compare_gjr(r, frame, 20, None)
    assert failed.reason and failed.rows.empty and failed.summary["n"] == 0
    for bad in (
        frame.assign(y_true=np.nan),
        frame.assign(pred_ml=0),
        frame.assign(refit_date=frame.label_date),
        frame.assign(label_date=frame.refit_date),
        frame.assign(segment="dev"),
        frame.iloc[::-1],
    ):
        result = compare_gjr(r, bad, 20, None)
        assert result.reason and result.rows.empty
    assert compare_gjr(r * 0, frame, 20, 504).reason
    assert compare_gjr(r, frame, 20, 42).reason
    assert compare_gjr(r.drop(r.index[557]), frame, 20, None).reason
    assert compare_gjr(r.mask(r.index == r.index[557]), frame, 20, None).reason
