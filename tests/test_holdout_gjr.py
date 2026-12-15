"""GJR must be a genuine as-of challenger on the exact final-test dates."""

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from src.evaluation.challenger import compare_gjr
from src.evaluation.losses import qlike
from src.models.gjr import fit_gjr


def example(n=300, h=20):
    data = np.random.default_rng(534).normal(0, 0.012, 553 + n + h)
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


def test_changing_future_only_cannot_affect_filter_or_fit():
    r, frame = example(n=70)
    earlier = compare_gjr(r, frame, 20, None)
    r.loc[r.index > frame.index[37]] *= 9
    later = compare_gjr(r, frame, 20, None)
    np.testing.assert_array_equal(earlier.rows.pred_gjr.iloc[:38], later.rows.pred_gjr.iloc[:38])
    assert earlier.rows.pred_gjr.iloc[38] != later.rows.pred_gjr.iloc[38]
    assert earlier.summary["lo"] is None and earlier.summary["hi"] is None
    assert earlier.summary["min_returns"] == 547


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
