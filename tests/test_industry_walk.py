"""As-of, exclusion, interval and panel balance checks."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.features.engineering import downside_volatility
from src.features.volatility import ewma_volatility, trailing_realized_vol
from src.industry.source import Study
from src.industry.walk import (
    design_matrices,
    forecast_member,
    forecast_panel,
    validate_ledger,
)
from src.models.ml import make_model


def example_panel():
    dates = pd.bdate_range("2001-01-01", periods=700)
    rng = np.random.default_rng(37)
    data = pd.DataFrame(rng.normal(0, 0.01, (700, 3)), index=dates, columns=["A", "B", "C"])
    plan = replace(
        Study.load(),
        members=tuple(data.columns),
        test_start=dates[600].date().isoformat(),
        train=230,
        refit=21,
        weightings=("value",),
        sensitivity_blocks=(21,),
        bootstrap_draws=199,
    )
    return data, plan


def test_replay_timing_and_independent_target_and_own_fit() -> None:
    panel, plan = example_panel()
    result = forecast_member(panel, "A", plan)
    assert len(result.predictions) == (100 - 5) + (100 - 20)
    assert len(result.refits) == 5 + 4
    returns = np.log1p(panel.A)
    raw = pd.DataFrame({f"rv_{w}": trailing_realized_vol(returns, w) for w in [5, 20, 60]})
    raw["ewma_vol"] = ewma_volatility(returns)
    raw["downside_vol_20"] = downside_volatility(returns, 20)
    raw["ret_1d"] = returns
    for h in plan.horizons:
        p = result.predictions.query("horizon == @h").reset_index(drop=True)
        fit = result.refits.query("horizon == @h").iloc[0]
        assert p.date.iloc[0] == panel.index[600]
        assert p.label_date.iloc[-1] == panel.index[-1]
        assert p.refit_date.iloc[20] == panel.index[600]
        assert p.refit_date.iloc[21] == panel.index[621]
        assert fit.train_end == panel.index[600 - h] and fit.last_label == panel.index[600]
        assert fit.train_start == panel.index[600 - h - plan.train + 1]
        targets = np.array(
            [
                np.sqrt(252 * np.mean(r**2))
                for r in np.lib.stride_tricks.sliding_window_view(returns.to_numpy()[1:], h)
            ]
        )
        np.testing.assert_allclose(p.actual, targets[600:], rtol=1e-12)
        model = make_model("har_qlike")
        train = slice(600 - h + 1 - plan.train, 600 - h + 1)
        model.fit(raw.iloc[train], pd.Series(targets[train]))
        np.testing.assert_allclose(p.own.iloc[:21], model.predict(raw.iloc[600:621]), rtol=1e-10)
        assert np.all((p.refit_date <= p.date) & (p.date < p.label_date))
        assert np.all(np.isfinite(p[list(plan.models)]) & (p[list(plan.models)] > 0))


def test_future_shock_cannot_change_any_earlier_forecast_including_shared_features() -> None:
    panel, plan = example_panel()
    base = forecast_member(panel, "C", plan)
    altered = panel.copy()
    altered.iloc[633:] *= 6
    stressed = forecast_member(altered, "C", plan)
    last = panel.index[632]  # inside a refit block
    cols = ["date", "horizon", *plan.models]
    a, b = base.predictions, stressed.predictions
    pd.testing.assert_frame_equal(a.loc[a.date <= last, cols], b.loc[b.date <= last, cols], check_exact=True)
    assert not a.loc[a.date <= last, "actual"].equals(b.loc[b.date <= last, "actual"])
    assert not a.loc[a.date > last, "peers"].equals(b.loc[b.date > last, "peers"])
    for frame in [base.refits, stressed.refits]:
        assert (frame.last_label == frame.refit_date).all()
    pd.testing.assert_frame_equal(
        base.refits.query("refit_date <= @last"),
        stressed.refits.query("refit_date <= @last"),
        check_exact=True,
    )


def test_peer_lags_are_at_both_fit_and_score_time() -> None:
    data, _ = example_panel()
    inputs = design_matrices(data, "B")
    for name, lag in [("lag1", 1), ("stale", 252)]:
        np.testing.assert_array_equal(inputs[name][lag:, 6:], inputs["peers"][:-lag, 6:])
        np.testing.assert_array_equal(inputs[name][:, :6], inputs["own"])
        assert np.isnan(inputs[name][:lag, 6:]).all()
    np.testing.assert_array_equal(inputs["symmetric"], inputs["own"][:, :4])


def test_balanced_panel_and_parallel_replay() -> None:
    data, plan = example_panel()
    one = forecast_panel(data, plan)
    many = forecast_panel(data, plan, jobs=2)
    pd.testing.assert_frame_equal(one.predictions, many.predictions, check_exact=True)
    pd.testing.assert_frame_equal(one.refits, many.refits, check_exact=True)
    x = one.predictions
    validate_ledger(x, data.index, plan)
    for damaged in (
        x.iloc[:-1],
        pd.concat([x, x.iloc[:1]]),
        x.assign(gjr=np.nan),
        x.assign(label_date=x.date),
        x.assign(refit_date=x.label_date),
        x.assign(ewma=-1),
        x.assign(industry="unknown"),
        x.assign(horizon=21),
    ):
        with pytest.raises(ValueError):
            validate_ledger(damaged, data.index, plan)


def test_panel_rejects_insufficient_missing_or_ill_ordered_history() -> None:
    data, plan = example_panel()
    with pytest.raises(ValueError, match="history"):
        forecast_member(data, "A", replace(plan, train=500))
    with pytest.raises(ValueError, match="history"):
        forecast_member(data.iloc[:608], "A", plan)
    for bad in [data.iloc[::-1], data.iloc[:, :-1], data.assign(B=np.nan), data.assign(A=-1)]:
        with pytest.raises(ValueError):
            forecast_panel(bad, plan)
