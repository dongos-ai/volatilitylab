"""System-level no-look-ahead test: appending later data must never rewrite history.

Two synthetic runs share the same configuration and start date and differ only in their end
date: run A ends at ``D1``, run B at a later ``D2``. The synthetic generator is range-independent
(the value on a date depends only on ticker, seed and date), so A's prices are exactly B's
prices truncated at D1 -- which the tests verify first. If any stage of the pipeline used
information from after a session's close, a quantity dated ``t <= D1`` could differ between the
runs. The tests therefore require, for every horizon, bit-identical walk-forward forecasts,
intervals, baselines and refit dates for all out-of-sample dates ``<= D1``; identical causal
regime posteriors; and identical backtest paths before D1's final session (A liquidates there).

An extend-the-data comparison only detects look-ahead that crosses D1, so D1 is placed where a
peek past it is most likely to show. Two scenarios (each a separate run A; B is shared), both at
least ``MIN_SESSIONS_AFTER_D1`` sessions before B's end so that both runs use the full configured
calibration window (checked: a shorter history would shrink the calibration size, which
legitimately changes every interval):

* ``forecast_refit`` -- D1 is a refit date of B's 20-session (backtest) schedule, after B's
  holdout start. At h=20 A's last refit (and its latest forecast) is at D1 and uses exactly the
  labels observable at D1, so a fit that used a single later label would differ from B's fit at
  D1; and A's latest forecast must coincide with B's historical forecast at D1. The 5-session
  schedule starts at a different first refit (``T0 = min_train + C + 2h - 2``), so D1 falls
  inside a prediction block at h=5, which exercises a truncated final block instead.
* ``regime_refit`` -- D1 is the first session scored by one of B's walk-forward regime fits, so
  A's last regime fit ends the session before D1; a regime fit that peeked at any later session
  would differ between the runs. (The 21-session forecast and 63-session regime schedules never
  put a forecast refit date within a few sessions after a regime fit, hence two scenarios.)

With ``tune=False`` the hyper-parameters are fixed, so all of this is provable. The tuned variant
is discussed and tested (conditionally) at the end of the module.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.backtesting.comparison import STRATEGY_KEYS
from src.config import BACKTEST_HORIZON, ResearchConfig
from src.pipeline import ResearchResult, run_research

pytestmark = pytest.mark.slow

TODAY = date(2026, 9, 29)
START = "2016-01-01"
END_B = "2026-06-30"
MIN_SESSIONS_AFTER_D1 = 250
FORECAST_COLUMNS = ["pred_ml", "lower", "upper", "pred_hist", "pred_ewma", "refit_date"]


def _config(end: str, tune: bool, horizon: int) -> ResearchConfig:
    return ResearchConfig(horizon=horizon).with_updates(
        data={"mode": "synthetic", "ticker": "SPY", "benchmark": "SPY", "start": START, "end": end,
              "synthetic_seed": 7},
        model={"tune": tune},
    )


def _choose_d1(run: ResearchResult, scenario: str) -> pd.Timestamp:
    """Latest candidate date of ``run`` for ``scenario`` that lies well before the run's end."""
    idx = run.features.index
    if scenario == "forecast_refit":   # a refit date of the backtest-horizon schedule, in the holdout
        wf = run.forecasts[BACKTEST_HORIZON]
        candidates = pd.DatetimeIndex(wf.refits["refit_date"])
        candidates = candidates[candidates > wf.holdout_start]
    elif scenario == "regime_refit":   # first session scored by a walk-forward regime fit
        refits = run.regimes.refits
        candidates = pd.DatetimeIndex(refits.loc[refits["kind"] == "walk_forward", "predict_start"])
    else:  # pragma: no cover - test configuration error
        raise ValueError(scenario)
    pos = idx.get_indexer(candidates)
    ok = (pos >= 0) & (pos <= len(idx) - 1 - MIN_SESSIONS_AFTER_D1)
    assert ok.any(), f"no {scenario} date satisfies the D1 constraints; lengthen run B"
    return candidates[ok][-1]


@pytest.fixture(scope="module")
def run_b() -> ResearchResult:
    """Later end date; horizon 5 so that both horizons (5 and 20) are computed."""
    return run_research(_config(END_B, tune=False, horizon=5), today=TODAY)


@pytest.fixture(scope="module", params=["forecast_refit", "regime_refit"])
def scenario(request: pytest.FixtureRequest) -> str:
    return request.param


@pytest.fixture(scope="module")
def d1(run_b: ResearchResult, scenario: str) -> pd.Timestamp:
    return _choose_d1(run_b, scenario)


@pytest.fixture(scope="module")
def run_a(d1: pd.Timestamp) -> ResearchResult:
    return run_research(_config(d1.date().isoformat(), tune=False, horizon=5), today=TODAY)


# ---------------------------------------------------------------------------------------
# Preconditions: same data up to D1, D1 on a refit boundary, full calibration in both runs
# ---------------------------------------------------------------------------------------
def test_preconditions(run_a: ResearchResult, run_b: ResearchResult, d1: pd.Timestamp, scenario: str) -> None:
    assert run_a.last_session == d1 < run_b.last_session
    assert len(run_b.features.loc[d1:]) - 1 >= MIN_SESSIONS_AFTER_D1
    # range independence of the synthetic path: A's data are B's data truncated at D1
    pd.testing.assert_frame_equal(run_a.prices, run_b.prices.loc[:d1], check_exact=True)
    assert run_a.features.index[0] == run_b.features.index[0]
    assert set(run_a.forecasts) == set(run_b.forecasts) == {5, BACKTEST_HORIZON}
    for h in (5, BACKTEST_HORIZON):
        cal = run_a.config.model.calibration_size
        assert run_a.forecasts[h].calibration_size == run_b.forecasts[h].calibration_size == cal == 252
        assert run_a.forecasts[h].tuning is None and run_b.forecasts[h].tuning is None
        assert run_a.forecasts[h].params == run_b.forecasts[h].params
    if scenario == "forecast_refit":
        # D1 is a refit date of B's backtest-horizon schedule and A's last refit, inside B's holdout
        assert d1 in set(run_b.forecasts[BACKTEST_HORIZON].refits["refit_date"])
        assert run_a.forecasts[BACKTEST_HORIZON].refits["refit_date"].iloc[-1] == d1
        assert d1 > run_b.forecasts[BACKTEST_HORIZON].holdout_start
    else:
        # A's last walk-forward regime fit ends the session before D1 and scores only D1
        prev_session = run_a.regimes.probabilities.index[-2]
        wf_fits = run_a.regimes.refits.loc[run_a.regimes.refits["kind"] == "walk_forward"]
        assert wf_fits["refit_date"].iloc[-1] == prev_session
        assert run_a.regimes.fit_dates.iloc[-1] == prev_session
        assert d1 in set(run_b.regimes.refits["predict_start"])


def test_features_and_returns_do_not_change_when_data_are_appended(run_a: ResearchResult,
                                                                   run_b: ResearchResult,
                                                                   d1: pd.Timestamp) -> None:
    pd.testing.assert_frame_equal(run_a.features, run_b.features.loc[:d1], check_exact=True)
    pd.testing.assert_frame_equal(run_a.regime_features, run_b.regime_features.loc[:d1], check_exact=True)
    pd.testing.assert_series_equal(run_a.returns, run_b.returns.loc[:d1], check_exact=True)


# ---------------------------------------------------------------------------------------
# Forecasts
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("h", [5, BACKTEST_HORIZON])
def test_historical_forecasts_are_point_in_time(run_a: ResearchResult, run_b: ResearchResult,
                                                d1: pd.Timestamp, h: int) -> None:
    wa, wb = run_a.forecasts[h], run_b.forecasts[h]
    pa, pb = wa.predictions, wb.predictions.loc[:d1]
    assert wa.oos_start == wb.oos_start
    assert pa.index.equals(pb.index) and pa.index[-1] == d1
    pd.testing.assert_frame_equal(pa[FORECAST_COLUMNS], pb[FORECAST_COLUMNS], check_exact=True)

    # a label appears only once it is observable: A lacks exactly the labels observed after D1
    observable = (pb["label_date"] <= d1).to_numpy()
    assert int((~observable).sum()) == h
    pd.testing.assert_series_equal(pa["y_true"][observable], pb["y_true"][observable], check_exact=True)
    assert pa["y_true"][~observable].isna().all() and pb["y_true"][~observable].notna().all()

    # every refit that A made is B's refit with identical training / calibration rows and quantiles
    ra = wa.refits
    rb = wb.refits.loc[wb.refits["refit_date"] <= d1].reset_index(drop=True)
    assert len(ra) == len(rb)
    same = [c for c in ra.columns if c != "predict_end"]
    pd.testing.assert_frame_equal(ra[same], rb[same], check_exact=True)
    pd.testing.assert_series_equal(ra["predict_end"].iloc[:-1], rb["predict_end"].iloc[:-1], check_exact=True)
    assert ra["predict_end"].iloc[-1] == d1


@pytest.mark.parametrize("h", [5, BACKTEST_HORIZON])
def test_latest_forecast_is_what_the_walk_forward_would_have_made(run_a: ResearchResult,
                                                                  run_b: ResearchResult,
                                                                  d1: pd.Timestamp, h: int) -> None:
    latest = run_a.forecasts[h].latest
    row = run_b.forecasts[h].predictions.loc[d1]
    refits_b = run_b.forecasts[h].refits.set_index("refit_date")
    assert latest.date == d1
    assert latest.hist_vol == row["pred_hist"] and latest.ewma_vol == row["pred_ewma"]
    if d1 in refits_b.index:
        # On a refit boundary A's latest fit and B's historical fit at D1 use identical rows.
        fit = refits_b.loc[d1]
        assert latest.point == row["pred_ml"]
        assert latest.lower == row["lower"] and latest.upper == row["upper"]
        assert (latest.q_lo, latest.q_hi) == (fit["q_lo"], fit["q_hi"])
        assert latest.train_start == fit["train_start"] and latest.train_end == fit["train_end"]
        assert latest.cal_start == fit["cal_start"] and latest.cal_end == fit["cal_end"]
        assert latest.cal_model_train_end == fit["cal_model_train_end"]
        assert latest.n_train == fit["n_train"] and latest.n_cal == fit["n_cal"]
    else:
        # Mid-block: B's forecast at D1 came from an older fit; A's latest model legitimately saw
        # more labels (all observable at D1), none observable only after D1.
        fit = refits_b.loc[row["refit_date"]]
        assert row["refit_date"] < d1
        assert fit["train_end"] < latest.train_end
        assert latest.train_end_label_date == d1


# ---------------------------------------------------------------------------------------
# Regimes
# ---------------------------------------------------------------------------------------
def test_causal_regime_probabilities_do_not_change(run_a: ResearchResult, run_b: ResearchResult,
                                                   d1: pd.Timestamp) -> None:
    ga, gb = run_a.regimes, run_b.regimes
    assert ga.oos_start == gb.oos_start
    assert ga.probabilities.index[-1] == d1
    pd.testing.assert_frame_equal(ga.probabilities, gb.probabilities.loc[:d1], check_exact=True)
    pd.testing.assert_series_equal(ga.assignments, gb.assignments.loc[:d1], check_exact=True)
    pd.testing.assert_series_equal(ga.fit_dates, gb.fit_dates.loc[:d1], check_exact=True)
    # Posteriors are often exactly 0/1 (underflow), so also compare what each walk-forward fit
    # produced (component-match distances, EM iterations, state descriptions): A's fits must be
    # B's fits. Only the prediction range of A's last fit is truncated at D1.
    fa = ga.refits.loc[ga.refits["kind"] == "walk_forward"].reset_index(drop=True)
    fb = gb.refits.loc[gb.refits["kind"] == "walk_forward"]
    fb = fb.loc[fb["refit_date"] < d1].reset_index(drop=True)
    assert len(fa) == len(fb) > 0
    truncated = ["predict_end", "n_predict"]
    same = [c for c in fa.columns if c not in truncated]
    pd.testing.assert_frame_equal(fa[same], fb[same], check_exact=True)
    pd.testing.assert_frame_equal(fa[truncated].iloc[:-1], fb[truncated].iloc[:-1], check_exact=True)
    assert fa["predict_end"].iloc[-1] == d1
    # Sensitivity check of this comparison: the RETROSPECTIVE (in-sample, look-ahead) posteriors
    # come from a fit on all sessions and must differ once later sessions are added.
    assert ga.retrospective is not None and gb.retrospective is not None
    states = [f"S{k}" for k in range(1, ga.n_states + 1)]
    assert not ga.retrospective[states].equals(gb.retrospective.loc[:d1, states])


# ---------------------------------------------------------------------------------------
# Backtest
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("section", ["net", "gross"])
def test_backtest_paths_do_not_change_before_the_final_session(run_a: ResearchResult, run_b: ResearchResult,
                                                               d1: pd.Timestamp, section: str) -> None:
    bt_a, bt_b = run_a.backtest, run_b.backtest
    assert bt_a.start == bt_b.start
    for key in STRATEGY_KEYS:
        res_a, res_b = getattr(bt_a, section)[key], getattr(bt_b, section)[key]
        da, db = res_a.daily, res_b.daily.loc[:d1]
        assert da.index.equals(db.index) and da.index[-1] == d1
        before = da.index < d1
        pd.testing.assert_series_equal(da.loc[before, "equity"], db.loc[before, "equity"], check_exact=True)
        pd.testing.assert_frame_equal(da.loc[before], db.loc[before], check_exact=True)
        ta = res_a.trades.loc[res_a.trades["date"] < d1].reset_index(drop=True)
        tb = res_b.trades.loc[res_b.trades["date"] < d1].reset_index(drop=True)
        pd.testing.assert_frame_equal(ta, tb, check_exact=True)

        # D1 itself: same executed signal and pre-liquidation exposure; A then exits at the close,
        # which costs exactly cost_rate * holdings and is the only difference.
        a_last, b_last = da.loc[d1], db.loc[d1]
        assert np.array_equal([a_last["signal_weight"]], [b_last["signal_weight"]], equal_nan=True)
        assert a_last["exposure"] == b_last["exposure"]
        exit_cost = a_last["cost"] - b_last["cost"]
        assert exit_cost == pytest.approx(res_a.cost_rate * b_last["holdings_value"], rel=1e-9, abs=1e-9)
        assert a_last["equity"] == pytest.approx(b_last["equity"] - exit_cost, rel=1e-12)
        assert a_last["weight"] == 0.0


# ---------------------------------------------------------------------------------------
# Tuned variant
# ---------------------------------------------------------------------------------------
# With tune=True the ML predictions of the two runs are NOT required to match, even for dates
# before A's holdout start, and a mismatch would not indicate leakage:
# * hyper-parameters are selected by mean QLIKE over each run's OWN development segment, whose
#   extent depends on the end date (dev = labelled OOS rows before the final 30% holdout and its
#   h-row gap). B's dev segment is longer than A's, so the two selections average over different
#   rows and may pick different candidates;
# * the selected parameters are used by EVERY refit, so a different pick changes all ML
#   predictions and intervals, including the earliest ones;
# * each selection only uses labels observable before its own holdout begins. With D1 after B's
#   holdout start, B's selection used only labels observable before D1 -- B's history at dates
#   <= D1 was computable as of D1 -- but A, ending at D1, splits its data differently.
# What IS provable: given identical selected parameters every fit is a pure function of its
# rows (all <= T - h), the parameters and the seed, so the ML columns must then be identical;
# the baselines, refit dates and regime posteriors never depend on the parameters. The test
# asserts the unconditional parts and skips the ML comparison (with the reason) only if the two
# selections differ.
@pytest.fixture(scope="module")
def d1_tuned(run_b: ResearchResult) -> pd.Timestamp:
    """Not parametrised: one tuned pair is enough (and each tuned run is the slowest)."""
    return _choose_d1(run_b, "forecast_refit")


@pytest.fixture(scope="module")
def tuned_pair(d1_tuned: pd.Timestamp) -> tuple[ResearchResult, ResearchResult]:
    b = run_research(_config(END_B, tune=True, horizon=BACKTEST_HORIZON), today=TODAY)
    a = run_research(_config(d1_tuned.date().isoformat(), tune=True, horizon=BACKTEST_HORIZON), today=TODAY)
    return a, b


def test_tuned_runs_share_history_given_the_same_selected_parameters(
        tuned_pair: tuple[ResearchResult, ResearchResult], d1_tuned: pd.Timestamp) -> None:
    a, b = tuned_pair
    d1 = d1_tuned
    h = BACKTEST_HORIZON
    wa, wb = a.forecasts[h], b.forecasts[h]
    idx = b.features.index
    assert wa.tuning is not None and wb.tuning is not None
    assert wa.calibration_size == wb.calibration_size == 252
    # each run's selection uses only labels observable before its own holdout starts ...
    for run, wf in ((a, wa), (b, wb)):
        pos = run.features.index.get_indexer([wf.dev_end, wf.holdout_start])
        assert pos[0] + h < pos[1]
    # ... so B's parameters were fixed by labels observable before D1
    assert idx.get_loc(wb.dev_end) + h < idx.get_loc(d1)

    pa, pb = wa.predictions, wb.predictions.loc[:d1]
    assert pa.index.equals(pb.index)
    independent = ["pred_hist", "pred_ewma", "refit_date"]
    pd.testing.assert_frame_equal(pa[independent], pb[independent], check_exact=True)
    pd.testing.assert_frame_equal(a.regimes.probabilities, b.regimes.probabilities.loc[:d1], check_exact=True)
    eq_a, eq_b = a.backtest.net["buy_hold"].daily["equity"], b.backtest.net["buy_hold"].daily["equity"]
    pd.testing.assert_series_equal(eq_a.loc[eq_a.index < d1], eq_b.loc[eq_b.index < d1], check_exact=True)

    if wa.params != wb.params:
        pytest.skip(f"tuning selected different parameters ({wa.params} vs {wb.params}); the ML forecasts "
                    "then legitimately differ (see the module comment), so they are not compared")
    ml = ["pred_ml", "lower", "upper"]
    pd.testing.assert_frame_equal(pa[ml], pb[ml], check_exact=True)
    for key in STRATEGY_KEYS:
        da, db = a.backtest.net[key].daily, b.backtest.net[key].daily
        pd.testing.assert_frame_equal(da.loc[da.index < d1], db.loc[db.index < d1], check_exact=True)
