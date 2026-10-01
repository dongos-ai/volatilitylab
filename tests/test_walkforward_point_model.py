"""Walk-forward tests for the default ``point_model_training="all_observable"`` layout.

In this layout each refit at session T makes two fits of the same specification:

* the **point model** on every row whose label is observable at the close of T (``p <= T - h``);
  it produces the forecasts for rows ``T ..``;
* the **companion (calibration) model** on the purged rows before the calibration segment
  (``p <= c0 - h``); its log residuals on the calibration rows ``c0 .. T - h`` set the interval
  quantiles, which are applied to the point forecasts.

Fixtures and the hand-derived layout constants come from tests/test_walkforward.py
(N = 840 modelling rows, h = 5, min_train 200, calibration 100, refit every 20, T0 = 308).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

import src.models.walkforward as wf
from src.models.intervals import apply_interval, calibrate_log_residual_interval
from src.models.ml import make_model
from src.models.splits import make_refit_window, assert_no_overlap
from src.models.walkforward import REFIT_COLUMNS, run_walkforward
from tests.test_walkforward import (
    DEV_END,
    H,
    HOLD0,
    N_REFITS,
    N_ROWS,
    T0,
    WARMUP,
    _perturbed,
    _Recorder,
    build_inputs,
    positions,
    run,
    simulate_returns,
    small_cfg,
    small_grids,
)

CAL = 100


def point_cfg(**kw):
    return small_cfg(point_model_training="all_observable", **kw)


@pytest.fixture(scope="module")
def returns() -> np.ndarray:
    return simulate_returns()


@pytest.fixture(scope="module")
def inputs(returns):
    return build_inputs(returns, H, point_cfg())


@pytest.fixture(scope="module")
def point_run(returns):
    with small_grids():
        return run(returns, point_cfg())


@pytest.fixture(scope="module")
def point_tuned_run(returns):
    with small_grids():
        return run(returns, point_cfg(tune=True))


def test_window_point_rows_are_every_observable_label() -> None:
    w = make_refit_window(400, H, CAL)
    np.testing.assert_array_equal(w.point_train_idx, np.arange(0, 400 - H + 1))
    assert w.point_train_idx.max() + H == 400            # the newest label resolves exactly at T
    np.testing.assert_array_equal(w.train_idx, np.arange(0, 400 - H - CAL + 1 - H + 1))
    rolling = make_refit_window(400, H, CAL, max_train_size=150)
    np.testing.assert_array_equal(rolling.point_train_idx, np.arange(400 - H - 150 + 1, 400 - H + 1))
    assert_no_overlap(w, H)
    bad = make_refit_window(400, H, CAL)
    leaky = type(bad)(bad.refit_pos, bad.train_idx, bad.cal_idx, bad.predict_idx,
                      np.arange(0, 400 - H + 2))          # one label observable only at T + 1
    with pytest.raises(AssertionError, match="point-model training row"):
        assert_no_overlap(leaky, H)


def test_layout_point_model(point_run, inputs) -> None:
    X, _, _ = inputs
    dates = X.index
    rf = point_run.refits
    assert list(rf.columns) == REFIT_COLUMNS and len(rf) == N_REFITS
    assert point_run.point_model_training == "all_observable"
    T = positions(dates, rf["refit_date"])
    np.testing.assert_array_equal(positions(dates, rf["train_end"]), T - H)          # every observable label
    np.testing.assert_array_equal(rf["n_train"], T - H + 1)
    np.testing.assert_array_equal(positions(dates, rf["cal_end"]), T - H)
    np.testing.assert_array_equal(positions(dates, rf["cal_start"]), T - H - CAL + 1)
    np.testing.assert_array_equal(positions(dates, rf["cal_model_train_end"]), T - H - CAL + 1 - H)   # c0 - h
    np.testing.assert_array_equal(rf["n_cal_model_train"], T - 2 * H - CAL + 2)
    assert (rf["cal_model_train_start"] == dates[0]).all() and (rf["train_start"] == dates[0]).all()
    assert (rf["n_cal"] == CAL).all()


def test_point_forecasts_and_companion_intervals(point_run, inputs) -> None:
    X, y, _ = inputs
    dates = X.index
    cfg = point_cfg()
    for k in (0, 9, N_REFITS - 1):
        row = point_run.refits.iloc[k]
        point_model = point_run.models[row["refit_date"]]
        block = point_run.predictions.loc[row["predict_start"]:row["predict_end"]]
        pred = point_model.predict(X.loc[block.index])
        np.testing.assert_array_equal(block["pred_ml"].to_numpy(), pred)
        # rebuild the companion model independently: same spec, rows 0 .. c0 - h
        c0 = dates.get_loc(row["cal_start"])
        comp = make_model(cfg.model, point_run.params, random_seed=cfg.random_seed)
        train_rows = np.arange(0, c0 - H + 1)
        comp.fit(X.iloc[train_rows], y.iloc[train_rows])
        cal = X.loc[row["cal_start"]:row["cal_end"]]
        q = calibrate_log_residual_interval(y.loc[cal.index].to_numpy(), comp.predict(cal), cfg.interval_coverage)
        assert q == (row["q_lo"], row["q_hi"])
        lo, hi = apply_interval(pred, *q)
        np.testing.assert_array_equal(block["lower"].to_numpy(), lo)
        np.testing.assert_array_equal(block["upper"].to_numpy(), hi)
        # the stored model is the point model (fresher), not the companion
        assert not np.array_equal(point_model.predict(cal), comp.predict(cal))


def test_every_fit_uses_only_observable_labels(returns, inputs, monkeypatch) -> None:
    X, y, _ = inputs
    dates = X.index
    real = wf.make_model
    _Recorder.registry = []
    monkeypatch.setattr(wf, "make_model", lambda name, params=None, random_seed=42: _Recorder(
        real(name, params, random_seed)))
    monkeypatch.setenv("AQRT_N_JOBS", "1")
    with small_grids():
        run(returns, point_cfg(tune=True))
    fits = _Recorder.registry
    # serial execution keeps schedule order: 7 tuning windows x 3 candidates, then one
    # (companion, point) pair per refit and for the latest forecast
    n_tuning = 21
    assert len(fits) == n_tuning + 2 * (N_REFITS + 1)
    tuning, walk = fits[:n_tuning], fits[n_tuning:]
    companions, points = walk[0::2], walk[1::2]
    for m in fits:
        assert len(m.predict_indexes) == 1
        np.testing.assert_array_equal(m.fit_y, y.to_numpy()[positions(dates, m.fit_index)])   # true labels
    for m in companions:
        train, cal = positions(dates, m.fit_index), positions(dates, m.predict_indexes[0])
        assert cal.size == CAL
        T = int(cal.max()) + H                                   # calibration rows end at T - h
        assert train.max() + H <= cal.min()                      # purged before the calibration segment
    for m in points + tuning:
        train, pred = positions(dates, m.fit_index), positions(dates, m.predict_indexes[0])
        T = int(pred.min())
        assert train.max() == T - H                              # the newest observable label, never later
    for m in tuning:
        assert positions(dates, m.predict_indexes[0]).max() <= DEV_END   # tuning scores dev rows only
    # each companion belongs to the point fit made at the same refit
    for comp, pt in zip(companions, points):
        assert positions(dates, comp.predict_indexes[0]).max() + H == positions(dates, pt.predict_indexes[0]).min()


@pytest.mark.parametrize("tune,cut", [(False, T0 + 1), (False, 589), (True, HOLD0)])
def test_no_future_information_point_model(returns, point_run, point_tuned_run, tune: bool, cut: int) -> None:
    """Perturb every return from ``cut`` on and recompute features, targets and baselines:
    forecasts, intervals and refits before the cut must be bit-identical."""
    ref = point_tuned_run if tune else point_run
    cfg = point_cfg(tune=tune)
    X_alt, y_alt, base_alt = build_inputs(_perturbed(returns, WARMUP + cut), H, cfg)
    with small_grids():
        alt = run_walkforward(X_alt, y_alt, base_alt, H, cfg)
    dates = ref.predictions.index
    cut_date = build_inputs(returns, H, cfg)[0].index[cut]
    before = dates < cut_date
    assert before.sum() == cut - T0
    cols = ["pred_ml", "lower", "upper", "pred_hist", "pred_ewma", "refit_date", "segment", "fold"]
    pd.testing.assert_frame_equal(ref.predictions.loc[before, cols], alt.predictions.loc[before, cols],
                                  check_exact=True)
    rf_before = ref.refits["refit_date"] < cut_date
    pd.testing.assert_frame_equal(ref.refits[rf_before], alt.refits[alt.refits["refit_date"] < cut_date],
                                  check_exact=True)
    after = dates >= cut_date
    assert (ref.predictions.loc[after, "pred_ml"] != alt.predictions.loc[after, "pred_ml"]).mean() > 0.9
    if tune:
        pd.testing.assert_frame_equal(ref.tuning, alt.tuning, check_exact=True)


@pytest.mark.parametrize("cut", [449, 829])
def test_truncated_history_gives_identical_forecasts(returns, point_run, cut: int) -> None:
    with small_grids():
        short = run(returns[:WARMUP + cut], point_cfg())
    ref_p = point_run.predictions.iloc[:cut - T0]
    cols = ["pred_ml", "lower", "upper", "refit_date"]
    pd.testing.assert_frame_equal(short.predictions[cols], ref_p[cols], check_exact=True)
    # the truncated run's latest forecast (T = cut - 1) equals the full run's refit at that session
    assert (short.latest.point, short.latest.lower, short.latest.upper) == tuple(
        ref_p[["pred_ml", "lower", "upper"]].iloc[-1])


def test_latest_forecast_point_model(point_run, inputs) -> None:
    X, y, _ = inputs
    dates = X.index
    lt = point_run.latest
    # T = N - 1 = 839: point model rows 0 .. 834 (every observable label); companion rows 0 .. 730;
    # calibration rows 735 .. 834
    assert lt.point_model_training == "all_observable"
    assert lt.train_end == dates[N_ROWS - 1 - H] and lt.n_train == N_ROWS - H
    assert lt.train_end_label_date == dates[N_ROWS - 1] == lt.date
    assert lt.cal_model_train_end == dates[730]
    assert lt.cal_start == dates[735] and lt.cal_end == dates[834] and lt.n_cal == CAL
    assert lt.point == point_run.latest_model.predict(X.iloc[[-1]])[0]
    assert lt.lower == lt.point * math.exp(lt.q_lo) and lt.upper == lt.point * math.exp(lt.q_hi)
    assert lt.lower >= 0
    assert lt.date not in point_run.models          # stored separately from historical predictions


def test_parallel_equals_serial_point_model(returns, point_tuned_run, monkeypatch) -> None:
    monkeypatch.setenv("AQRT_N_JOBS", "1")
    with small_grids():
        serial = run(returns, point_cfg(tune=True))
    pd.testing.assert_frame_equal(serial.predictions, point_tuned_run.predictions, check_exact=True)
    pd.testing.assert_frame_equal(serial.refits, point_tuned_run.refits, check_exact=True)
    assert serial.latest == point_tuned_run.latest
