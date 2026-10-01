"""Tests for purged walk-forward splitting (src/models/splits.py, contract §0)."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from src.data.errors import InsufficientHistoryError
from src.models.splits import (
    RefitWindow,
    assert_no_overlap,
    assign_segments,
    first_refit_position,
    holdout_size,
    insufficient_history_message,
    make_refit_window,
    make_walkforward_schedule,
    minimum_rows_required,
)


# ---------------------------------------------------------------------------------------
# make_refit_window: exact §0 arithmetic
# ---------------------------------------------------------------------------------------
def test_refit_window_hand_example() -> None:
    # T=50, h=5, cal=10: observable labels p <= 45; cal = 36..45 (c0 = 50-5-10+1 = 36);
    # train p <= c0 - h = 31 -> 0..31; predict = [50]
    w = make_refit_window(50, horizon=5, cal_size=10)
    np.testing.assert_array_equal(w.cal_idx, np.arange(36, 46))
    np.testing.assert_array_equal(w.train_idx, np.arange(0, 32))
    np.testing.assert_array_equal(w.predict_idx, np.array([50]))
    assert w.train_idx.dtype == np.int64 and w.cal_idx.dtype == np.int64
    # training row 31's target covers returns 32..36 and is observable at the close of 36 = c0
    assert w.train_idx.max() + 5 == w.cal_idx.min()
    # calibration row 45's target covers 46..50, observable exactly at the refit close
    assert w.cal_idx.max() + 5 == 50


def test_refit_window_rolling_and_predict_until() -> None:
    w = make_refit_window(50, horizon=5, cal_size=10, max_train_size=10, predict_until=55)
    np.testing.assert_array_equal(w.train_idx, np.arange(22, 32))   # last 10 rows ending at 31
    np.testing.assert_array_equal(w.predict_idx, np.arange(50, 55))
    w2 = make_refit_window(50, horizon=5, cal_size=10, first_pos=20)
    np.testing.assert_array_equal(w2.train_idx, np.arange(20, 32))


def test_refit_window_rejects_infeasible() -> None:
    with pytest.raises(ValueError):
        make_refit_window(10, horizon=5, cal_size=10)            # c0 = -4 < 0
    with pytest.raises(ValueError):
        make_refit_window(18, horizon=5, cal_size=10)            # c0 = 4 -> train_end = -1: no rows
    # T=19: c0 = 5, train_end = 0 -> exactly one training row
    np.testing.assert_array_equal(make_refit_window(19, horizon=5, cal_size=10).train_idx, np.array([0]))
    with pytest.raises(ValueError):
        make_refit_window(50, horizon=5, cal_size=10, predict_until=50)


def test_refit_window_smallest_feasible() -> None:
    # T=20, h=5, cal=10 -> c0 = 6, train_end = 1 -> train = [0, 1]
    w = make_refit_window(20, horizon=5, cal_size=10)
    np.testing.assert_array_equal(w.train_idx, np.array([0, 1]))


# ---------------------------------------------------------------------------------------
# requirements
# ---------------------------------------------------------------------------------------
def test_first_refit_and_minimum_rows_hand_checked() -> None:
    # T0 = first_pos + min_train + cal + 2h - 2 = 7 + 100 + 50 + 40 - 2 = 195
    assert first_refit_position(20, 100, 50, first_pos=7) == 195
    assert make_refit_window(195, 20, 50, first_pos=7).n_train == 100
    assert make_refit_window(194, 20, 50, first_pos=7).n_train == 99
    # defaults: 504 train + 19 purge + 252 cal + 19 purge + 230 eval + 20 unlabeled = 1044
    assert minimum_rows_required(20, 504, 252, 230) == 1044
    # h=1 has no purge rows: 10 + 0 + 5 + 0 + 3 + 1 = 19
    assert minimum_rows_required(1, 10, 5, 3) == 19


@pytest.mark.parametrize("h,min_train,cal,min_eval", [(1, 10, 5, 3), (5, 30, 12, 7), (20, 50, 40, 25)])
def test_minimum_rows_required_is_exact(h: int, min_train: int, cal: int, min_eval: int) -> None:
    need = minimum_rows_required(h, min_train, cal, min_eval)
    for n_rows, expected_labelled in ((need, min_eval), (need - 1, min_eval - 1)):
        sched = make_walkforward_schedule(n_rows, h, min_train, cal, refit_every=3)
        t0 = sched[0].refit_pos
        labelled_oos = (n_rows - 1 - h) - t0 + 1
        assert labelled_oos == expected_labelled


def test_insufficient_history_error_message() -> None:
    # A single refit needs T0 + 1 rows: T0 = 50 + 40 + 2*20 - 2 = 128 (0-based), so
    # 50 train + 19 purge + 40 cal + 19 unobservable + 1 forecast row = 129 rows. The forecast
    # row needs no label, so the h unlabeled rows of minimum_rows_required are NOT required here.
    with pytest.raises(InsufficientHistoryError) as exc:
        make_walkforward_schedule(100, horizon=20, min_train=50, cal_size=40, refit_every=5)
    msg = str(exc.value)
    assert "100 modelling rows are available but 129 are needed" in msg
    assert "50 minimum training rows" in msg and "40 calibration rows" in msg and "Remedies" in msg
    with pytest.raises(InsufficientHistoryError) as exc128:
        make_walkforward_schedule(128, horizon=20, min_train=50, cal_size=40, refit_every=5)
    assert "128 modelling rows are available but 129 are needed" in str(exc128.value)
    sched = make_walkforward_schedule(129, horizon=20, min_train=50, cal_size=40, refit_every=5)
    assert len(sched) == 1 and sched[0].refit_pos == 128 and sched[0].n_train == 50
    np.testing.assert_array_equal(sched[0].predict_idx, [128])

    msg2 = insufficient_history_message(900, 20, 504, 252, 230)
    for part in ("900", "1044", "504 minimum training rows", "252 calibration rows",
                 "230 labelled out-of-sample evaluation rows", "Remedies", "earlier start date"):
        assert part in msg2
    assert msg2.count("19 purge gap") == 2
    # The pipeline always computes the 20-session (backtest) forecast and a 5-session run needs
    # fewer rows, so "switch to the shorter horizon" would be a remedy that never helps.
    assert "5-session" not in msg2 and "shorter" not in msg2


# ---------------------------------------------------------------------------------------
# schedules: many parameter combinations
# ---------------------------------------------------------------------------------------
COMBOS = list(itertools.product(
    [1, 5, 20],          # horizon
    [1, 10, 37],         # calibration size
    [1, 30],             # min_train
    [1, 7, 21],          # refit_every
    [None, 40],          # max_train_size
    [0, 13],             # first_pos
))


@pytest.mark.parametrize("h,cal,min_train,every,max_train,first_pos", COMBOS)
def test_schedule_properties(h: int, cal: int, min_train: int, every: int, max_train: int | None,
                             first_pos: int) -> None:
    if max_train is not None and max_train < min_train:
        pytest.skip("rolling window smaller than min_train is rejected")
    n_rows = first_pos + min_train + cal + 2 * h + 150
    sched = make_walkforward_schedule(n_rows, h, min_train, cal, every, first_pos=first_pos,
                                      max_train_size=max_train)
    t0 = first_pos + min_train + cal + 2 * h - 2
    assert sched[0].refit_pos == t0
    # prediction blocks tile [T0, N) with no gaps and no overlaps
    tiled = np.concatenate([w.predict_idx for w in sched])
    np.testing.assert_array_equal(tiled, np.arange(t0, n_rows))
    for w in sched:
        T = w.refit_pos
        assert_no_overlap(w, h)          # the library check ...
        # ... and independent explicit checks
        c0 = T - h - cal + 1
        np.testing.assert_array_equal(w.cal_idx, np.arange(c0, T - h + 1))
        assert w.train_idx.max() + h <= w.cal_idx.min()       # purge: train target ends <= c0
        assert w.cal_idx.max() + h <= T                       # cal labels observable at T
        # labels unavailable before the horizon: rows p > T - h never used for fitting/calibration
        used = np.concatenate([w.train_idx, w.cal_idx])
        assert used.max() <= T - h
        assert w.predict_idx.min() == T and w.predict_idx.max() == min(T + every, n_rows) - 1
        assert not np.intersect1d(w.train_idx, w.cal_idx).size
        assert not np.intersect1d(used, w.predict_idx).size
        assert w.train_idx.max() == c0 - h
        assert w.n_train >= min_train
        if max_train is None:
            assert w.train_idx.min() == first_pos                 # expanding
            assert w.n_train == T - 2 * h - cal + 2 - first_pos
        else:
            assert w.n_train == min(max_train, c0 - h - first_pos + 1)   # rolling
    if max_train is None:
        sizes = [w.n_train for w in sched]
        assert sizes == sorted(sizes)
        assert len(sched) == 1 or sizes[-1] > sizes[0]


def test_schedule_end_pos_and_errors() -> None:
    sched = make_walkforward_schedule(200, 5, 20, 10, 7, end_pos=120)
    tiled = np.concatenate([w.predict_idx for w in sched])
    np.testing.assert_array_equal(tiled, np.arange(first_refit_position(5, 20, 10), 120))
    with pytest.raises(ValueError):
        make_walkforward_schedule(200, 5, 20, 10, 7, end_pos=201)
    with pytest.raises(ValueError):
        make_walkforward_schedule(200, 5, 20, 10, 7, max_train_size=19)
    with pytest.raises(ValueError):
        make_walkforward_schedule(200, 0, 20, 10, 7)


# ---------------------------------------------------------------------------------------
# assert_no_overlap must catch every leak
# ---------------------------------------------------------------------------------------
def _w(T: int, train: range, cal: range, pred: range) -> RefitWindow:
    return RefitWindow(T, np.arange(train.start, train.stop), np.arange(cal.start, cal.stop),
                       np.arange(pred.start, pred.stop))


def test_assert_no_overlap_accepts_valid() -> None:
    # h=5, T=50: cal 36..45, train 0..31
    assert_no_overlap(_w(50, range(0, 32), range(36, 46), range(50, 53)), 5)


@pytest.mark.parametrize("window", [
    _w(50, range(0, 33), range(36, 46), range(50, 53)),    # train row 32: 32+5 = 37 > c0 = 36
    _w(50, range(0, 32), range(36, 47), range(50, 53)),    # cal row 46: label observable at 51 > 50
    _w(50, range(0, 32), range(36, 46), range(49, 53)),    # prediction before the refit
    _w(50, range(0, 32), range(31, 46), range(50, 53)),    # train/cal overlap (and purge)
    _w(50, range(0, 32), range(36, 46), range(45, 53)),    # cal/predict overlap
    _w(50, range(0, 46), range(0, 0), range(50, 53)),      # no cal, train row 45 + 5 = 50 ok ...
])
def test_assert_no_overlap_rejects_leaks(window: RefitWindow) -> None:
    if window.cal_idx.size == 0:
        assert_no_overlap(window, 5)                       # ... exactly observable: allowed
        bad = RefitWindow(50, np.arange(0, 47), np.arange(0), np.arange(50, 51))
        with pytest.raises(AssertionError):
            assert_no_overlap(bad, 5)
        return
    with pytest.raises(AssertionError):
        assert_no_overlap(window, 5)


def test_assert_no_overlap_rejects_unsorted() -> None:
    bad = RefitWindow(50, np.array([3, 1, 2]), np.arange(36, 46), np.array([50]))
    with pytest.raises(AssertionError):
        assert_no_overlap(bad, 5)


# ---------------------------------------------------------------------------------------
# segments
# ---------------------------------------------------------------------------------------
def test_assign_segments_hand_example() -> None:
    # n_rows=40, oos_start=10, h=2: last labelled row = 37, n = 28 labelled OOS rows
    # holdout = max(ceil(0.3 * 28) = ceil(8.4) = 9, 3) = 9 -> rows 29..37
    # gap = the 2 rows before: 27, 28; dev = 10..26 (17 rows) -> array_split(17, 2) = 9 + 8
    seg = assign_segments(40, 10, 2, 0.3, 3, 2)
    assert list(seg.index) == list(range(10, 40))
    s, f = seg["segment"], seg["fold"]
    assert (s.loc[29:37] == "holdout").all() and (f.loc[29:37] == "H").all()
    assert (s.loc[27:28] == "gap").all() and (f.loc[27:28] == "").all()
    assert (s.loc[10:26] == "dev").all()
    assert (f.loc[10:18] == "D1").all() and (f.loc[19:26] == "D2").all()
    assert (s.loc[38:39] == "unlabeled").all() and (f.loc[38:39] == "").all()


def test_holdout_size_float_rounding_and_minimum() -> None:
    # binary floating point: 0.55 * 100 = 55.00000000000001 and 0.28 * 25 = 7.000000000000001;
    # the exact products are integers, so the holdout must be 55 and 7 (a naive ceil gives 56 and 8)
    assert holdout_size(100, 0.55, 1) == 55
    assert holdout_size(25, 0.28, 1) == 7
    assert holdout_size(10, 0.3, 1) == 3
    assert holdout_size(28, 0.1, 5) == 5          # ceil(2.8) = 3 < min 5
    assert holdout_size(4, 0.3, 10) == 4          # capped at the number of labelled rows
    assert holdout_size(0, 0.3, 10) == 0
    seg = assign_segments(26, 0, 1, 0.28, 1, 1)   # n = 25 labelled rows -> holdout 7
    assert (seg["segment"] == "holdout").sum() == 7


@pytest.mark.parametrize("n_rows,oos,h,frac,min_hold,folds", [
    (500, 100, 5, 0.3, 50, 4), (500, 100, 20, 0.3, 126, 4), (300, 50, 1, 0.5, 10, 3),
    (1000, 400, 20, 0.2, 30, 5), (200, 20, 5, 0.3, 20, 10),
])
def test_assign_segments_invariants(n_rows: int, oos: int, h: int, frac: float, min_hold: int, folds: int) -> None:
    seg = assign_segments(n_rows, oos, h, frac, min_hold, folds)
    pos = seg.index.to_numpy()
    s = seg["segment"].to_numpy()
    last = n_rows - 1 - h
    n_lab = last - oos + 1
    hold = pos[s == "holdout"]
    dev = pos[s == "dev"]
    gap = pos[s == "gap"]
    assert hold.size == holdout_size(n_lab, frac, min_hold)
    assert hold.max() == last and np.all(np.diff(hold) == 1)
    assert np.array_equal(pos[s == "unlabeled"], np.arange(last + 1, n_rows))
    assert gap.size == min(h, hold.min() - oos)
    # every dev label is observable before the holdout begins
    if dev.size:
        assert dev.max() + h < hold.min()
        assert dev.min() == oos
        folds_used = seg.loc[dev, "fold"].to_numpy()
        k = min(folds, dev.size)
        assert list(dict.fromkeys(folds_used)) == [f"D{i}" for i in range(1, k + 1)]
        sizes = [int((folds_used == f"D{i}").sum()) for i in range(1, k + 1)]
        assert max(sizes) - min(sizes) <= 1
    assert set(s) <= {"dev", "gap", "holdout", "unlabeled"}
