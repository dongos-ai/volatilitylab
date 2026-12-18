import numpy as np
import pandas as pd
import pytest

from src.intraday import ANNUAL, FLOOR
from src.intraday.features import (
    clock,
    design,
    minute_inputs,
    reduce_numpy,
    shock_terms,
    targets,
)


def toy(days=18, seed=310):
    rng = np.random.default_rng(seed)
    n = days * 1440
    price = 100 * np.exp(np.cumsum(rng.normal(0, 0.0004, n)))
    value = rng.uniform(1000, 1e5, n)
    idx = pd.date_range("2022-12-22", periods=n, freq="min", tz="UTC")
    return pd.DataFrame(
        {"open": price, "close": price, "quote": value, "buy": rng.uniform(0, 1, n) * value, "trades": 1},
        index=idx,
    )


def test_aligned_then_reversed_vs_permanent_or_misaligned():
    r = np.zeros((3, 60))
    r[:, 11] = 0.01
    r[0, 12:17] = -0.002
    r[2] = r[0]
    volume = np.ones_like(r)
    buy = volume.copy()
    buy[2] = 0
    weights, pressure, undo = shock_terms(r, volume, buy)
    assert weights[0, 11] == pytest.approx(1 / 1.2)
    assert pressure[0, 11] == pytest.approx(1 / (1 + np.sqrt(1.2 / 60)))
    assert undo[0, 11] == pytest.approx(1)
    assert pressure[1, 11] > 0 and undo[1, 11] == 0
    assert pressure[2, 11] == 0 and undo[2, 11] > 0
    assert weights.shape == (3, 55)


def test_exact_target_clock_and_cost_gap():
    bars = toy()
    table = clock(bars)
    X = design(table)
    assert table.index[0] == bars.index[0] + pd.Timedelta(hours=1)
    assert table.index[-1] == bars.index[-1] + pd.Timedelta(minutes=1)
    i = 220
    T = table.index[i]
    S = T + pd.Timedelta(hours=1)
    for h in (1, 6):
        for step in (1, 5):
            path = bars.close.loc[
                S - pd.Timedelta(minutes=1) : S + pd.Timedelta(hours=h) - pd.Timedelta(minutes=1)
            ]
            ref = np.sum(np.diff(np.log(path.to_numpy()[::step])) ** 2) * ANNUAL / h
            assert targets(table, h, step).iloc[i] == pytest.approx(ref, rel=1e-10)
    # The bar at the exclusive cutoff can change later features only.
    alt = bars.copy()
    alt.loc[T:, "close"] *= 1.5
    pd.testing.assert_frame_equal(X.loc[:T], design(clock(alt)).loc[:T], check_exact=True)


def test_missing_minute_blocks_data_without_closing_clock():
    bars = toy()
    table = clock(bars.drop(bars.index[60 * 17 + 59]))
    assert len(table) == 18 * 24
    assert table.rv.isna().to_numpy().nonzero()[0].tolist() == [0, 17, 18]
    assert design(table).iloc[18:186].isna().any(axis=1).all()
    assert design(table).iloc[186].notna().all()


def test_constant_and_empty_hours():
    bars = toy(9)
    bars[["open", "close"]] = 11.0
    bars[["buy", "quote", "trades"]] = 0
    out = clock(bars)
    assert out.zero.iloc[1] == 60
    assert np.isfinite(design(out).iloc[-1]).all()
    assert targets(out, 1).dropna().eq(FLOOR).all()


def test_exact_minute_construction_and_rejection():
    bars = toy(2)
    _index, array = minute_inputs(bars)
    assert array.shape == (1 + 48 * 60, 3)
    assert np.isnan(array[0, 0])
    x = reduce_numpy(array)
    assert x.shape[0] == 48
    with pytest.raises(ValueError):
        minute_inputs(bars.iloc[::-1])
    with pytest.raises(ValueError):
        reduce_numpy(array[2:])
