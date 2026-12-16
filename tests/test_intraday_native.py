"""Compare the optional engine to the public NumPy and pandas path on deterministic data."""

import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from copy import copy

import numpy as np
import pandas as pd
import pytest

from src.intraday.features import COLUMNS, clock, reduce_numpy
from src.intraday.native import Engine, compile_engine
from src.intraday.walk import PROBS, build_table, quantile_grid


@pytest.fixture(scope="module")
def engine(tmp_path_factory):
    if not shutil.which(os.environ.get("CXX", "c++")):
        pytest.skip("C++17 compiler unavailable")
    target = tmp_path_factory.mktemp("native") / "libvolatilitylab.so"
    compile_engine(target)
    return Engine(target)


def candles(n, seed=8):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.001, n)))
    value = rng.lognormal(11, 1.6, n)
    return np.column_stack((close, value, value * rng.uniform(0, 1, n)))


@pytest.mark.parametrize(
    "window,minimum", [(1, 1), (2, 1), (11, 11), (23, 7), (101, 100), (1440, 960), (19000, 100)]
)
def test_stream_matches_pandas_through_nan_and_repeated_values(engine, window, minimum):
    rng = np.random.default_rng(79)
    x = rng.lognormal(0, 0.7, 8193)
    x[::7] = np.nan
    x[125:373] = 1
    x[2500:4000] = np.nan
    x[5100:5600] = 0
    expected = quantile_grid(x, window, minimum)
    with engine.stream(window, minimum) as stream:
        streamed = np.concatenate(
            [
                stream.update(chunk)
                for chunk in np.array_split(x, [4, 5, 1440, 2456, 2500, 2500, 4001, 4002, 5811])
            ]
        )
    np.testing.assert_allclose(streamed, expected, rtol=1e-13, atol=1e-15)
    np.testing.assert_array_equal(engine.quantile_grid(x, window, minimum), streamed)
    if np.isfinite(x[-window:]).sum() >= minimum:
        np.testing.assert_allclose(streamed[-1], np.nanquantile(x[-window:], PROBS), rtol=1e-13, atol=1e-15)
    else:
        assert np.isnan(streamed[-1]).all()


def test_stream_lifecycle_and_atomic_rejection(engine):
    with engine.stream(3, 2) as stream:
        assert np.isnan(stream.update([2.0])).all()
        with pytest.raises(ValueError):
            stream.update([3.0, 4.0, np.inf])
        with pytest.raises(ValueError):
            stream.update(np.ones((2, 1)))
        with pytest.raises(TypeError):
            copy(stream)
        np.testing.assert_allclose(stream.update([4.0])[0], np.quantile([2.0, 4.0], PROBS))
    stream.close()
    with pytest.raises(RuntimeError):
        stream.update([1.0])


@pytest.mark.parametrize("window,minimum", [(0, 0), (4, -1), (2, 3), (2**70, 1)])
def test_bad_window(engine, window, minimum):
    with pytest.raises(ValueError):
        engine.stream(window, minimum)


def test_full_stream_recycles_nodes_and_invalid_inputs_do_not_alloc(engine):
    x = np.linspace(0.1, 1.0, 1440)
    with engine.stream(len(x), 1) as stream:
        stream.update(x)
        water = stream.memory()
        for _ in range(12):
            stream.update(x[::-1])
        assert stream.memory() == water
        assert 0 < water["live_bytes"] <= water["peak_bytes"]
        stream.update(np.full_like(x, np.nan))
        assert stream.memory()["live_bytes"] < water["live_bytes"]


def test_hourly_features_reference_parity_with_zeros_outages_and_abrupt_changes(engine):
    x = candles(60 * 4401 + 1)
    x[0] = np.nan
    x[121:181, 0] = x[120, 0]
    x[241:301, 1:] = 0
    x[9543:9622] = np.nan
    x[12220, 0] *= 1.15
    x[-60:, 1:] = 0
    x[165764, 2] = np.nan
    actual = engine.reduce(x)
    reference = reduce_numpy(x)
    np.testing.assert_allclose(actual, reference, rtol=2e-12, atol=1e-13)
    assert actual.shape == (4401, len(COLUMNS))
    assert actual[2, 0] == actual[2, 11] == 0
    assert np.isnan(actual[0]).all()
    modified = x.copy()
    modified[6001:, 0] *= 1.1
    np.testing.assert_array_equal(engine.reduce(modified)[:100], actual[:100])


@pytest.mark.parametrize("error", ["shape", "volume", "infinite", "partial", "type", "layout", "close"])
def test_invalid_minutes_rejected(engine, error):
    x = candles(61)
    if error == "shape":
        x = x[:, :1]
    if error == "volume":
        x[2, 2] = x[2, 1] + 1
    if error == "infinite":
        x[0, 1] = np.inf
    if error == "partial":
        x = x[1:]
    if error == "type":
        x = x.astype(np.float32)
    if error == "layout":
        x = x[::-1]
    if error == "close":
        x[0, 0] = 0
    for process in (reduce_numpy, engine.reduce):
        with pytest.raises(ValueError):
            process(x)


def test_isolated_streams_and_concurrent_hours(engine):
    def trial(seed):
        rng = np.random.default_rng(seed)
        x = rng.normal(size=10021)
        candidate = engine.quantile_grid(x, 41, 10)
        np.testing.assert_allclose(candidate, quantile_grid(x, 41, 10), rtol=1e-12, atol=1e-14)
        bars = candles(60 * 200 + 1, seed)
        np.testing.assert_allclose(engine.reduce(bars), reduce_numpy(bars), rtol=2e-12, atol=1e-13)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(trial, range(8)))


def test_hourly_pipeline_keeps_fit_dates_forecasts_and_intervals(engine):
    data = candles(60 * 6500)
    bars = pd.DataFrame(
        data,
        index=pd.date_range("2022-10-12", periods=len(data), freq="min", tz="UTC"),
        columns=["close", "quote", "buy"],
    )
    reference = clock(bars)
    native = clock(bars, engine.reduce)
    first = reference.index[-1600]
    np.testing.assert_allclose(reference, native, rtol=2e-12, atol=1e-13)
    expected, fits = build_table(reference, 6, first)
    actual, other = build_table(native, 6, first, engine.quantile_grid)
    assert [f["latest_label"] for f in fits] == [f["latest_label"] for f in other]
    pd.testing.assert_frame_equal(actual, expected, check_exact=False, rtol=1e-9, atol=1e-11)
