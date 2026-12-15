"""No correction may learn from a forecast whose label is still in flight."""

from collections import deque
from math import fsum

import numpy as np
import pandas as pd
import pytest

from src.evaluation.calibration import constant_scale, delayed_scales
from src.evaluation.losses import qlike, variance_ratios


def test_rolling_only_uses_mature_raw_forecasts_including_close() -> None:
    dates = pd.bdate_range("2018-01-05", periods=9)
    raw = np.full(7, 0.2)
    actual = 0.2 * np.sqrt([2, 4, 1, 5, 9, 2, 3])
    scales = delayed_scales(dates[:-2], dates[2:], actual, raw, 3)
    np.testing.assert_allclose(scales, [np.nan] * 4 + [7 / 3, 10 / 3, 5])
    # At close 4, labels 0,1,2 are known. A future extreme must not change the scale.
    actual[3:] = 2.0
    assert delayed_scales(dates[:-2], dates[2:], actual, raw, 3)[4] == pytest.approx(scales[4])
    assert delayed_scales(dates[:-2], dates[2:], actual, raw, 3)[5] > scales[5]


@pytest.mark.parametrize("h,w", [(1, 1), (5, 47), (20, 504), (7, 999)])
def test_vector_path_agrees_with_streaming_maturity_queue(h, w) -> None:
    days = pd.bdate_range("2021-01-01", periods=905 + h).delete([0, 84, 322, 567, 568])
    origin, label = days[:-h], days[h:]
    rng = np.random.default_rng(189)
    actual, raw = rng.lognormal(-1.5, 0.5, size=(2, len(origin)))
    queue = deque(maxlen=w)
    event = iter(zip(label, actual, raw, strict=True))
    next_date, y, p = next(event)
    online = []
    for t in origin:
        while next_date <= t:
            queue.append(y**2 / p**2)
            next_date, y, p = next(event)
        online.append(fsum(queue) / w if len(queue) == w else np.nan)
    actual[-h:] = np.nan
    np.testing.assert_allclose(delayed_scales(origin, label, actual, raw, w), online, rtol=5e-14)


def test_maturity_dates_can_fall_between_or_after_observations() -> None:
    dates = pd.date_range("2004-03-10", periods=15)
    raw = np.array([1.0, 1.0, 2.0, 3.0])
    actual = np.array([2.0, 3.0, np.nan, np.nan])
    origin = dates[[0, 2, 6, 8]]
    label = dates[[3, 8, 10, 11]]
    np.testing.assert_allclose(delayed_scales(origin, label, actual, raw, 1), [np.nan, np.nan, 4, 9])


def test_constant_multiplier_minimises_qlike_and_closes_identity() -> None:
    actual = np.array([0.1, 0.5, 0.3, 0.4, 0.0])
    predicted = np.array([0.2, 0.2, 0.2, 0.9, 0.15])
    corrected = constant_scale(actual, predicted)
    assert corrected.multiplier == pytest.approx(variance_ratios(actual, predicted).mean())
    assert abs(corrected.multiplier - actual.dot(actual) / predicted.dot(predicted)) > 0.25
    raw = qlike(actual, predicted)
    best = qlike(actual, predicted * np.sqrt(corrected.multiplier))
    assert raw - best == pytest.approx(corrected.gain, abs=1e-14)
    for change in [-0.005, 0.005, 1.0]:
        assert qlike(actual, predicted * np.sqrt(corrected.multiplier + change)) > best
    assert constant_scale(predicted, predicted).gain == 0


@pytest.mark.parametrize(
    "case",
    ["missing", "negative", "infinite", "zero", "shape", "date", "order", "early", "size", "empty", "window"],
)
def test_bad_forecasts_cannot_be_dropped_or_imputed(case) -> None:
    dates = pd.bdate_range("2021-01-01", periods=8)
    origin, label = dates[:-2], dates[2:]
    y = np.ones(6)
    raw = np.ones(6)
    w = 2
    if case == "missing":
        y[2] = np.nan
    if case == "negative":
        y[1] = -0.1
    if case == "infinite":
        raw[2] = np.inf
    if case == "zero":
        raw[-1] = 0
    if case == "shape":
        raw = raw[:, None]
    if case == "date":
        origin = origin.insert(2, origin[1])[:-1]
    if case == "order":
        label = label[::-1]
    if case == "early":
        label = origin
    if case == "size":
        y = y[:-1]
    if case == "empty":
        origin, label, raw, y = origin[:0], label[:0], raw[:0], y[:0]
    if case == "window":
        w = 0
    with pytest.raises(ValueError):
        delayed_scales(origin, label, y, raw, w)
