import numpy as np
import pandas as pd
import pytest

from src.intraday import ASSETS, HORIZONS, MODELS, PLAN
from src.intraday.evaluate import (
    balanced,
    distributions,
    inference,
    losses_by_day,
    resample,
    summarize,
    validate_frame,
)
from src.intraday.walk import DISTRIBUTIONS, QUANTILES


def fake(days=80):
    rng = np.random.default_rng(320)
    dates = pd.date_range("2022-12-31 23:00", periods=24 * days, freq="h", tz="UTC", name="cutoff")
    frames = {}
    for asset in ASSETS:
        for h in HORIZONS:
            y = rng.uniform(0.3, 1, len(dates))
            df = pd.DataFrame({m: rng.uniform(0.2, 1, len(y)) for m in MODELS}, index=dates)
            df["y"] = y
            df["y5"] = y * 1.1
            df["state"] = np.where(y > 0.7, "high", "ordinary")
            for m in DISTRIBUTIONS:
                for q in QUANTILES:
                    df[m + "_" + q] = int(q[1:]) / 100 + 0.25
            frames[(asset, h)] = df
    return frames


def test_preserve_gaps_and_cohort_ends():
    frames = fake()
    frames[ASSETS[-1], 1].iloc[5, : len(MODELS)] = np.nan
    start = pd.Timestamp("2023-01-01", tz="UTC")
    b, calendar = balanced(frames, start, start + pd.Timedelta(days=80))
    assert len(b[1]) == len(b[6]) == 78 * 24 * 4
    assert calendar.sum() == 78 and not calendar.iloc[0] and not calendar.iloc[-1]
    assert b[1].index.min() == start + pd.Timedelta(days=1)
    day = losses_by_day(b, calendar)
    assert len(day) == 160
    assert day.loc[~day.included, list(MODELS)].isna().all().all()
    first = day.loc[day.included & (day.horizon == 1)].iloc[0]
    pieces = [v.iloc[24:48] for (asset, h), v in frames.items() if h == 1]
    ratios = pd.concat(pieces).eval("y / controls")
    assert first.controls == pytest.approx((ratios - 1 - np.log(ratios)).mean())


def test_bootstrap_is_ratio_of_resampled_sums_over_calendar():
    rng = np.random.default_rng(888)
    a = rng.normal(size=(83, 4))
    a[20:30] = np.nan
    draws = 300
    blocks = 14
    calc = resample(a, blocks, draws, 8888)
    actual = np.random.default_rng(8888)
    ref = []
    for _ in range(draws):
        starts = actual.integers(len(a), size=6)
        idx = (starts[:, None] + np.arange(blocks)) % len(a)
        ref.append(np.nanmean(a[idx.ravel()[: len(a)]], axis=0))
    np.testing.assert_allclose(calc, ref, rtol=1e-11, atol=1e-12)
    damaged = a.copy()
    damaged[1, 1] = np.nan
    with pytest.raises(ValueError):
        resample(damaged, 14, 200, 7)


def test_coverage_loss_and_scale():
    x = fake(2)[ASSETS[0], 1]
    x["y"] = 0.25
    quant = distributions(x, "controls")
    assert quant["coverage"]["80"]["rate"] == 1
    assert quant["coverage"]["80"]["width_pp"] == pytest.approx(80)
    assert quant["hit"]["q25"] == 1
    expected = []
    for p in PLAN["quantiles"]:
        gap = 100 * (0.5 - (p + 0.25))
        expected.append(gap * (p - (gap < 0)))
    assert quant["pinball_pp"] == pytest.approx(np.mean(expected))


@pytest.mark.parametrize(
    "field", ["calendar", "sign", "crossing", "infinite", "state", "duplicate", "missing", "partial"]
)
def test_corrupt_ledger_rejected(field):
    frame = fake(1)[ASSETS[0], 6]
    if field == "calendar":
        frame = frame.drop(frame.index[4])
    if field == "sign":
        frame.iloc[0, 0] = 0
    if field == "crossing":
        frame["jump_q25"] = 3
    if field == "infinite":
        frame.iloc[0, 0] = np.inf
    if field == "state":
        frame["state"] = "future"
    if field == "duplicate":
        frame = pd.concat([frame, frame])
    if field == "missing":
        frame = frame.drop(columns=["y5"])
    if field == "partial":
        frame.iloc[0, 1] = np.nan
    with pytest.raises(ValueError):
        validate_frame(frame)


def test_only_four_primary_comparisons_adjusted_and_every_fold_visible():
    x = fake(180)
    start = pd.Timestamp("2023-01-01", tz="UTC")
    b, c = balanced(x, start, start + pd.Timedelta(days=180))
    day = losses_by_day(b, c)
    results = inference(day, primary=True)
    assert sum(d["adjusted_p"] is not None for v in results.values() for d in v.values()) == 4
    raw = inference(day, primary=False)
    assert not any(d["adjusted_p"] is not None for v in raw.values() for d in v.values())
    report = summarize(b[6], 6)
    assert len(report["offsets"]) == 6
    assert sum(row["n"] for row in report["markets"].values()) == len(b[6])
