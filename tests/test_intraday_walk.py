import numpy as np
import pandas as pd
import pytest

from src.intraday import HORIZONS, MODELS, PLAN
from src.intraday.features import FEATURES, HOUR, design
from src.intraday.walk import build_table, intervals, predict, quantile_grid, scores


def hourly(n=7200):
    rng = np.random.default_rng(4)
    idx = pd.date_range(end="2023-01-08 12:00:00", periods=n, freq="h", tz="UTC", name="cutoff")
    rv = np.exp(rng.normal(-10, 0.53, n))
    x = pd.DataFrame(
        {"rv": rv, "rv5": rv * 0.99, "bipower": rv * 0.72, "value": rng.uniform(1e5, 2e5, n)}, index=idx
    )
    for c in ("down", "signed", "imbalance", "mass", "pressure", "undo", "reversal", "rotated"):
        x[c] = rng.uniform(size=n)
    return x


@pytest.mark.parametrize("h", HORIZONS)
def test_cutoff_and_refit(h):
    df = hourly()
    first = df.index[-310]
    p, fits = predict(df, h, first)
    assert p.index[0] == first and p.index[-1] == df.index[-1]
    assert p["y"].tail(h + 1).isna().all()
    assert p.loc[:, list(MODELS)].notna().all().all()
    for refit in fits:
        assert refit["count"] == 4320
        assert pd.Timestamp(refit["latest_label"]) == pd.Timestamp(refit["cutoff"])
        assert pd.Timestamp(refit["latest_origin"]) + (h + 1) * HOUR == pd.Timestamp(refit["cutoff"])
    assert (pd.to_datetime(p["fit"], utc=True) <= p.index).all()
    assert (p.index - pd.to_datetime(p["fit"], utc=True) < 168 * HOUR).all()
    # Rebuild the most recent forecast from the recorded coefficients.
    x = design(df)
    for k, cols in FEATURES.items():
        fit = fits[-1]["models"][k]
        coeff = np.asarray(fit["slopes"])
        z = (x.iloc[-1][list(cols)].to_numpy() - fit["center"]) / fit["scale"]
        assert p[k].iloc[-1] == pytest.approx(np.exp(fit["intercept"] + z @ coeff), rel=1e-12)


def test_future_outage_moves_outcomes_but_no_earlier_forecast_or_interval():
    df = hourly()
    start = df.index[-1800]
    cutoff = df.index[-133]
    after = df.copy()
    after.loc[cutoff + HOUR :, ["rv", "value", "reversal"]] *= 10
    after.iloc[-60] = np.nan
    a = build_table(df, 6, start)[0]
    b = build_table(after, 6, start)[0]
    assert not a.loc[:cutoff, "y"].equals(b.loc[:cutoff, "y"])
    cols = [k for k in a if k not in ("y", "y5")]
    pd.testing.assert_frame_equal(a.loc[:cutoff, cols], b.loc[:cutoff, cols], check_exact=True)
    assert pd.isna(b.reversal.iloc[-1])


def test_training_hole_is_never_imputed_or_bridged():
    df = hourly()
    df.iloc[-455] = np.nan
    p, fits = predict(df, 6, df.index[-700])
    assert 2880 < fits[-1]["count"] < 4320
    assert p.har.isna().sum() == 168
    assert p["y"].isna().sum() == 13
    with pytest.raises(ValueError, match="hour"):
        predict(df.drop(df.index[20]), 1, df.index[-200])


@pytest.mark.parametrize("h", HORIZONS)
def test_intervals_only_use_mature_scores_and_match_numpy(h):
    df = hourly()
    p, _ = predict(df, h, df.index[-1800])
    p.iloc[-73, p.columns.get_loc("y")] = np.nan
    d = intervals(p, h)
    for i in (1100, 1743, 1799):
        stop = i - h
        past = p.iloc[max(0, stop - 1440) : stop]
        for model in ("unconditional", "har", "reversal"):
            hist = past.y if model == "unconditional" else past.y / past[model]
            fac = 1 if model == "unconditional" else p.iloc[i][model]
            expected = np.sqrt(fac * np.nanquantile(hist, PLAN["quantiles"]))
            np.testing.assert_allclose(d[model][i], expected, rtol=1e-12)
    assert np.isnan(d["reversal"][958 + h]).all()
    assert np.isfinite(d["reversal"][960 + h]).all()


def test_quantile_and_loss_identities():
    x = np.arange(1.0, 600.0)
    d = quantile_grid(x, 60, 56)
    y = x.copy()
    y[300:] *= 2000
    np.testing.assert_array_equal(d[:300], quantile_grid(y, 60, 56)[:300])
    np.testing.assert_allclose(d[-1], np.quantile(x[-60:], PLAN["quantiles"]))
    np.testing.assert_allclose(scores(x, x), 0)
    np.testing.assert_allclose(scores(2 * x, x), 1 - np.log(2))
    with pytest.raises(ValueError):
        scores([0], [1])
