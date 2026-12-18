"""Post hoc split of a joint feature into a product of marginals and a covariance.

These fits never enter the original panel, accounts, or prospective record.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.models.variance import VarianceFit

from . import ASSETS, HORIZONS, PLAN
from .features import (
    COLUMNS,
    CONTROLS,
    HOUR,
    design,
    divide,
    minute_inputs,
    reduce_numpy,
    targets,
)
from .sources import load_bars
from .study import REFERENCE
from .verify import read_daily, require
from .walk import LAG, last_refit, scores

KEYS = ["period", "horizon", "asset", "refit"]
COUNTS = ["n", "zero", "one", "many"]
FITTED = {
    "controls": CONTROLS,
    "reversal": (*CONTROLS, "reversal"),
    "product": (*CONTROLS, "marginal"),
    "split": (*CONTROLS, "marginal", "covariance"),
}
LOSSES = [*FITTED, "substituted", "neutral", "inserted"]
COLUMNS_OUT = [*KEYS, *COUNTS, "slope", "split_slope", *LOSSES]


def separate(mass, pressure, undo, reversal):
    """The product is zero in an empty hour. Missing inputs remain missing."""
    marginal = divide(pressure * undo, mass)
    return marginal, reversal - marginal


def inputs(bars):
    times, x = minute_inputs(bars)
    table = pd.DataFrame(reduce_numpy(x), index=times, columns=COLUMNS)
    r = np.log(x[1:, 0] / x[:-1, 0]).reshape(-1, 60)
    squares = r * r
    shocks = (squares[:, :55] > 4 * squares.sum(axis=1, keepdims=True) / 60).sum(axis=1)
    # No score or training observation may use an incomplete hour.
    table["shocks"] = np.where(np.isfinite(table["rv"]), shocks, np.nan)
    features = design(table)
    features["marginal"], features["covariance"] = separate(
        *(features[k].to_numpy() for k in ("mass", "pressure", "undo", "reversal"))
    )
    k = features.covariance
    require((k[table.shocks < 2].abs() < 1e-13).all(), "single shock covariance")
    require((k.abs() <= features.mass * 0.25 + 1e-13).where(k.notna(), True).all(), "covariance bound")
    return table, features


def calendar(day, horizon):
    """Every target hour on the original matched dates. A refit is indexed by cutoff."""
    dates = day.loc[(day.horizon == horizon) & day.included, ["period", "date"]]
    grid = dates.loc[dates.index.repeat(24)].reset_index(drop=True)
    grid["cutoff"] = grid.date + pd.to_timedelta(np.arange(len(grid)) % 24 - LAG, unit="h")
    require(grid.cutoff.is_monotonic_increasing and grid.cutoff.is_unique, "hour order")
    grid["refit"] = last_refit(grid.cutoff)
    return grid


def eligible(maturity, good, refit):
    """Labels ending in the half-open training window (F - 4320h, F]."""
    start, stop = maturity.searchsorted([refit - PLAN["training_hours"] * HOUR, refit], side="right")
    require(stop - start == PLAN["training_hours"], "short pairing history")
    rows = start + np.flatnonzero(good[start:stop])
    require(len(rows) >= PLAN["min_train"], "too few pairing observations")
    return rows


def substitutes(controls, full, joint, marginal, model):
    """Change only the joint column, without confusing standardised zero and raw zero."""
    sensitivity = model.slopes[-1] / model.scale[-1]
    term = sensitivity * (joint - model.center[-1])
    return {
        "substituted": full * np.exp(sensitivity * (marginal - joint)),
        "neutral": full * np.exp(-term),
        "inserted": controls * np.exp(term),
    }


def fit_market(table, features, grid, h):
    y = targets(table, h).to_numpy()
    good = np.isfinite(features.to_numpy()).all(axis=1) & np.isfinite(y)
    maturity = table.index + (h + LAG) * HOUR
    values = {k: np.ascontiguousarray(features[list(v)]) for k, v in FITTED.items()}
    selected = table.index.get_indexer(grid.cutoff)
    require((selected >= 0).all() and good[selected].all(), "missing matched hour")
    result = grid.copy()
    result["horizon"] = h
    result["shocks"] = table.shocks.to_numpy()[selected].astype(int)
    accum = {name: np.full(len(grid), np.nan) for name in ("slope", "split_slope", *LOSSES)}
    for f, pos in grid.groupby("refit").indices.items():
        emit = selected[pos]
        train = eligible(maturity, good, f)
        models = {k: VarianceFit.train(x[train], y[train], PLAN["alpha"]) for k, x in values.items()}
        forecast = {k: model.variance(values[k][emit]) for k, model in models.items()}
        for k, name in (("slope", "reversal"), ("split_slope", "split")):
            accum[k][pos] = models[name].slopes[-1]
        forecast.update(
            substitutes(
                forecast["controls"],
                forecast["reversal"],
                values["reversal"][emit, -1],
                values["product"][emit, -1],
                models["reversal"],
            )
        )
        for name in LOSSES:
            accum[name][pos] = scores(y[emit], forecast[name])
    return result.assign(**accum)


def replay(cache: Path):
    """Reconcile with the historical daily scores *before* reducing to weekly sums."""
    from threadpoolctl import threadpool_limits

    day = read_daily(REFERENCE / "daily.csv.gz")
    pieces = []
    with threadpool_limits(limits=1):
        for symbol in ASSETS:
            table, features = inputs(load_bars(symbol, cache))
            for h in HORIZONS:
                grid = calendar(day, h)
                result = fit_market(table, features, grid, h)
                pieces.append(result.assign(asset=symbol))
                print(
                    symbol, h, "hours", len(result), "cases", result.refit.nunique(), "fit dates", flush=True
                )
    frame = pd.concat(pieces, ignore_index=True)
    keys = ["period", "horizon", "date"]
    columns = ["controls", "reversal"]
    expected = day[day.included].set_index(keys)[columns].sort_index()
    actual = frame.groupby(keys)[columns].mean()
    require(actual.index.equals(expected.index), "original daily dates")
    require(np.allclose(actual, expected, rtol=1e-8, atol=1e-10), "original daily scores")
    frame = frame.assign(n=1, zero=frame.shocks == 0, one=frame.shocks == 1, many=frame.shocks > 1)
    group = frame.groupby(KEYS)
    total = group[[*COUNTS, *LOSSES]].sum()
    slopes = group[["slope", "split_slope"]].first()
    return total.join(slopes).reset_index()[COLUMNS_OUT]
