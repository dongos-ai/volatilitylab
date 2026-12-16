"""Hold the forecast clock fixed and change the exchange behind a fit, its inputs and its score."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from src.models.variance import VarianceFit

from . import ANNUAL, FLOOR, PLAN, ROOT, STUDY, digest
from .features import HAR, HOUR, targets
from .influence import EVENT, FIT, SYMBOL, overlaps, training
from .replication_sources import COHORTS, PUBLIC, checked_pins, unpack
from .sources import _fetch
from .venue_attribution import decompose
from .verify import require
from .walk import scores

START = pd.Timestamp("2025-04-01", tz="UTC")
STOP = pd.Timestamp("2025-11-01", tz="UTC")
MINUTES = pd.date_range(START, STOP, freq="min", inclusive="left")
HOURS = pd.date_range(START + HOUR, STOP, freq="h")
TRAIN = training(HOURS, FIT)
TEST = pd.date_range(FIT, periods=168, freq="h")
SHOCK = EVENT + HOUR
PERIODS = {
    "full": TEST,
    "exposed": TEST[TEST < SHOCK + 168 * HOUR],
    "after": TEST[TEST >= SHOCK + 168 * HOUR],
}
STEPS = (1, 5, 15)
ORDERS = ("last", "first")
VENUES = ("B", "Y")
STORAGE = STUDY / "venue"
BINANCE = tuple(f"{SYMBOL}-1m-2025-{m:02}.zip" for m in range(4, 11))


def sources() -> dict[str, str]:
    files = (
        "research/intraday/venue-plan.md",
        "research/intraday/venue/trades.json",
        "research/intraday/replication/minutes.json",
        "research/intraday/sampling/summary.json",
        "research/intraday/design.json",
        "scripts/audit_intraday.py",
        "scripts/venue.py",
        "src/models/variance.py",
        *(
            "src/intraday/" + name + ".py"
            for name in (
                "__init__",
                "features",
                "walk",
                "influence",
                "sources",
                "replication_sources",
                "venue",
                "venue_sources",
                "venue_attribution",
                "venue_check",
            )
        ),
    )
    return {path: digest(ROOT / path) for path in files}


def binance(cache: Path, download: bool) -> pd.DataFrame:
    pins = checked_pins(PUBLIC / "minutes.json")
    urls = COHORTS["assets"].urls()
    if download:
        cache.mkdir(parents=True, exist_ok=True)
    frames = []
    for name in BINANCE:
        if download:
            _fetch(urls[name], cache, pins[name])
        data = (cache / name).read_bytes()
        require(hashlib.sha256(data).hexdigest() == pins[name], "Binance AVAX source")
        frames.append(unpack(data, name)[["trades", "close"]])
    return pd.concat(frames, verify_integrity=True).reindex(MINUTES)


def runs(flag) -> list:
    """Half-open array positions, maximal and disjoint."""
    return (
        np.flatnonzero(np.diff(np.asarray(flag, dtype=bool), prepend=False, append=False))
        .reshape(-1, 2)
        .tolist()
    )


def marks(prices: np.ndarray, present: np.ndarray, step: int) -> np.ndarray:
    """Require full feed coverage and a trade in this bucket. No forward fill across its left edge."""
    require(
        step in STEPS
        and prices.shape == present.shape
        and prices.ndim == 1
        and len(prices) > 0
        and len(prices) % step == 0
        and present.dtype == bool
        and np.all(np.isnan(prices) | (np.isfinite(prices) & (prices > 0))),
        "minute prints",
    )
    values = prices.reshape(-1, step)
    ok = np.isfinite(values)
    idx = step - 1 - ok[:, ::-1].argmax(axis=1)
    picked = values[np.arange(len(idx)), idx]
    return np.where(ok.any(axis=1) & present.reshape(-1, step).all(axis=1), picked, np.nan)


def variation(prices: np.ndarray, present: np.ndarray, step: int) -> tuple[pd.Series, dict]:
    require(len(prices) == len(MINUTES), "venue observation span")
    close = marks(prices, present, step)
    # The first cut would require a print before the source begins. Keep that hour unavailable.
    change = np.diff(np.log(close), prepend=np.nan)
    v = pd.Series(np.square(change).reshape(-1, 60 // step).sum(axis=1), index=HOURS)
    require(not np.isinf(v).any(), "hourly variance")
    return v, {
        "buckets": len(close),
        "observed": int(np.isfinite(close).sum()),
        "invalid_hours": runs(v.isna()),
        "longest_run": max((end - begin for begin, end in runs(v.notna())), default=0),
        "event_rv": None if pd.isna(v.at[SHOCK]) else float(v.at[SHOCK]),
    }


def predictors(v: pd.Series) -> pd.DataFrame:
    """The eight columns of the original HAR, without requiring trade direction or quantity."""
    level = v.clip(lower=FLOOR / ANNUAL) * ANNUAL
    x = pd.DataFrame({f"log_{w}": np.log(level.rolling(w).mean()) for w in (1, 6, 24, 168)})
    target = x.index + HOUR
    for key, angle in (("hour", 2 * np.pi * target.hour / 24), ("day", 2 * np.pi * target.dayofweek / 7)):
        x[key + "_sin"] = np.sin(angle)
        x[key + "_cos"] = np.cos(angle)
    require(tuple(x.columns) == HAR and not np.isinf(x.to_numpy()).any(), "HAR predictors")
    return x


def solve(x: pd.DataFrame, y: pd.Series, train, inputs: dict[str, pd.DataFrame]):
    from scripts.audit_intraday import profile_fit

    a, b = x.loc[train].to_numpy(), y.loc[train].to_numpy()
    require(np.isfinite(a).all() and np.isfinite(b).all() and len(train) >= PLAN["min_train"], "fit inputs")
    fit = VarianceFit.train(a, b, PLAN["alpha"])
    intercept, slopes = profile_fit(a, b)
    error = float(np.max(abs(np.log(fit.variance(a)) - (intercept + a @ slopes))))
    predictions = {}
    for key, frame in inputs.items():
        if frame.empty:
            continue
        values = frame.to_numpy()
        require(np.isfinite(values).all(), "foreign forecast inputs")
        pred = fit.variance(values)
        error = max(error, float(np.max(abs(np.log(pred) - (intercept + values @ slopes)))))
        predictions[key] = pd.Series(pred, index=frame.index)
    j = HAR.index("log_168")
    require(np.isfinite(error) and error < 1e-7, "independent venue fit")
    return predictions, {
        "slope_168": float(fit.slopes[j] / fit.scale[j]),
        "gradient": float(fit.gradient_norm),
        "profile_error": error,
    }


def measure(v: dict[str, pd.Series]) -> dict:
    """Fit using past common support. Apply the future outcome mask only at scoring."""
    require(set(v) == set(VENUES) and all(s.index.equals(HOURS) for s in v.values()), "venue grids")
    x = {k: predictors(s) for k, s in v.items()}
    y = {k: targets(s.to_frame("rv"), 6) for k, s in v.items()}
    features = x["B"].notna().all(axis=1) & x["Y"].notna().all(axis=1)
    complete = features & y["B"].notna() & y["Y"].notna()
    train = TRAIN[complete.loc[TRAIN]]
    emit = TEST[features.loc[TEST]]
    observed = TEST[complete.loc[TEST]]
    hit = overlaps(train, EVENT)
    result = {
        "training": runs(complete.loc[TRAIN]),
        "n": len(train),
        "feature_rows": runs(features.loc[TEST]),
        "complete_rows": runs(complete.loc[TEST]),
        "n_features": len(emit),
        "n_complete": len(observed),
        "n_event": len(hit),
        "event_shares": {k: float(s.loc[hit].sum() / s.loc[train].sum()) for k, s in y.items()}
        if len(hit) == 6
        else None,
        "fits": None,
        "periods": None,
    }
    if len(train) < PLAN["min_train"]:
        return result

    inputs = {k: frame.loc[emit] for k, frame in x.items()}
    estimates, fits = {}, {}
    for k in VENUES:
        estimates[k], fits[k] = solve(x[k], y[k], train, inputs)
    result["fits"] = fits
    result["periods"] = {}
    for label, block in PERIODS.items():
        sample = observed.intersection(block)
        if sample.empty:
            result["periods"][label] = None
            continue

        def loss(target, forecast, sample=sample):
            return float(scores(y[target].loc[sample].to_numpy(), forecast.loc[sample].to_numpy()).mean())

        costs = {f + i + t: loss(t, estimates[f][i]) for f in VENUES for i in VENUES for t in VENUES}
        result["periods"][label] = {
            "n": len(sample),
            "losses": costs,
            "change": decompose(costs),
            "trailing": {k: loss(k, np.exp(x[k].log_24)) for k in VENUES},
        }
    return result


def replay(cache: Path, trades: Path, *, download: bool) -> dict:
    from . import venue_sources as source

    source.prepare(trades, download=download)
    bybit, stats = source.read(trades)
    require(bybit.index.equals(MINUTES), "Bybit clock")
    bars = binance(cache, download)
    prints = bars.close.where(bars.trades > 0).to_numpy()
    provider = bars.close.notna().to_numpy()
    bybit_full = np.ones(len(MINUTES), bool)
    result = {
        "inputs": sources(),
        "bybit": stats,
        "binance": {"minutes": int(provider.sum()), "traded": int(np.isfinite(prints).sum())},
        "grids": {},
    }
    for step in STEPS:
        base, info = variation(prints, provider, step)
        prices = [marks(bybit[k].to_numpy(), bybit_full, step) for k in ORDERS]
        require(np.array_equal(np.isnan(prices[0]), np.isnan(prices[1])), "tie timestamp coverage")
        changed = int(np.count_nonzero(np.isfinite(prices[0]) & (prices[0] != prices[1])))
        grid = {"B": info, "changed": changed}
        for order in ORDERS:
            second, detail = variation(bybit[order].to_numpy(), bybit_full, step)
            grid[order] = {"Y": detail, **measure({"B": base, "Y": second})}
        result["grids"][str(step)] = grid
    return result
