"""Retrospective extrapolation warnings. The alert path never uses the scoring calendar."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import MODELS, PLAN, STUDY
from .features import HOUR, clock, design, targets
from .influence import FIT, SYMBOL, H
from .replication import read_day
from .replication_sources import COHORTS, PUBLIC, checked_pins, load
from .verify import require
from .walk import LAG, last_refit, predict, scores, warmup

COHORT = COHORTS["assets"]
REPORT = STUDY / "warning"
STARTS = pd.date_range(COHORT.start, COHORT.end, inclusive="left", freq="h", tz="UTC")
RULES = ("gap", "levels")


def flags(x: pd.DataFrame, y: pd.Series, cutoffs: pd.DatetimeIndex) -> pd.DataFrame:
    """Fit three upper limits at each weekly refit. Negative log daily turns its minimum into a maximum."""
    index = x.index
    require(
        len(index) > 0
        and len(cutoffs) > 0
        and index[0].floor("h") == index[0]
        and cutoffs.is_monotonic_increasing
        and cutoffs.is_unique
        and index.equals(y.index)
        and index.equals(pd.date_range(index[0], periods=len(index), freq="h", tz="UTC"))
        and cutoffs.isin(index).all(),
        "warning clock",
    )
    window = PLAN["training_hours"]
    latest = last_refit(cutoffs) - (H + LAG) * HOUR
    require(len(index) >= window and (latest >= index[window - 1]).all(), "incomplete warning history")
    complete = np.isfinite(x.to_numpy()).all(axis=1)
    eligible = complete & np.isfinite(y.to_numpy())
    # Compute the same rolling maxima for all potential training endpoints, then read
    # only at F minus seven hours. At F the last six-hour target has just matured.
    features = pd.DataFrame({"spread": x.log_168 - x.log_24, "weekly": x.log_168, "low": -x.log_24})
    fitted = (
        features.where(pd.Series(eligible, index=index), axis=0)
        .rolling(window, min_periods=PLAN["min_train"])
        .max()
    )
    limits = fitted.loc[latest].to_numpy()
    require(np.isfinite(limits).all(), "insufficient mature rows for warning")
    high = features.loc[cutoffs].to_numpy() > limits
    available = complete[index.get_indexer(cutoffs)]
    return pd.DataFrame(
        {
            "available": available,
            "gap": available & high[:, 0],
            "levels": available & (high[:, 1] | high[:, 2]),
        },
        index=cutoffs,
    )


def runs(mask: np.ndarray) -> list[list[int]]:
    """Contiguous true intervals in start-hour coordinates, right endpoint excluded."""
    return np.flatnonzero(np.diff(mask, prepend=False, append=False)).reshape(-1, 2).tolist()


def expand(spans: list[list[int]], n: int) -> np.ndarray:
    mask = np.zeros(n, dtype=bool)
    end = -1
    for a, b in spans:
        require(type(a) is type(b) is int and end < a < b <= n, "noncanonical warning spans")
        mask[a:b] = True
        end = b
    return mask


def calendar():
    daily = read_day(PUBLIC)
    sub = daily[(daily.cohort == "assets") & (daily.horizon == H)]
    out = {}
    for asset in COHORT.assets:
        d = sub[sub.asset == asset].set_index("date")
        require(d.index.tolist() == STARTS[::24].strftime("%Y-%m-%d").tolist(), "alert target calendar")
        require(d.included.isin([0, 1]).all() and d.included.sum() == 1421, "alert day mask")
        require(d.loc[d.included == 1, list(MODELS)].notna().all().all(), "missing archived losses")
        out[asset] = d
    require(all(d.included.equals(out[SYMBOL].included) for d in out.values()), "unbalanced warning calendar")
    return out


def market(asset, cache, pins, daily):
    """Reconstruct point forecasts before consulting the original complete-day mask."""
    bars = load(COHORT, asset, cache, pins)
    hours = clock(bars, start=pd.Timestamp(COHORT.history, tz="UTC"), end=pd.Timestamp(COHORT.end, tz="UTC"))
    cutoffs = STARTS - LAG * HOUR
    out = flags(design(hours), targets(hours, H), cutoffs)
    predictions, _ = predict(hours, H, warmup(STARTS[0]))
    p = predictions.loc[cutoffs]
    require(out.available.equals(p.controls.notna()), "forecast availability")
    require(p.fit.eq(last_refit(cutoffs)).all(), "wrong alert refit")
    scored = daily.included.to_numpy(dtype=bool).repeat(24)
    subset = p.loc[scored]
    values = scores(subset.y.to_numpy()[:, None], subset[list(MODELS)].to_numpy())
    means = values.reshape(-1, 24, len(MODELS)).mean(axis=1)
    require(
        np.allclose(means, daily.loc[daily.included == 1, list(MODELS)], atol=1e-10, rtol=1e-8),
        "six-hour extension losses changed",
    )
    out.loc[scored, list(MODELS)] = values
    return out


# Disjoint periods for summing the effect of the fallback without publishing individual losses.
BEFORE = STARTS < pd.Timestamp("2025-10-01", tz="UTC")
WEEK = (STARTS >= FIT) & (STARTS < FIT + 168 * HOUR)
LATER = STARTS.year == 2026
PARTS = {"before": BEFORE, "week": WEEK, "later": LATER, "other": ~(BEFORE | WEEK | LATER)}


def partition(frame):
    delta = (frame.controls - frame.trailing).to_numpy()
    item = {"available": runs(frame.available.to_numpy())}
    for rule in RULES:
        warned = frame[rule].to_numpy()
        changes = {}
        for key, mask in PARTS.items():
            a = delta[warned & mask & np.isfinite(delta)]
            changes[key] = {
                "wins": int((a > 0).sum()),
                "saved": float(a[a > 0].sum()),
                "cost": float(-a[a < 0].sum()),
            }
        item[rule] = {"runs": runs(warned), "parts": changes}
    return item


def replay(cache):
    pins = checked_pins(PUBLIC / "minutes.json")
    return {a: partition(market(a, cache, pins, daily)) for a, daily in calendar().items()}


def summarize(packet):
    """Rebuild loss denominators from the original daily study and expand only the public alert spans."""
    by_asset = calendar()
    require(set(packet) == set(COHORT.assets), "warning market inventory")
    paths = {}
    avax = {}
    for asset, d in by_asset.items():
        marks = packet[asset]
        require(set(marks) == {"available", *RULES}, "warning columns")
        valid = expand(marks["available"], len(STARTS))
        good = d.included.to_numpy(dtype=bool).repeat(24)
        require((valid | ~good).all(), "excluded warning forecast on a scored date")
        paths[asset] = {"available": valid, "scored": good}
        for rule in RULES:
            trace = marks[rule]
            require(set(trace) == {"runs", "parts"} and set(trace["parts"]) == set(PARTS), "warning segments")
            hit = expand(trace["runs"], len(STARTS))
            require(not (hit & ~valid).any(), "alert without forecast")
            paths[asset][rule] = hit
            if asset == SYMBOL:
                # Cutoff dates, unlike the target dates used in the performance subtraction.
                index = STARTS.get_loc(FIT + LAG * HOUR)
                suspect = hit[index : index + 168]
                first = int(np.argmax(suspect)) if suspect.any() else None
                start = next((a for a, b in trace["runs"] if a <= index < b), None)
                avax[rule] = {
                    "run_start": (STARTS[start] - LAG * HOUR).isoformat() if start is not None else None,
                    "first": (FIT + first * HOUR).isoformat() if first is not None else None,
                    "exposed": int(suspect[:142].sum()),
                    "recovered": int(suspect[142:].sum()),
                }
            for key, m in PARTS.items():
                z = trace["parts"][key]
                require(set(z) == {"saved", "cost", "wins"}, "warning contribution fields")
                n = int((hit & good & m).sum())
                require(type(z["wins"]) is int and 0 <= z["wins"] <= n, "warning wins")
                days = (hit & good & m).reshape(-1, 24).any(axis=1)
                for name, col in (("saved", "controls"), ("cost", "trailing")):
                    require(
                        type(z[name]) is float and 0 <= z[name] <= 24 * d.loc[days, col].sum() + 1e-8,
                        "impossible sum of warning losses",
                    )
                require(
                    (z["wins"] > 0) == (z["saved"] > 0) and (z["wins"] < n or z["cost"] == 0),
                    "warning gain sign",
                )

    def result(assets=COHORT.assets, parts=tuple(PARTS)):
        m = np.logical_or.reduce([PARTS[k] for k in parts])
        scored = m & paths[SYMBOL]["scored"]
        n = int(scored.sum()) * len(assets)
        losses = {
            k: float(24 * sum(by_asset[a].loc[scored[::24], k].sum() for a in assets))
            for k in ("controls", "har", "trailing")
        }
        available = sum(int((paths[a]["available"] & m).sum()) for a in assets)
        res = {"n": n, "available": available, **{k: v / n for k, v in losses.items()}}
        for rule in RULES:
            masks = [m & paths[a][rule] for a in assets]
            totals = [packet[a][rule]["parts"][k] for a in assets for k in parts]
            saved = sum(v["saved"] for v in totals)
            cost = sum(v["cost"] for v in totals)
            res[rule] = {
                "alerts": sum(int(x.sum()) for x in masks),
                "runs": sum(len(runs(x)) for x in masks),
                "scored": sum(int((x & scored).sum()) for x in masks),
                "wins": sum(v["wins"] for v in totals),
                "saved": saved,
                "cost": cost,
                "switched": (losses["controls"] - (saved - cost)) / n,
                "gain_pct": 100 * (saved - cost) / losses["controls"],
            }
        return res

    periods = {
        "all": result(),
        "without_week": result(parts=("before", "other", "later")),
        "without_avax": result(assets=tuple(a for a in COHORT.assets if a != SYMBOL)),
        "before": result(parts=("before",)),
        "later": result(parts=("later",)),
    }
    return {
        "periods": periods,
        "markets": {a: result(assets=(a,)) for a in COHORT.assets},
        "markets_without_week": {
            a: result(assets=(a,), parts=("before", "other", "later")) for a in COHORT.assets
        },
        "avax": avax,
    }
