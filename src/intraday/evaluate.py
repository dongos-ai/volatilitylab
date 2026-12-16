"""Synchronized, gap-aware forecast evaluation. Rows are indexed by target start in reporting."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation.paired import circular_means, holm

from . import ASSETS, HORIZONS, MODELS, PLAN
from .features import HOUR
from .walk import DISTRIBUTIONS, LAG, PROBS, QUANTILES, scores

PERIODS = {
    "primary": (PLAN["start_test"], PLAN["transport"]),
    "transport": (PLAN["transport"], PLAN["last_exclusive"]),
}
QUANTILE_COLUMNS = [k + "_" + q for k in DISTRIBUTIONS for q in QUANTILES]
REQUIRED = [*MODELS, "y", "y5", *QUANTILE_COLUMNS]
CANDIDATE = "reversal"


def validate_frame(p: pd.DataFrame) -> None:
    idx = p.index
    if (
        not isinstance(idx, pd.DatetimeIndex)
        or str(idx.tz) != "UTC"
        or idx.empty
        or not idx.equals(pd.date_range(idx[0], idx[-1], freq="h"))
        or idx[0] != idx[0].floor("h")
    ):
        raise ValueError("forecasts require a complete hourly calendar")
    if not p.columns.is_unique or not {*REQUIRED, "state"}.issubset(p.columns):
        raise ValueError("forecast fields missing or duplicated")
    x = p[REQUIRED].to_numpy(dtype=float)
    if np.isinf(x).any() or (x <= 0).any() or not p.state.isin(("high", "ordinary", "unknown")).all():
        raise ValueError("invalid variance, quantile or state")
    availability = p[list(MODELS)].notna().sum(axis=1)
    if not availability.isin((0, len(MODELS))).all():
        raise ValueError("partially missing forecasts")
    q = p[QUANTILE_COLUMNS].to_numpy().reshape(len(idx), len(DISTRIBUTIONS), len(QUANTILES))
    if (np.diff(q, axis=-1) < 0).any() or (np.isnan(q).any(axis=-1) != np.isnan(q).all(axis=-1)).any():
        raise ValueError("incomplete or crossed quantiles")


def balanced(frames: dict, start: pd.Timestamp, end: pd.Timestamp):
    """Do not cross a period boundary with a multi-hour outcome. Keep gaps as zero-weight dates."""
    if set(frames) != {(a, h) for a in ASSETS for h in HORIZONS}:
        raise ValueError("missing symbol or horizon")
    if start != start.floor("D") or end != end.floor("D") or start >= end:
        raise ValueError("invalid period boundaries")
    hours = pd.date_range(start, end, freq="h", inclusive="left", name="start")
    days = pd.date_range(start, end, freq="D", inclusive="left", name="date")
    ok = np.ones(len(hours), dtype=bool)
    slabs = {h: [] for h in HORIZONS}
    for (asset, h), p in sorted(frames.items()):
        validate_frame(p)
        if hours[0] - LAG * HOUR < p.index[0] or hours[-1] - LAG * HOUR > p.index[-1]:
            raise ValueError("incomplete evaluation period")
        block = p.reindex(hours - LAG * HOUR).set_axis(hours)
        complete = block[REQUIRED].notna().all(axis=1)
        ok &= complete.to_numpy() & (hours + h * HOUR <= end)
        slabs[h].append(block.assign(asset=asset))
    indicator = ok.reshape(-1, 24).all(axis=1)
    if not indicator.any():
        raise ValueError("no balanced dates")
    out = {
        h: pd.concat([frame.loc[indicator.repeat(24)] for frame in partitions]).sort_index(kind="stable")
        for h, partitions in slabs.items()
    }
    return out, pd.Series(indicator, index=days, name="included")


def losses(p: pd.DataFrame, target: str = "y") -> pd.DataFrame:
    x = scores(p[target].to_numpy()[:, None], p[list(MODELS)].to_numpy())
    return pd.DataFrame(x, index=p.index, columns=MODELS)


def losses_by_day(b: dict, calendar: pd.Series) -> pd.DataFrame:
    frames = []
    for h in HORIZONS:
        data = losses(b[h])
        dates = data.index.floor("D")
        if not data.groupby(dates).size().eq(24 * len(ASSETS)).all():
            raise ValueError("unbalanced date")
        daily = data.groupby(dates).mean().reindex(calendar.index)
        if not np.array_equal(daily.notna().all(axis=1), calendar):
            raise ValueError("gap mismatch")
        frames.append(daily.assign(included=calendar, horizon=h).reset_index())
    return pd.concat(frames, ignore_index=True)[["date", "included", "horizon", *MODELS]]


def resample(x: np.ndarray, block: int, draws: int, seed: int) -> np.ndarray:
    """The denominator varies with the resampled dates. Dropping a gap would splice unrelated weeks."""
    if x.ndim != 2 or np.isinf(x).any():
        raise ValueError("invalid loss array")
    valid = np.isfinite(x)
    if not np.array_equal(valid.any(axis=1), valid.all(axis=1)):
        raise ValueError("unequal comparison dates")
    augmented = np.column_stack((np.nan_to_num(x), valid[:, 0].astype(float)))
    means = circular_means(augmented, block, draws, seed)
    if (means[:, -1] <= 0).any():
        raise ValueError("resample contains no scored date")
    return means[:, :-1] / means[:, [-1]]


def _panels(day: pd.DataFrame) -> dict[int, pd.DataFrame]:
    result = {}
    for h in HORIZONS:
        d = day.loc[day.horizon == h].set_index("date")
        values = d[list(MODELS)]
        if (
            not len(d)
            or not d.index.equals(pd.date_range(d.index[0], d.index[-1], freq="D"))
            or not pd.api.types.is_bool_dtype(d.included)
            or not values.notna().eq(d.included, axis=0).all().all()
            or not np.isfinite(values[d.included]).all().all()
            or (values < 0).any().any()
        ):
            raise ValueError("corrupt daily scores")
        if result and not d.included.equals(next(iter(result.values())).included):
            raise ValueError("unmatched calendars")
        result[h] = d
    if len(day) != sum(map(len, result.values())):
        raise ValueError("unknown horizon")
    return result


def inference(day: pd.DataFrame, *, primary: bool) -> dict:
    data = _panels(day)
    keys = [(h, k) for h in HORIZONS for k in MODELS if k != CANDIDATE]
    diffs = np.column_stack([data[h][k] - data[h][CANDIDATE] for h, k in keys])
    mean = np.nanmean(diffs, axis=0)
    output = {h: {} for h in HORIZONS}
    for i, (h, k) in enumerate(keys):
        base = float(data[h][k].mean())
        output[h][k] = {
            "delta": float(mean[i]),
            "pct": 100 * float(mean[i]) / base if base else None,
            "adjusted_p": None,
            "blocks": [],
        }
    for block in PLAN["blocks"]:
        draws = PLAN["draws"]
        centered = resample(diffs, block, draws, PLAN["seed"]) - mean
        lo, hi = np.quantile(centered, [0.025, 0.975], axis=0)
        p = (1 + (np.abs(centered) >= np.abs(mean)).sum(axis=0)) / (draws + 1)
        se = centered.std(axis=0, ddof=1)
        for i, (h, k) in enumerate(keys):
            result = output[h][k]
            stats = {
                "lo": float(mean[i] - hi[i]),
                "hi": float(mean[i] - lo[i]),
                "se": float(se[i]),
                "p": float(p[i]),
            }
            result["blocks"].append({"days": block, **stats})
            if block == PLAN["primary_block"]:
                result.update(stats)
    if primary:
        family = [output[h][k] for h in HORIZONS for k in PLAN["primary"]]
        for result, adj in zip(family, holm([r["p"] for r in family]), strict=True):
            result["adjusted_p"] = float(adj)
    return output


def distributions(p: pd.DataFrame, k: str) -> dict:
    """All scores in annualised volatility percentage points except coverage and quantile hits."""
    q = p[[k + "_" + col for col in QUANTILES]].to_numpy() * 100
    y = np.sqrt(p.y.to_numpy()) * 100
    if not np.isfinite(q).all() or np.any(np.diff(q, axis=1) < 0):
        raise ValueError("invalid quantiles")
    gap = y[:, None] - q
    pinball = ((PROBS - (gap < 0)) * gap).mean(axis=0)
    hit = (gap <= 0).mean(axis=0)
    intervals = {}
    for coverage, i in (("50", 2), ("80", 1), ("90", 0)):
        low = q[:, i]
        high = q[:, -1 - i]
        intervals[coverage] = {
            "rate": float(np.mean((low <= y) & (y <= high))),
            "width_pp": float(np.mean(high - low)),
        }
    return {
        "pinball_pp": float(pinball.mean()),
        "pinball": dict(zip(QUANTILES, pinball.tolist(), strict=True)),
        "hit": dict(zip(QUANTILES, hit.tolist(), strict=True)),
        "coverage": intervals,
    }


def _summary(frame: pd.DataFrame) -> dict:
    m = frame.mean()
    return {
        "n": len(frame),
        "means": m.to_dict(),
        "deltas": {k: float(m[k] - m[CANDIDATE]) for k in MODELS if k != CANDIDATE},
    }


def _by(frame: pd.DataFrame, groups) -> dict:
    return {str(key): _summary(v) for key, v in frame.groupby(groups)}


def summarize(p: pd.DataFrame, h: int) -> dict:
    loss = losses(p)
    m = _summary(loss)
    m["five_minute"] = _summary(losses(p, "y5"))
    m["markets"] = _by(loss, p.asset)
    m["years"] = _by(loss, p.index.year)
    m["offsets"] = _by(loss, p.index.hour % h)
    m["states"] = _by(loss, p.state)
    m["exclude_market"] = {k: _summary(loss.loc[p.asset != k]) for k in m["markets"]}
    m["exclude_year"] = {
        yr: _summary(loss[p.index.year != int(yr)]) for yr in m["years"] if len(m["years"]) > 1
    }
    m["distributions"] = {k: distributions(p, k) for k in DISTRIBUTIONS}
    m["by_state"] = {s: {k: distributions(rows, k) for k in DISTRIBUTIONS} for s, rows in p.groupby("state")}
    m["mae_pp"] = {k: float(100 * np.abs(np.sqrt(p.y) - np.sqrt(p[k])).mean()) for k in MODELS}
    m["variance_ratio"] = {k: float(p.y.mean() / p[k].mean()) for k in MODELS}
    dates = p.index.floor("D")
    d = loss.groupby(dates).mean()
    m.update(influence(d))
    return m


def influence(d: pd.DataFrame) -> dict:
    """Weekly wins and individual-date influence on the fixed comparison calendar."""
    m = {}
    m["weekly"] = {}
    m["omit_day"] = {}
    for k in PLAN["primary"]:
        diff = d[k] - d[CANDIDATE]
        if len(diff) > 1:
            omit = (diff.sum() - diff) / (len(diff) - 1)
            m["omit_day"][k] = {"min": float(omit.min()), "max": float(omit.max())}
        group = (diff.index - pd.Timestamp(PLAN["start_test"], tz="UTC")).days // 7
        weekly = diff.groupby(group).mean()
        m["weekly"][k] = {
            "n": len(weekly),
            "wins": int((weekly > 0).sum()),
            "min": float(weekly.min()),
            "max": float(weekly.max()),
            "sd": float(weekly.std(ddof=0)),
            "worst_start": str(
                (pd.Timestamp(PLAN["start_test"]) + pd.Timedelta(days=7 * int(weekly.idxmin()))).date()
            ),
        }
    return m
