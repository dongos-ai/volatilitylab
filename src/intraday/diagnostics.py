"""Training delay, exact QLIKE attribution and a paired fixed-design falsification experiment."""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from src.models.variance import VarianceFit

from . import HORIZONS, PLAN
from .features import FEATURES, HOUR, design, shock_terms
from .walk import scores

STALE = ("har", "jump", "controls", "reversal")
TRIALS = 32


def gain_identity(y: np.ndarray, base: np.ndarray, challenger: np.ndarray) -> dict:
    """The gain equals a local score term minus the exact convex remainder."""
    observed = float(np.mean(scores(y, base) - scores(y, challenger)))
    d = np.log(challenger / base)
    ratio = y / base
    alignment = float(np.mean((ratio - 1) * d))
    penalty = float(np.mean(ratio * (np.expm1(-d) + d)))
    if penalty < 0 or not np.isclose(observed, alignment - penalty, atol=1e-12, rtol=1e-10):
        raise ValueError("loss decomposition failed")
    return {"delta": observed, "linear": alignment, "penalty": penalty}


def stale(table: pd.DataFrame, p: pd.DataFrame, fits: list[dict]) -> pd.DataFrame:
    """Use the identical weekly refit from seven days earlier, keeping current inputs fixed."""
    x = design(table).loc[p.index]
    out = pd.DataFrame(index=p.index, columns=["old_" + k for k in STALE], dtype=float)
    grid = {pd.Timestamp(r["cutoff"]): r for r in fits}
    for current, idx in p.groupby("fit").indices.items():
        vintage = current - 168 * HOUR
        if vintage not in grid:
            if current != min(grid):
                raise ValueError("missing prior weekly fit")
            continue
        record = grid[vintage]
        if pd.Timestamp(record["latest_label"]) > vintage:
            raise ValueError("future information in stress test")
        rows = x.iloc[idx]
        for column, k in enumerate(STALE):
            model = record["models"][k]
            z = (rows[list(FEATURES[k])].to_numpy() - model["center"]) / model["scale"]
            out.iloc[idx, column] = np.exp(model["intercept"] + z @ model["slopes"])
    return out


def recheck(p: pd.DataFrame) -> dict:
    required = ["old_" + k for k in STALE]
    if not np.isfinite(p[required]).all().all():
        raise ValueError("missing staggered forecasts")
    y = p.y.to_numpy()
    delayed = {k: float(scores(y, p["old_" + k]).mean()) for k in STALE}
    return {
        "extra_hours": 168,
        "loss": delayed,
        "gains": {k: v - delayed["reversal"] for k, v in delayed.items() if k != "reversal"},
    }


def coefficients(fits: dict, asset_names, h, start, end) -> dict:
    values = {}
    for asset in asset_names:
        dates = [r for r in fits[asset, h] if start <= pd.Timestamp(r["cutoff"]) < end]
        beta = np.asarray([r["models"]["reversal"]["slopes"][-1] for r in dates])
        if not len(beta):
            raise ValueError("no refit in cohort")
        values[asset] = {
            "count": len(beta),
            "negative": int((beta < 0).sum()),
            "median": float(np.median(beta)),
            "q10": float(np.quantile(beta, 0.1)),
            "q90": float(np.quantile(beta, 0.9)),
            "max_gradient": max(m["gradient"] for r in dates for m in r["models"].values()),
        }
    return values


def _trial(seed: int, h: int) -> dict:
    """Generate covariates first. Hold both features and future noise fixed across paired outcomes."""
    rng = np.random.default_rng(seed)
    train = PLAN["training_hours"]
    n = train + 1440
    # One signed shock and an independently varied unwind and flow fraction per hour.
    r = rng.normal(0, 1, (n, 60))
    event = rng.integers(0, 55, size=n)
    ix = np.arange(n)
    signed = rng.choice([-1.0, 1.0], size=n) * rng.uniform(4, 12, n)
    r[ix, event] = signed
    amount = rng.uniform(0, 1, n)
    for k in range(1, 6):
        r[ix, event + k] -= signed * amount / 5
    value = rng.lognormal(0, 0.75, (n, 60))
    buy = value * rng.uniform(size=(n, 60))
    w, p, a = shock_terms(r, value, buy)
    mass = w.sum(axis=1)
    pressure = (w * p).sum(axis=1)
    undo = (w * a).sum(axis=1)
    overlap = (w * p * a).sum(axis=1)
    log_rv = np.log((r * r).mean(axis=1))
    x = np.column_stack((log_rv, mass, pressure, undo, overlap))
    # The null is in the span of the controls. Gamma noise has unit expectation,
    # with overlapping h-observation windows to retain serial dependence.
    noise = np.convolve(rng.gamma(2, 0.5, n + h - 1), np.ones(h) / h, mode="valid")
    baseline = -1.2 + 0.6 * log_rv + 0.25 * mass - 0.3 * pressure + 0.2 * undo
    strength = -3.0
    row = {
        "h": h,
        "seed": seed,
        "strength": strength,
        "inputs_sha256": hashlib.sha256(
            np.rint(np.column_stack((x, noise)) * 1e6).astype("<i8").tobytes()
        ).hexdigest(),
    }
    for label, effect in (("null", 0), ("signal", strength)):
        y = np.exp(baseline + effect * overlap) * noise
        # The last training average uses noise through train + h - 2.
        # Also report the same fits without the first h - 1 shared-noise test rows.
        losses = []
        for z in (x[:, :-1], x):
            fit = VarianceFit.train(z[:train], y[:train], PLAN["alpha"])
            losses.append(scores(y[train:], fit.variance(z[train:])))
        for suffix, first in (("_gain", 0), ("_purged_gain", h - 1)):
            row[label + suffix] = float(losses[0][first:].mean() - losses[1][first:].mean())
        row[label + "_coef"] = float(fit.slopes[-1] / fit.scale[-1])
    return row


def simulation(n: int = TRIALS) -> dict:
    rows = [_trial(42001 + i, h) for h in HORIZONS for i in range(n)]
    return {
        "description": "Fixed-design synthetic controls. Paired features and noise. No market returns.",
        "train": PLAN["training_hours"],
        "test": 1440,
        "per_horizon": n,
        "trials": rows,
    }


def check_simulation(saved: dict, n: int = TRIALS) -> dict:
    import copy

    output = simulation(n)
    expected = copy.deepcopy(output)
    observed = copy.deepcopy(saved)
    if len(observed["trials"]) != len(expected["trials"]):
        raise ValueError("missing paired control")
    for a, b in zip(observed["trials"], expected["trials"], strict=True):
        for name in (
            "signal_coef",
            "signal_gain",
            "null_coef",
            "null_gain",
            "null_purged_gain",
            "signal_purged_gain",
        ):
            if not np.isclose(a.pop(name), b.pop(name), rtol=1e-7, atol=1e-10):
                raise ValueError("simulation mismatch")
        # Hash integer micro-units to tolerate last-bit variation in input arithmetic.
    if expected != observed:
        raise ValueError("simulation design mismatch")
    return output
