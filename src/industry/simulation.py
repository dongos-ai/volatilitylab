"""Paired synthetic controls. No market data or model choice depends on these results."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from threadpoolctl import threadpool_limits

from src.config import TRADING_DAYS
from src.data.synthetic import SYNTHETIC_LABEL
from src.evaluation.losses import qlike_losses
from src.industry.source import Study
from src.industry.walk import forecast_member

N = 2000
FIRST_ORIGIN = 1100
TRAIN = 756
REPLICATIONS = 32
PERSISTENCE = 0.88
LOADING = 0.55


def oracle_variance(state: np.ndarray, horizon: int, shock: np.ndarray | None = None) -> np.ndarray:
    """Exact h-day expected annualised variance given latent state, optionally the shock.

    If the first shock is observed, advance one transition without noise.
    Integrate the remaining Gaussian log-variance innovations analytically.
    This diagnostic is never a feature of a fitted model.
    """
    if horizon < 1:
        raise ValueError("horizon must be positive")
    start = state if shock is None else PERSISTENCE * state - LOADING * shock
    powers = np.arange(horizon) + int(shock is None)
    weights = PERSISTENCE**powers
    residual_var = LOADING**2 * (1 - weights**2) / (1 - PERSISTENCE**2)
    return TRADING_DAYS * 1e-4 * np.exp(start[:, None] * weights + residual_var / 2).mean(axis=1)


def _paths(seed: int) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    """Identical target paths. Only one peer basket observes the driving innovation.

    The signed common shock u[t] governs tomorrow's log variance. A second,
    independent common shock gives null peers the same marginal structure.
    """
    rng = np.random.default_rng(np.random.SeedSequence([803, seed]))
    driver, independent, noise = rng.standard_normal((3, N))
    idiosyncratic = rng.standard_normal((N, 4))
    state = np.zeros(N)
    for t in range(1, N):
        state[t] = PERSISTENCE * state[t - 1] - LOADING * driver[t - 1]
    target = np.expm1(0.01 * np.exp(0.5 * state) * noise)
    dates = pd.bdate_range("2000-01-03", periods=N)

    def panel(common: np.ndarray) -> pd.DataFrame:
        peers = np.expm1(0.01 * (common[:, None] + 0.4 * idiosyncratic))
        return pd.DataFrame(
            np.column_stack([target, peers]),
            index=dates,
            columns=["Target", "Peer1", "Peer2", "Peer3", "Peer4"],
        )

    return panel(driver), panel(independent), state, driver


def control_panels(seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    signal, null, _, _ = _paths(seed)
    return signal, null


def _paired_run(seed: int, plan: Study) -> dict:
    signal, null, state, driver = _paths(seed)
    sample = replace(
        plan,
        members=tuple(signal.columns),
        train=TRAIN,
        test_start=signal.index[FIRST_ORIGIN].date().isoformat(),
    )
    data = {}
    for key, x in (("signal", signal), ("null", null)):
        data[key] = forecast_member(x, "Target", sample).predictions
    if not data["signal"][["actual", "own"]].equals(data["null"][["actual", "own"]]):
        raise ValueError("matched control paths diverged")
    deltas = {}
    for key, frame in data.items():
        for h in plan.horizons:
            rows = frame.loc[frame.horizon == h]
            diff = qlike_losses(rows.actual, rows.own) - qlike_losses(rows.actual, rows.peers)
            deltas[key, h] = float(diff.mean())
    # E[loss(v, unknown) - loss(v, known) | state, driver] equals
    # QLIKE(known, unknown) because the conditional mean of v is known.
    oracle = {}
    for h in plan.horizons:
        origins = slice(FIRST_ORIGIN, -h)
        known = oracle_variance(state[origins], h, driver[origins])
        unknown = oracle_variance(state[origins], h)
        oracle[h] = float(qlike_losses(np.sqrt(known), np.sqrt(unknown)).mean())
    return {"deltas": deltas, "oracle": oracle}


def run_controls(replications: int = REPLICATIONS, jobs: int = 1) -> dict:
    """Run the identical refit loop on the paired experiments indexed 0..R-1."""
    if replications < 1:
        raise ValueError("need at least one replication")
    plan = Study.load()
    with threadpool_limits(limits=1), parallel_config(backend="loky", inner_max_num_threads=1):
        runs = Parallel(n_jobs=jobs)(delayed(_paired_run)(seed, plan) for seed in range(replications))
    results = []
    for scenario, h in runs[0]["deltas"]:
        deltas = [r["deltas"][scenario, h] for r in runs]
        results.append(
            {
                "scenario": scenario,
                "horizon": h,
                "deltas": deltas,
                "mean": float(np.mean(deltas)),
                "positive": sum(d > 0 for d in deltas),
            }
        )
    oracle = {str(h): float(np.mean([r["oracle"][h] for r in runs])) for h in plan.horizons}
    return {
        "oracle_expected_gain": oracle,
        "data": SYNTHETIC_LABEL,
        "replications": replications,
        "sessions": N,
        "first_origin": FIRST_ORIGIN,
        "train": TRAIN,
        "results": results,
    }
