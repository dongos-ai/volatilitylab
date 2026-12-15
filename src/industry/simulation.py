"""Paired synthetic controls. No market data or model choice depends on these results."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from threadpoolctl import threadpool_limits

from src.data.synthetic import SYNTHETIC_LABEL
from src.evaluation.losses import qlike_losses
from src.industry.source import Study
from src.industry.walk import forecast_member

N = 2000
FIRST_ORIGIN = 1100
TRAIN = 756
REPLICATIONS = 32


def control_panels(seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Identical target paths. Only one peer basket observes the driving innovation.

    The signed common shock u[t] governs tomorrow's log variance. A second,
    independent common shock gives null peers the same marginal structure.
    """
    rng = np.random.default_rng(np.random.SeedSequence([803, seed]))
    driver, independent, noise = rng.standard_normal((3, N))
    idiosyncratic = rng.standard_normal((N, 4))
    state = np.zeros(N)
    for t in range(1, N):
        state[t] = 0.88 * state[t - 1] - 0.55 * driver[t - 1]
    target = np.expm1(0.01 * np.exp(0.5 * state) * noise)
    dates = pd.bdate_range("2000-01-03", periods=N)

    def panel(common: np.ndarray) -> pd.DataFrame:
        peers = np.expm1(0.01 * (common[:, None] + 0.4 * idiosyncratic))
        return pd.DataFrame(np.column_stack([target, peers]), index=dates,
                            columns=["Target", "Peer1", "Peer2", "Peer3", "Peer4"])

    return panel(driver), panel(independent)


def _paired_run(seed: int, plan: Study) -> dict:
    signal, null = control_panels(seed)
    sample = replace(plan, members=tuple(signal.columns), train=TRAIN,
                     test_start=signal.index[FIRST_ORIGIN].date().isoformat())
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
    return deltas


def run_controls(replications: int = REPLICATIONS, jobs: int = 1) -> dict:
    """Run the identical refit loop on the paired experiments indexed 0..R-1."""
    if replications < 1:
        raise ValueError("need at least one replication")
    plan = Study.load()
    with threadpool_limits(limits=1), parallel_config(backend="loky", inner_max_num_threads=1):
        runs = Parallel(n_jobs=jobs)(delayed(_paired_run)(seed, plan) for seed in range(replications))
    results = []
    for (scenario, h) in runs[0]:
        deltas = [r[scenario, h] for r in runs]
        results.append({"scenario": scenario, "horizon": h, "deltas": deltas,
                        "mean": float(np.mean(deltas)), "positive": sum(d > 0 for d in deltas)})
    return {"data": SYNTHETIC_LABEL, "replications": replications, "sessions": N,
            "first_origin": FIRST_ORIGIN, "train": TRAIN, "results": results}
