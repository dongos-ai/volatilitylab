"""A rolling, balanced panel with the same forecast origins for every competitor."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from threadpoolctl import threadpool_limits

from src.features.engineering import downside_volatility
from src.features.targets import forward_realized_vol
from src.features.volatility import ewma_volatility, trailing_realized_vol
from src.industry.source import Study, peer_returns
from src.models.gjr import fit_gjr
from src.models.ml import HAR_FEATURES, VOL_FLOOR, make_model
from src.models.variance import VarianceFit, asymmetric_inputs

_FEATURES = ("log_rv5", "log_rv20", "log_rv60", "log_ewma", "down_share", "shock")
_STALE = 252


@dataclass
class Ledger:
    predictions: pd.DataFrame
    refits: pd.DataFrame


def _inputs(r: pd.Series) -> np.ndarray:
    return np.column_stack(
        [
            *(trailing_realized_vol(r, w) for w in (5, 20, 60)),
            ewma_volatility(r),
            downside_volatility(r, 20),
            r,
        ]
    )


def design_matrices(simple: pd.DataFrame, member: str) -> dict[str, np.ndarray]:
    """Precompute causal transforms. Learned quantities belong to the refit loop."""
    raw = _inputs(np.log1p(simple[member]))
    own = asymmetric_inputs(raw)
    peer = asymmetric_inputs(_inputs(peer_returns(simple, member)))

    def with_delay(lag: int) -> np.ndarray:
        shifted = np.full_like(peer, np.nan)
        shifted[lag:] = peer[:-lag]
        return np.column_stack((own, shifted))

    return {
        "raw": raw,
        "symmetric": own[:, :4],
        "own": own,
        "peers": np.column_stack((own, peer)),
        "lag1": with_delay(1),
        "stale": with_delay(_STALE),
    }


def _check_panel(simple: pd.DataFrame, plan: Study) -> int:
    dates = simple.index
    if (
        not isinstance(dates, pd.DatetimeIndex)
        or not dates.is_monotonic_increasing
        or not dates.is_unique
        or dates.tz is not None
        or dates.hasnans
    ):
        raise ValueError("need unique chronological daily session dates")
    if tuple(simple.columns) != plan.members or not simple.columns.is_unique:
        raise ValueError("expected the complete ordered industry panel")
    if not np.isfinite(simple.to_numpy()).all() or (simple <= -1).any().any():
        raise ValueError("missing or invalid daily simple returns")
    start = int(dates.searchsorted(pd.Timestamp(plan.test_start)))
    earliest_train = start - max(plan.horizons) + 1 - plan.train
    if earliest_train < _STALE + 59 or start + max(plan.horizons) >= len(dates):
        raise ValueError("insufficient history for training, delayed inputs or evaluation")
    return start


def forecast_member(simple: pd.DataFrame, member: str, plan: Study) -> Ledger:
    """Fit one industry. The forward series is accessed only for mature labels and scoring."""
    start = _check_panel(simple, plan)
    dates = simple.index
    returns = np.log1p(simple[member])
    r = returns.to_numpy()
    design = design_matrices(simple, member)
    raw = design.pop("raw")
    har = pd.DataFrame(raw[:, :4], columns=HAR_FEATURES, index=dates)
    targets = {h: forward_realized_vol(returns, h) for h in plan.horizons}
    output = {h: {k: np.full(len(r) - h - start, np.nan) for k in plan.models} for h in plan.horizons}
    refits = []

    for t in range(start, len(r) - min(plan.horizons), plan.refit):
        # GJR is fitted once per close and filtered forward, never fitted to the forecast block.
        gjr = fit_gjr(r[t + 1 - plan.train : t + 1])
        for h in plan.horizons:
            if t + h >= len(r):
                continue
            end = min(t + plan.refit, len(r) - h)
            test = slice(t, end)
            destination = slice(t - start, end - start)
            # With a target spanning p+1..p+h, the last training origin is T-h.
            train = slice(t - h + 1 - plan.train, t - h + 1)
            y = targets[h].iloc[train]
            if len(y) != plan.train or not np.isfinite(y).all():
                raise ValueError(f"incomplete training targets at {dates[t]}")
            predictions = output[h]
            predictions["hist"][destination] = raw[test, 1]
            predictions["ewma"][destination] = raw[test, 3]
            predictions["gjr"][destination] = gjr.forecast(r[t + 1 : end], h)
            ridge = make_model("har_ridge", {"alpha": 10.0}).fit(har.iloc[train], y)
            predictions["har_ridge"][destination] = ridge.predict(har.iloc[test])

            audit = {
                "industry": member,
                "horizon": h,
                "refit_date": dates[t],
                "train_start": dates[train.start],
                "train_end": dates[train.stop - 1],
                "last_label": dates[train.stop - 1 + h],
                "predict_end": dates[end - 1],
                "gjr_start": dates[t + 1 - plan.train],
                "gjr_omega": gjr.omega,
                "gjr_alpha": gjr.alpha,
                "gjr_gamma": gjr.gamma,
                "gjr_beta": gjr.beta,
                "gjr_persistence": gjr.persistence,
                "gjr_next_variance": gjr.next_var,
            }
            variance = np.maximum(y.to_numpy(), VOL_FLOOR) ** 2
            for key, x in design.items():
                fit = VarianceFit.train(x[train], variance, plan.alpha)
                predictions[key][destination] = np.maximum(np.sqrt(fit.variance(x[test])), VOL_FLOOR)
                audit[f"{key}_gradient"] = fit.gradient_norm
                audit[f"{key}_iterations"] = fit.iterations
                if key == "peers":
                    # Coefficients are per training standard deviation, on log variance.
                    names = (f"{group}_{feature}" for group in ("self", "peer") for feature in _FEATURES)
                    audit.update(zip(names, fit.slopes, strict=True))
            refits.append(audit)

    predictions = []
    for h in plan.horizons:
        origins = np.arange(start, len(dates) - h)
        scheduled = start + (origins - start) // plan.refit * plan.refit
        predictions.append(
            pd.DataFrame(
                {
                    "industry": member,
                    "horizon": h,
                    "date": dates[origins],
                    "label_date": dates[origins + h],
                    "refit_date": dates[scheduled],
                    "actual": targets[h].to_numpy()[origins],
                    **output[h],
                }
            )
        )
    return Ledger(pd.concat(predictions, ignore_index=True), pd.DataFrame(refits))


def validate_ledger(frame: pd.DataFrame, dates: pd.DatetimeIndex, plan: Study) -> None:
    """Require every industry, date, horizon and model. Never silently select complete cases."""
    key = ["industry", "horizon", "date"]
    if frame.duplicated(key).any() or frame[key].isna().any().any():
        raise ValueError("duplicate or missing forecast keys")
    start = int(dates.searchsorted(pd.Timestamp(plan.test_start)))
    expected = sum(len(dates) - h - start for h in plan.horizons) * len(plan.members)
    if len(frame) != expected:
        raise ValueError("wrong number of panel forecasts")
    actual_dates = dates.get_indexer(frame.date)
    horizon = frame.horizon.to_numpy()
    if (
        not frame.industry.isin(plan.members).all()
        or not frame.horizon.isin(plan.horizons).all()
        or (actual_dates < start).any()
        or (actual_dates + horizon >= len(dates)).any()
    ):
        raise ValueError("forecast origin, industry or horizon is outside the study")
    scheduled = start + (actual_dates - start) // plan.refit * plan.refit
    if not np.array_equal(dates.get_indexer(frame.label_date), actual_dates + horizon) or not np.array_equal(
        dates.get_indexer(frame.refit_date), scheduled
    ):
        raise ValueError("unexpected label or refit date")
    values = frame.loc[:, ["actual", *plan.models]].to_numpy()
    if not np.isfinite(values).all() or (values[:, 0] < 0).any() or (values[:, 1:] <= 0).any():
        raise ValueError("incomplete or invalid forecasts and outcomes")


def forecast_panel(simple: pd.DataFrame, plan: Study, jobs: int = 1) -> Ledger:
    _check_panel(simple, plan)
    with threadpool_limits(limits=1), parallel_config(backend="loky", inner_max_num_threads=1):
        members = Parallel(n_jobs=jobs)(
            delayed(forecast_member)(simple, member, plan) for member in plan.members
        )
    predictions = pd.concat([m.predictions for m in members], ignore_index=True)
    validate_ledger(predictions, simple.index, plan)
    return Ledger(predictions, pd.concat([m.refits for m in members], ignore_index=True))
