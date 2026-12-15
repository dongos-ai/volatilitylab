"""Machine-learning volatility models (docs/architecture.md §4).

All models map a row of causal features ``x_t`` (information through the close of ``t``)
to a strictly positive annualised volatility forecast of the forward target
``sigma_(t,h) = sqrt((252/h) * sum_{i=1..h} r_{t+i}^2)``.

* ``gbm_qlike``  -- ``HistGradientBoostingRegressor(loss="gamma")`` on the *variance*
  target ``y_vol**2`` (clipped at ``1e-10``). The gamma half-deviance
  ``s2/mu - ln(s2/mu) - 1`` is exactly the QLIKE loss used for evaluation (the full
  deviance is 2 x QLIKE), and the log link keeps predictions positive. The prediction
  estimates ``E[realised variance | x]``; the volatility forecast is its square root.
* ``gbm_logvol`` -- ``HistGradientBoostingRegressor(loss="squared_error")`` on ``ln(y_vol)``;
  forecast ``exp(prediction)``. This approximates the conditional *median* of volatility
  (for a log-normal-like error, ``exp(E[ln y]) <= E[y]``), so it is biased low for the mean;
  QLIKE penalises under-prediction. The bias is documented, not corrected.
* ``har_ridge``  -- HAR-style log-linear model:
  ``Pipeline([log(clip(x, 1e-6)), SimpleImputer(median), StandardScaler(), Ridge(alpha)])``
  on ``[rv_5, rv_20, rv_60, ewma_vol]`` predicting ``ln(y_vol)``; forecast ``exp(.)``.

* ``har_qlike`` -- penalised log-link variance regression using HAR scales, a downside share
  and a signed return. This is also the own-industry control in the panel study.

Leakage controls
----------------
* Every learned preprocessing step (imputer medians, scaler means/stds, GBM bin edges) is
  fitted inside ``fit`` on the rows passed to ``fit`` only; the walk-forward passes purged
  training rows.
* Early stopping is disabled everywhere: scikit-learn's internal validation split is
  random, not chronological, so it would let later observations select the model.
* Non-finite feature values (+/-inf) are treated as missing (NaN); gradient boosting
  handles NaN natively, the ridge pipeline imputes with the training median.

Numerical guards
----------------
``VOL_FLOOR = 1e-5`` (0.001% annualised) is applied to targets before log / variance
transforms (``ln(0)`` is undefined; zero realised vol can occur for stale prices) and as a
floor on forecasts. It is a numerical guard only and does not bind for any realistic
security. Models are deterministic given ``random_seed``.
"""

from __future__ import annotations

import logging
from typing import Any, Protocol, runtime_checkable

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.models.variance import VarianceFit, asymmetric_inputs

logger = logging.getLogger(__name__)

VOL_FLOOR: float = 1e-5                 # annualised vol; numerical guard only
VARIANCE_FLOOR: float = VOL_FLOOR**2    # 1e-10, the contract's variance clip
HAR_FEATURES: list[str] = ["rv_5", "rv_20", "rv_60", "ewma_vol"]
ASYMMETRIC_FEATURES = [*HAR_FEATURES, "downside_vol_20", "ret_1d"]
HAR_FEATURE_FLOOR: float = 1e-6

MODEL_NAMES: tuple[str, ...] = ("gbm_qlike", "gbm_logvol", "har_ridge", "har_qlike")

MODEL_LABELS: dict[str, str] = {
    "gbm_qlike": "Gradient boosting (QLIKE / gamma loss)",
    "gbm_logvol": "Gradient boosting (log-volatility, squared error)",
    "har_qlike": "Asymmetric HAR (variance QLIKE)",
    "har_ridge": "HAR-style ridge regression (log-linear)",
}

MODEL_DESCRIPTIONS: dict[str, str] = {
    "gbm_qlike": (
        "**Gradient boosting with a gamma (QLIKE) loss.** Scikit-learn's "
        "`HistGradientBoostingRegressor(loss=\"gamma\")` is trained on the forward realised "
        "**variance** `y²` (annualised, clipped at 1e-10 as a numerical guard). The gamma "
        "deviance equals 2 × QLIKE, so the model is fitted with the same loss used to evaluate "
        "it. Its log link keeps every prediction positive. The prediction estimates the "
        "conditional mean of realised variance, **E[variance | features]**; the volatility "
        "forecast shown is its square root. By Jensen's inequality the square root of the "
        "expected variance is slightly above the expected volatility. Early stopping is "
        "disabled because scikit-learn's internal validation split is random, not chronological."
    ),
    "gbm_logvol": (
        "**Gradient boosting on log-volatility.** "
        "`HistGradientBoostingRegressor(loss=\"squared_error\")` is trained on **ln(y)** and "
        "the forecast is **exp(prediction)**. Because it estimates the conditional mean of "
        "ln-volatility, the back-transformed forecast approximates the conditional **median** "
        "of volatility, which is **biased low for the mean**; QLIKE penalises under-prediction, "
        "so this model can score worse on QLIKE even when it ranks periods well. The bias is "
        "documented, not corrected. Early stopping is disabled (random internal split)."
    ),
    "har_qlike": (
        "**Asymmetric HAR (variance QLIKE).** Log volatility over 5, 20 and 60 sessions and the "
        "log EWMA are joined by the downside share of 20-session variance and today's signed "
        "return divided by daily 20-session RMS. Median imputation and standardisation use "
        "training rows only. A log-link regression minimises mean variance QLIKE with a ridge "
        "penalty on slopes. The volatility forecast is the square root of predicted variance."
    ),
    "har_ridge": (
        "**HAR-style ridge regression (log-linear).** A linear model in logs: ln(y) is "
        "regressed on ln(rv_5), ln(rv_20), ln(rv_60) and ln(ewma_vol) (inputs clipped at "
        "1e-6), in the spirit of Corsi's heterogeneous autoregressive (HAR) model. A "
        "scikit-learn `Pipeline` (median imputer → standard scaler → ridge) is fitted on the "
        "training rows only. The forecast is **exp(prediction)**, which approximates the "
        "conditional **median** of volatility (biased low for the mean)."
    ),
}

# <= 3 modest candidates per model; the FIRST entry is the default used when tuning is off.
# The boosting grids are deliberately shallow and strongly regularised: consecutive h-session
# targets overlap in h-1 returns, so ~1,000 training rows hold only ~1000/h independent
# outcomes, and trees cannot extrapolate beyond the volatility range seen in training. In a
# development experiment on simulated GARCH data (not the holdout), deeper trees
# (15 leaves, min_samples_leaf=40) fitted the training rows almost perfectly (in-sample QLIKE
# ~0.02) but had clearly worse walk-forward QLIKE than these settings.
_GBM_GRID: list[dict[str, Any]] = [
    {"learning_rate": 0.03, "max_iter": 100, "max_leaf_nodes": 4, "min_samples_leaf": 150,
     "l2_regularization": 1.0},                                   # default
    {"learning_rate": 0.03, "max_iter": 100, "max_leaf_nodes": 3, "min_samples_leaf": 200,
     "l2_regularization": 1.0},                                   # more conservative
    {"learning_rate": 0.05, "max_iter": 100, "max_leaf_nodes": 7, "min_samples_leaf": 100,
     "l2_regularization": 1.0},                                   # more flexible
]
PARAM_GRIDS: dict[str, list[dict[str, Any]]] = {
    "gbm_qlike": [dict(p) for p in _GBM_GRID],
    "gbm_logvol": [dict(p) for p in _GBM_GRID],
    "har_qlike": [{"alpha": 0.01}, {"alpha": 0.001}, {"alpha": 0.1}],
    "har_ridge": [
        {"alpha": 10.0},
        {"alpha": 1.0},
        {"alpha": 100.0},
    ],
}

_GBM_TUNABLE = frozenset({"learning_rate", "max_iter", "max_leaf_nodes", "max_depth", "min_samples_leaf",
                          "l2_regularization", "max_bins"})
_RIDGE_TUNABLE = frozenset({"alpha"})


@runtime_checkable
class VolatilityModel(Protocol):
    """Structural interface every forecasting model implements."""

    name: str

    def fit(self, X: pd.DataFrame, y_vol: pd.Series) -> "VolatilityModel": ...

    def predict(self, X: pd.DataFrame) -> np.ndarray: ...

    def get_params(self) -> dict: ...


# ---------------------------------------------------------------------------------------
# Helpers (pure)
# ---------------------------------------------------------------------------------------
def _as_matrix(X: pd.DataFrame, columns: list[str]) -> np.ndarray:
    """Select ``columns`` (by name) as a float64 matrix; +/-inf -> NaN."""
    missing = [c for c in columns if c not in X.columns]
    if missing:
        raise ValueError(f"missing feature columns: {missing}")
    arr = X.loc[:, columns].to_numpy(dtype=float, copy=True)
    arr[~np.isfinite(arr)] = np.nan
    return arr


def _clean_target(y_vol: pd.Series | np.ndarray) -> np.ndarray:
    """Validate the volatility target and apply the numerical floor ``VOL_FLOOR``."""
    y = np.asarray(y_vol, dtype=float).ravel()
    if not np.all(np.isfinite(y)):
        raise ValueError("target contains NaN/inf; drop rows without an observable label before fitting")
    if np.any(y < 0):
        raise ValueError("volatility target must be non-negative")
    return np.maximum(y, VOL_FLOOR)


def _log_clipped(X: np.ndarray) -> np.ndarray:
    """Stateless ``ln(max(x, 1e-6))`` (NaN stays NaN) used inside the HAR pipeline."""
    return np.log(np.clip(X, HAR_FEATURE_FLOOR, None))


def _finish(pred_vol: np.ndarray) -> np.ndarray:
    """Apply the documented numerical floor so every forecast is strictly positive."""
    return np.maximum(np.asarray(pred_vol, dtype=float), VOL_FLOOR)


# ---------------------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------------------
class _BaseModel:
    """Shared plumbing: parameter validation, feature bookkeeping, fitted-state checks."""

    name: str = ""
    _tunable: frozenset[str] = frozenset()

    def __init__(self, params: dict[str, Any], random_seed: int = 42) -> None:
        unknown = set(params) - set(self._tunable)
        if unknown:
            raise ValueError(f"{self.name}: unknown parameters {sorted(unknown)}")
        self.params: dict[str, Any] = dict(params)
        self.random_seed = int(random_seed)
        self.feature_names_: list[str] | None = None
        self.n_train_: int = 0

    def _check_fitted(self) -> list[str]:
        if self.feature_names_ is None:
            raise RuntimeError(f"{self.name}: model is not fitted")
        return self.feature_names_

    def _begin_fit(self, X: pd.DataFrame, y_vol: pd.Series | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cols = list(X.columns)
        y = _clean_target(y_vol)
        if len(X) != y.size:
            raise ValueError(f"X has {len(X)} rows but y has {y.size}")
        if y.size == 0:
            raise ValueError(f"{self.name}: cannot fit on zero rows")
        self.feature_names_ = cols
        self.n_train_ = int(y.size)
        return _as_matrix(X, cols), y

    def get_params(self) -> dict:
        return {"model": self.name, "random_seed": self.random_seed, **self.params}

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"{type(self).__name__}({self.params}, seed={self.random_seed})"


class GBMQlikeModel(_BaseModel):
    """Gamma-loss gradient boosting on realised variance; forecast = sqrt(E[variance | x])."""

    name = "gbm_qlike"
    _tunable = _GBM_TUNABLE

    def fit(self, X: pd.DataFrame, y_vol: pd.Series) -> "GBMQlikeModel":
        Xm, y = self._begin_fit(X, y_vol)
        variance = np.maximum(y**2, VARIANCE_FLOOR)
        self.estimator_ = HistGradientBoostingRegressor(
            loss="gamma", early_stopping=False, random_state=self.random_seed, **self.params)
        self.estimator_.fit(Xm, variance)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        cols = self._check_fitted()
        variance = self.estimator_.predict(_as_matrix(X, cols))
        return _finish(np.sqrt(np.maximum(variance, VARIANCE_FLOOR)))

    def get_params(self) -> dict:
        return {**super().get_params(), "loss": "gamma", "target": "variance", "early_stopping": False}


class GBMLogVolModel(_BaseModel):
    """Squared-error gradient boosting on ln(vol); forecast = exp(prediction) (~ conditional median)."""

    name = "gbm_logvol"
    _tunable = _GBM_TUNABLE

    def fit(self, X: pd.DataFrame, y_vol: pd.Series) -> "GBMLogVolModel":
        Xm, y = self._begin_fit(X, y_vol)
        self.estimator_ = HistGradientBoostingRegressor(
            loss="squared_error", early_stopping=False, random_state=self.random_seed, **self.params)
        self.estimator_.fit(Xm, np.log(y))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        cols = self._check_fitted()
        return _finish(np.exp(self.estimator_.predict(_as_matrix(X, cols))))

    def get_params(self) -> dict:
        return {**super().get_params(), "loss": "squared_error", "target": "log_vol", "early_stopping": False}


class HarRidgeModel(_BaseModel):
    """HAR-style log-linear ridge; all preprocessing inside a Pipeline fitted on training rows."""

    name = "har_ridge"
    _tunable = _RIDGE_TUNABLE

    def fit(self, X: pd.DataFrame, y_vol: pd.Series) -> "HarRidgeModel":
        Xm, y = self._begin_fit(X, y_vol)
        self.pipeline_ = Pipeline([
            ("log", FunctionTransformer(_log_clipped)),
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=float(self.params.get("alpha", 10.0)))),
        ])
        self.pipeline_.fit(Xm, np.log(y))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        cols = self._check_fitted()
        return _finish(np.exp(self.pipeline_.predict(_as_matrix(X, cols))))

    def get_params(self) -> dict:
        return {**super().get_params(), "target": "log_vol", "inputs": "log of HAR features"}


class HarQlikeModel(_BaseModel):
    """Asymmetric HAR using a log link for positive conditional mean variance."""

    name = "har_qlike"
    _tunable = _RIDGE_TUNABLE

    def fit(self, X: pd.DataFrame, y_vol: pd.Series) -> "HarQlikeModel":
        raw, y = self._begin_fit(X.loc[:, ASYMMETRIC_FEATURES], y_vol)
        self.fit_ = VarianceFit.train(asymmetric_inputs(raw), y**2, float(self.params.get("alpha", 0.01)))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        raw = _as_matrix(X, self._check_fitted())
        return _finish(np.sqrt(self.fit_.variance(asymmetric_inputs(raw))))

    def get_params(self) -> dict:
        return {**super().get_params(), "loss": "QLIKE", "target": "variance", "link": "log"}


_MODEL_CLASSES: dict[str, type[_BaseModel]] = {
    "gbm_qlike": GBMQlikeModel,
    "gbm_logvol": GBMLogVolModel,
    "har_ridge": HarRidgeModel,
    "har_qlike": HarQlikeModel,
}


def make_model(name: str, params: dict | None = None, random_seed: int = 42) -> VolatilityModel:
    """Instantiate an unfitted model; ``params=None`` -> ``PARAM_GRIDS[name][0]`` (the default)."""
    if name not in _MODEL_CLASSES:
        raise ValueError(f"unknown model {name!r}; choose one of {list(_MODEL_CLASSES)}")
    chosen = dict(PARAM_GRIDS[name][0] if params is None else params)
    return _MODEL_CLASSES[name](chosen, random_seed=random_seed)  # type: ignore[return-value]


def feature_columns_for(name: str, available: list[str]) -> list[str]:
    """Feature columns a model uses: all inputs for the GBMs or the model-specific HAR subset.

    Raises ``ValueError`` if a HAR input is missing.
    """
    if name not in _MODEL_CLASSES:
        raise ValueError(f"unknown model {name!r}; choose one of {list(_MODEL_CLASSES)}")
    if name in ("har_ridge", "har_qlike"):
        required = ASYMMETRIC_FEATURES if name == "har_qlike" else HAR_FEATURES
        missing = [c for c in required if c not in available]
        if missing:
            raise ValueError(f"{name} requires features {required}; missing {missing}")
        return list(required)
    return list(available)
