"""Typed, immutable research configuration.

Every run of the research pipeline is fully described by a :class:`ResearchConfig`.
The configuration is hashed (``config_hash``) and stored in the experiment manifest,
so a run can be reproduced from its manifest plus the cached data snapshot.

Conventions used throughout the project
---------------------------------------
* Volatility values are *decimals* (0.20 == 20% annualised) everywhere internally.
  Only the presentation layer converts to percentages, and labels them as such.
* Annualisation uses 252 trading sessions per year (``TRADING_DAYS``).
* Dates in configuration are ISO ``YYYY-MM-DD`` strings so the config is hashable
  and JSON-serialisable.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, fields, is_dataclass, replace
from pathlib import Path
from typing import Any, Literal

TRADING_DAYS: int = 252
SUPPORTED_HORIZONS: tuple[int, ...] = (5, 20)
BACKTEST_HORIZON: int = 20  # the volatility-targeting backtest always uses the 20-session forecast

ModelName = Literal["gbm_qlike", "gbm_logvol", "har_ridge", "har_qlike"]
PointModelTraining = Literal["all_observable", "before_calibration"]
DataMode = Literal["market", "synthetic"]

# ---------------------------------------------------------------------------------------
# Analysis tiers (src.pipeline decides the tier from the usable history; docs/methodology.md)
# ---------------------------------------------------------------------------------------
AnalysisTier = Literal["full", "short", "basic"]
TIER_LABELS: dict[str, str] = {
    "full": "Full analysis",
    "short": "Short-history analysis",
    "basic": "Basic analysis",
}
#: Fewest usable daily sessions for any analysis (the "basic" tier, about three months). The data
#: loader uses it as its floor; fewer sessions raise InsufficientHistoryError.
BASIC_MIN_SESSIONS: int = 63
#: Short-history profile, derived from the user's configuration by
#: ``src.pipeline.short_profile_config`` (every model size is ``min(user value, cap)``).
SHORT_PROFILE_WARMUP: int = 60           # feature warm-up; equals the longest allowed lookback
SHORT_PROFILE_MAX_LOOKBACK: int = 60     # ML features with a longer lookback are left out
SHORT_PROFILE_MIN_TRAIN: int = 252
SHORT_PROFILE_CALIBRATION: int = 126
SHORT_PROFILE_MIN_CALIBRATION: int = 63
SHORT_PROFILE_MIN_HOLDOUT: int = 63
SHORT_PROFILE_DEV_FOLDS: int = 2
SHORT_PROFILE_REGIME_MIN_TRAIN: int = 252
#: A history "starts at the chosen start date" (the range, not the listing, limits it) when its
#: first session is at most this many calendar days after the requested start: weekends, holidays
#: and the first rows lost to cleaning. The frontend uses the same rule (web/src/lib/tier.ts,
#: ``limitedByStartDate``).
START_DATE_GAP_DAYS: int = 10


def history_starts_at_start_date(first_session: object, requested_start: object) -> bool:
    """True if ``first_session`` is 0 to :data:`START_DATE_GAP_DAYS` calendar days after ``requested_start``."""
    from datetime import date as _date

    try:
        first = _date.fromisoformat(str(first_session)[:10])
        start = _date.fromisoformat(str(requested_start)[:10])
    except (TypeError, ValueError):
        return False
    return 0 <= (first - start).days <= START_DATE_GAP_DAYS


@dataclass(frozen=True)
class DataConfig:
    ticker: str = "SPY"
    benchmark: str | None = "SPY"  # None disables benchmark features
    start: str = "2016-01-01"
    end: str | None = None  # None -> "today" resolved at run time (recorded in the manifest)
    mode: DataMode = "market"
    synthetic_seed: int = 7
    min_sessions: int = 1_300  # hard floor; the walk-forward may require more (see models.splits)


@dataclass(frozen=True)
class FeatureConfig:
    include_benchmark_features: bool = True
    warmup: int = 252  # rows dropped at the start so every lookback window is complete


@dataclass(frozen=True)
class ModelConfig:
    model: ModelName = "gbm_qlike"
    hist_vol_window: int = 20
    ewma_lambda: float = 0.94
    ewma_init_window: int = 20
    min_train_size: int = 504
    max_train_size: int | None = None  # None -> expanding window
    calibration_size: int = 252
    min_calibration_size: int = 126
    refit_every: int = 21
    # "all_observable": the point-forecast model at refit T trains on every label observable at T
    #   (rows p <= T - h); interval quantiles come from a companion model of the same
    #   specification trained only on rows before a held-back calibration segment.
    # "before_calibration": strict split layout -- the point model IS the calibration model and
    #   never sees the calibration segment (staler forecasts; exact split-conformal layout).
    point_model_training: PointModelTraining = "all_observable"
    tune: bool = True
    tuning_refit_every: int = 63  # coarser schedule used only while comparing candidate params
    holdout_fraction: float = 0.30
    min_holdout_size: int = 126
    n_dev_folds: int = 4
    interval_coverage: float = 0.80
    recent_error_window: int = 63
    recent_error_ratio_warning: float = 1.5
    random_seed: int = 42


@dataclass(frozen=True)
class RegimeConfig:
    n_states: int = 4
    refit_every: int = 63
    min_train_size: int = 504
    covariance_type: Literal["full", "diag", "tied", "spherical"] = "full"
    n_init: int = 3
    reg_covar: float = 1e-4
    min_transition_obs: int = 100
    relabel_distance_warning: float = 1.5
    include_retrospective: bool = True
    random_seed: int = 42


@dataclass(frozen=True)
class BacktestConfig:
    target_vol: float = 0.10
    commission_bps: float = 1.0
    slippage_bps: float = 4.0
    cash_rate_annual: float = 0.0
    rebalance_band: float = 0.05
    max_weight: float = 1.0
    initial_capital: float = 100_000.0
    liquidate_at_end: bool = True
    cost_sensitivity_bps: tuple[float, ...] = (0.0, 5.0, 10.0, 25.0, 50.0)
    var_level: float = 0.95


@dataclass(frozen=True)
class ImportanceConfig:
    n_repeats: int = 10
    block_length: int = 20
    random_seed: int = 42


@dataclass(frozen=True)
class ResearchConfig:
    data: DataConfig = field(default_factory=DataConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    regime: RegimeConfig = field(default_factory=RegimeConfig)
    backtest: BacktestConfig = field(default_factory=BacktestConfig)
    importance: ImportanceConfig = field(default_factory=ImportanceConfig)
    horizon: int = 20  # forecast horizon shown in the Forecasts view (5 or 20)

    def __post_init__(self) -> None:
        if self.horizon not in SUPPORTED_HORIZONS:
            raise ValueError(f"horizon must be one of {SUPPORTED_HORIZONS}, got {self.horizon}")
        if not 0.5 <= self.model.interval_coverage < 1.0:
            raise ValueError("interval_coverage must be in [0.5, 1.0)")
        if not 0.0 < self.model.holdout_fraction < 1.0:
            raise ValueError("holdout_fraction must be in (0, 1)")
        if not 0.0 < self.model.ewma_lambda < 1.0:
            raise ValueError("ewma_lambda must be in (0, 1)")
        if self.backtest.target_vol <= 0:
            raise ValueError("target_vol must be positive")
        if not 0.0 < self.backtest.max_weight <= 1.0:
            raise ValueError("max_weight must be in (0, 1]; leverage is not supported")
        if self.backtest.commission_bps < 0 or self.backtest.slippage_bps < 0:
            raise ValueError("transaction costs cannot be negative")
        if self.model.point_model_training not in ("all_observable", "before_calibration"):
            raise ValueError("point_model_training must be 'all_observable' or 'before_calibration'")
        if self.regime.n_states < 2 or self.regime.n_states > 8:
            raise ValueError("n_states must be between 2 and 8")

    @property
    def horizons(self) -> tuple[int, ...]:
        """Horizons the pipeline must compute: the displayed one plus the backtest horizon."""
        return tuple(sorted({self.horizon, BACKTEST_HORIZON}))

    def to_dict(self) -> dict[str, Any]:
        return _to_jsonable(asdict(self))

    def config_hash(self) -> str:
        """Stable SHA-256 (first 16 hex chars) of the canonical JSON representation."""
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ResearchConfig":
        sections = {
            "data": DataConfig,
            "features": FeatureConfig,
            "model": ModelConfig,
            "regime": RegimeConfig,
            "backtest": BacktestConfig,
            "importance": ImportanceConfig,
        }
        kwargs: dict[str, Any] = {}
        for key, section_cls in sections.items():
            kwargs[key] = _build_section(section_cls, raw.get(key, {}) or {})
        if "horizon" in raw:
            kwargs["horizon"] = int(raw["horizon"])
        unknown = set(raw) - set(sections) - {"horizon"}
        if unknown:
            raise ValueError(f"Unknown configuration sections: {sorted(unknown)}")
        return cls(**kwargs)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ResearchConfig":
        import yaml

        with open(path, encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        return cls.from_dict(raw)

    def with_updates(self, **sections: dict[str, Any]) -> "ResearchConfig":
        """Return a copy with selected fields replaced, e.g. ``with_updates(data={"ticker": "AAPL"})``.

        The top-level ``horizon`` may be passed directly as ``horizon=5``.
        """
        changes: dict[str, Any] = {}
        for name, value in sections.items():
            if name == "horizon":
                changes["horizon"] = int(value)  # type: ignore[arg-type]
                continue
            current = getattr(self, name)
            changes[name] = replace(current, **value)
        return replace(self, **changes)


def _build_section(section_cls: type, values: dict[str, Any]) -> Any:
    valid = {f.name: f for f in fields(section_cls)}
    unknown = set(values) - set(valid)
    if unknown:
        raise ValueError(f"Unknown keys for {section_cls.__name__}: {sorted(unknown)}")
    defaults = section_cls()
    coerced = {}
    for key, value in values.items():
        default = getattr(defaults, key)
        if isinstance(value, list):
            value = tuple(value)
        # Coerce ints to floats where the default is a float so that YAML "100000" and the
        # dataclass default 100000.0 produce the same config hash.
        if isinstance(default, float) and isinstance(value, int) and not isinstance(value, bool):
            value = float(value)
        elif isinstance(default, tuple) and default and isinstance(default[0], float):
            value = tuple(float(v) for v in value)
        coerced[key] = value
    return section_cls(**coerced)


def _to_jsonable(obj: Any) -> Any:
    if is_dataclass(obj) and not isinstance(obj, type):
        return _to_jsonable(asdict(obj))
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    return obj


def load_default_config(path: str | Path | None = None) -> ResearchConfig:
    """Load ``configs/default.yaml`` if it exists, otherwise the dataclass defaults."""
    if path is None:
        path = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"
    path = Path(path)
    if path.exists():
        return ResearchConfig.from_yaml(path)
    return ResearchConfig()
