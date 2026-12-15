"""End-to-end research pipeline: data -> features -> forecasts -> evaluation -> regimes ->
importance -> backtest -> manifest.

``run_research(config)`` is the single entry point used by the web API (``src.api``), the CLI
(``scripts/run_research.py``) and the end-to-end tests. It performs no presentation work and
never switches data sources on its own: the data mode in the configuration decides the
provider, and a provider failure is raised to the caller (there is no synthetic fallback).

Analysis tiers (docs/methodology.md, "Analysis tiers")
------------------------------------------------------
The data are loaded with a floor of ``BASIC_MIN_SESSIONS`` (63) usable sessions; the depth of
the analysis is then decided from the clean history by :func:`plan_analysis`:

* **full** -- at least ``config.data.min_sessions`` sessions AND the walk-forward requirement
  of the user's configuration is met: the standard protocol, run with the user's configuration
  unchanged (its numbers are bit-identical to the pre-tier pipeline;
  ``tests/test_full_tier_golden.py``).
* **short** -- otherwise, if the *short profile* (:func:`short_profile_config`) fits: the same
  model and purged walk-forward with smaller windows, no tuning, and only features whose lookback
  is at most 60 sessions (warm-up 60). Regimes, importance and the backtest run when feasible and
  are ``None`` with a plain note otherwise.
* **basic** -- otherwise: no model, no walk-forward, no intervals, regimes, importance or backtest;
  simple causal estimates only (:class:`BasicAnalysis`).

``result.config`` is always the user's configuration (cache keys and the run id are unchanged);
the configuration the models actually used is ``result.effective_config``.

Information-flow guarantees (see docs/methodology.md):

* every historical forecast comes from the purged walk-forward (``src.models.walkforward``);
  the latest full-history model is only used for the latest forecast;
* the backtest consumes only those historical out-of-sample forecasts;
* regime assignments shown by default are causal walk-forward posteriors;
* feature importance is measured on the final holdout with the same walk-forward models that
  produced each holdout forecast;
* every number of a basic analysis on row ``t`` uses sessions ``<= t`` only.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, date, datetime

import numpy as np
import pandas as pd

from src.backtesting.comparison import StrategyComparison, run_strategy_comparison
from src.config import (
    BACKTEST_HORIZON,
    BASIC_MIN_SESSIONS,
    SHORT_PROFILE_CALIBRATION,
    SHORT_PROFILE_DEV_FOLDS,
    SHORT_PROFILE_MAX_LOOKBACK,
    SHORT_PROFILE_MIN_CALIBRATION,
    SHORT_PROFILE_MIN_HOLDOUT,
    SHORT_PROFILE_MIN_TRAIN,
    SHORT_PROFILE_REGIME_MIN_TRAIN,
    SHORT_PROFILE_WARMUP,
    SUPPORTED_HORIZONS,
    TIER_LABELS,
    TRADING_DAYS,
    ResearchConfig,
    history_starts_at_start_date,
)
from src.data.cache import ParquetCache
from src.data.errors import InsufficientHistoryError, InvalidTickerError, ResearchError
from src.data.loader import DataMeta, load_market_data
from src.data.providers import MarketDataProvider, get_provider
from src.data.quality import QualityReport, check_calendar_alignment, trading_span
from src.evaluation.importance import ImportanceResult, block_permutation_importance
from src.evaluation.challenger import GjrComparison, compare_gjr
from src.evaluation.metrics import EvaluationSummary, evaluate_forecasts
from src.features.engineering import (
    BENCHMARK_FEATURES,
    FEATURE_GROUPS,
    MIN_SESSIONS_FOR_COMPLETE_FEATURES,
    build_features,
    build_regime_features,
    feature_names,
    features_within_lookback,
    modelling_start,
)
from src.features.targets import forward_realized_vol, log_returns
from src.features.volatility import trailing_realized_vol
from src.models.baselines import baseline_forecasts
from src.models.walkforward import WalkForwardResult, minimum_history_rows, run_walkforward
from src.regimes.gmm import REGIME_FEATURE_COLUMNS, RegimeResult, run_regime_detection

logger = logging.getLogger(__name__)

ProgressFn = Callable[[float, str], None]

# Relative share of the progress bar per stage (sums to 1).
_STAGE_WEIGHTS: dict[str, float] = {
    "data": 0.06,
    "features": 0.04,
    "forecasts": 0.56,
    "regimes": 0.12,
    "importance": 0.08,
    "backtest": 0.10,
    "manifest": 0.04,
}
BENCHMARK_MIN_SESSIONS: int = 60
#: Trailing realised-volatility windows reported by a basic analysis (the landscape windows).
BASIC_VOL_WINDOWS: tuple[int, ...] = (5, 10, 20, 60)
#: Column whose finite values form the "versus its own history" comparison (as in the glance).
VOL_HISTORY_COLUMN: str = "rv_20"
#: Feature group left out of the models when the provider's volume data are unusable.
VOLUME_FEATURES: tuple[str, ...] = tuple(FEATURE_GROUPS["volume"])


# ---------------------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------------------
@dataclass
class BasicAnalysis:
    """Model-free volatility estimates of a basic analysis (too little history for a tested model).

    Every value is computed from the cleaned prices with the canonical causal estimators
    (``src.features.volatility``, ``src.models.baselines``); a value on session ``t`` uses
    sessions ``<= t`` only. Volatilities are annualised decimals (252 sessions a year). These are
    simple estimates, not forecasts from a tested model, and nothing here says anything about the
    direction of prices.
    """

    horizon: int                          # the selected horizon (sessions)
    n_sessions: int                       # usable daily sessions
    first_session: pd.Timestamp
    last_session: pd.Timestamp
    last_close: float                     # last reported close (prices["raw_close"]), listing currency
    latest_return: float | None           # simple return of the adjusted close on the last session
    latest_log_return: float | None       # ln(C_T / C_(T-1)) on the adjusted close
    realized_vol: dict[int, float | None]  # trailing RMS vol at the last session, windows 5/10/20/60 (None if undefined)
    hist_vol: float | None                # historical-volatility baseline (hist_vol_window sessions) at the last session
    ewma_vol: float | None                # EWMA baseline at the last session
    hist_vol_window: int
    ewma_lambda: float
    ewma_init_window: int
    typical_move_pct: float | None        # one-sd move over `horizon` sessions: ewma_vol * sqrt(horizon / 252)
    typical_move_price: float | None      # last_close * typical_move_pct (listing currency)
    typical_moves: dict[int, float | None]  # the same for every supported horizon {5: ..., 20: ...}
    vol_history: pd.Series                # every finite rv_20 value (the short "own history")
    vol_history_start: pd.Timestamp | None
    vol_history_note: str                 # plain sentence: how short that history is
    rv20_percentile: float | None         # 100 * mean(vol_history < realized_vol[20])
    ewma_percentile: float | None         # 100 * mean(vol_history < ewma_vol)
    median_vol: float | None              # median(vol_history)
    features: pd.DataFrame                # feature frame from the first session with rv_60 (volatility landscape)
    estimates: pd.DataFrame               # daily: close, raw_close, log_return, rv_5..rv_60, hist_vol, ewma_vol
    notes: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class AnalysisPlan:
    """Outcome of :func:`plan_analysis`: the tier and how the models will be configured."""

    tier: str                             # "full" | "short" | "basic"
    effective_config: ResearchConfig      # config the models use (the user's config for full / basic)
    feature_names: tuple[str, ...]        # allowed ML feature columns (benchmark names included); () for basic
    volume_dropped: bool                  # the volume feature group is left out (unusable volume data)
    requirements: dict[str, int]          # sessions needed per tier: {"full", "short", "basic"}
    sessions: int
    first_session: str
    data_problem: dict[str, str]          # tier -> why it failed although the history was long enough


@dataclass
class ResearchResult:
    """Everything one research run produced. Pure data; no UI objects.

    A basic analysis has ``forecasts == {}``, ``evaluations == {}``, ``regimes is None``,
    ``importance is None``, ``backtest is None`` and ``basic`` set; a short-history analysis may
    have ``regimes``, ``importance`` or ``backtest`` set to ``None`` (with a note). ``features``
    is the modelling frame (full / short) or the basic analysis's landscape frame.
    """

    run_id: str
    created_at: str
    config: ResearchConfig
    prices: pd.DataFrame
    benchmark_prices: pd.DataFrame | None
    data_meta: DataMeta
    benchmark_meta: DataMeta | None
    quality: QualityReport
    benchmark_quality: QualityReport | None
    returns: pd.Series
    features: pd.DataFrame
    regime_features: pd.DataFrame
    forecasts: dict[int, WalkForwardResult]
    evaluations: dict[int, EvaluationSummary]
    regimes: RegimeResult | None
    importance: ImportanceResult | None
    backtest: StrategyComparison | None
    manifest: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)
    benchmark_features_used: bool = False
    notes: list[str] = field(default_factory=list)
    tier: str = "full"                    # "full" | "short" | "basic"
    tier_info: dict = field(default_factory=dict)   # AnalysisTierInfo (web/src/api/types.ts)
    effective_config: ResearchConfig | None = None  # config the models used (None -> config)
    basic: BasicAnalysis | None = None
    gjr_holdout: dict[int, GjrComparison] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.effective_config is None:
            self.effective_config = self.config

    @property
    def is_synthetic(self) -> bool:
        return bool(self.data_meta.is_synthetic)

    @property
    def ticker(self) -> str:
        return self.data_meta.ticker

    @property
    def horizon(self) -> int:
        return self.config.horizon

    @property
    def last_session(self) -> pd.Timestamp:
        return self.prices.index[-1]

    @property
    def has_model(self) -> bool:
        """False for a basic analysis (no machine-learning model, no walk-forward)."""
        return self.tier != "basic"

    @property
    def tier_label(self) -> str:
        return TIER_LABELS.get(self.tier, self.tier)

    @property
    def forecast(self) -> WalkForwardResult:
        """Walk-forward result for the horizon selected in the configuration (KeyError if basic)."""
        return self.forecasts[self.config.horizon]

    @property
    def evaluation(self) -> EvaluationSummary:
        return self.evaluations[self.config.horizon]


def make_run_id(created: datetime, ticker: str, horizon: int, config_hash: str, synthetic: bool) -> str:
    stamp = created.strftime("%Y%m%dT%H%M%SZ")
    mode = "SYN" if synthetic else "MKT"
    return f"{stamp}-{ticker}-h{horizon}-{mode}-{config_hash[:8]}"


# ---------------------------------------------------------------------------------------
# Tier decision
# ---------------------------------------------------------------------------------------
def short_profile_config(config: ResearchConfig) -> ResearchConfig:
    """The short-history profile, derived deterministically from the user's configuration.

    ``model.min_train_size = min(user, 252)``, ``calibration_size = min(user, 126)``,
    ``min_calibration_size = min(user, 63)``, ``min_holdout_size = min(user, 63)``,
    ``n_dev_folds = min(user, 2)``, ``tune = False`` (too few development rows for honest tuning),
    ``features.warmup = 60`` and ``regime.min_train_size = min(user, 252)``. Everything else
    (model type, horizons, intervals, backtest, importance, seeds) is the user's.
    """
    m, r = config.model, config.regime
    return config.with_updates(
        features={"warmup": SHORT_PROFILE_WARMUP},
        model={
            "min_train_size": min(m.min_train_size, SHORT_PROFILE_MIN_TRAIN),
            "calibration_size": min(m.calibration_size, SHORT_PROFILE_CALIBRATION),
            "min_calibration_size": min(m.min_calibration_size, SHORT_PROFILE_MIN_CALIBRATION),
            "min_holdout_size": min(m.min_holdout_size, SHORT_PROFILE_MIN_HOLDOUT),
            "n_dev_folds": min(m.n_dev_folds, SHORT_PROFILE_DEV_FOLDS),
            "tune": False,
        },
        regime={"min_train_size": min(r.min_train_size, SHORT_PROFILE_REGIME_MIN_TRAIN)},
    )


def short_profile_feature_names(include_benchmark: bool = True) -> list[str]:
    """ML features of the short profile: every feature with a lookback of at most 60 sessions."""
    return features_within_lookback(SHORT_PROFILE_MAX_LOOKBACK, include_benchmark=include_benchmark)


def _walkforward_rows(cfg: ResearchConfig) -> int:
    return max(minimum_history_rows(h, cfg.model) for h in cfg.horizons)


def tier_requirements(config: ResearchConfig) -> dict[str, int]:
    """Usable daily sessions each tier needs with ``config`` (on clean data).

    * full: ``max(data.min_sessions, modelling start + walk-forward rows)`` with the modelling
      start ``max(features.warmup, 251)`` (drawdown_252 is complete from row 251);
    * short: ``60 + walk-forward rows of the short profile`` (558 with the defaults);
    * basic: ``BASIC_MIN_SESSIONS`` (63).
    """
    full_start = max(int(config.features.warmup), MIN_SESSIONS_FOR_COMPLETE_FEATURES - 1)
    short = short_profile_config(config)
    short_start = max(int(short.features.warmup), SHORT_PROFILE_MAX_LOOKBACK)
    return {
        "full": max(int(config.data.min_sessions), full_start + _walkforward_rows(config)),
        "short": short_start + _walkforward_rows(short),
        "basic": BASIC_MIN_SESSIONS,
    }


def volume_unusable(features: pd.DataFrame, warmup: int) -> bool:
    """True if a volume feature has no value at all after the warm-up (zero or missing volume).

    Only then is the volume group left out of the models; any finite value keeps it (the
    modelling start then waits for complete rows, exactly as before).
    """
    cols = [c for c in VOLUME_FEATURES if c in features.columns]
    if not cols:
        return False
    tail = features[cols].iloc[max(int(warmup), 0):]
    return bool(len(tail)) and bool(tail.isna().all(axis=0).any())


def _profile_fits(features: pd.DataFrame, columns: list[str], cfg: ResearchConfig, n: int,
                  min_sessions: int | None) -> tuple[bool, str | None]:
    """Whether the walk-forward of ``cfg`` can run on ``columns``; else the plain reason."""
    if min_sessions is not None and n < min_sessions:
        return False, None
    try:
        start = modelling_start(features.loc[:, columns], cfg.features.warmup)
    except InsufficientHistoryError as exc:
        return False, str(exc)
    if n - start < _walkforward_rows(cfg):
        return False, None
    return True, None


def plan_analysis(prices: pd.DataFrame, stock_features: pd.DataFrame, config: ResearchConfig) -> AnalysisPlan:
    """Decide the analysis tier from the clean prices and the stock's own features.

    ``stock_features`` is ``build_features(prices, None, include_benchmark=False)``; benchmark
    features never gate the modelling start, so the tier does not depend on the benchmark.
    """
    n = int(len(prices))
    first = prices.index[0].strftime("%Y-%m-%d") if n else ""
    req = tier_requirements(config)
    problems: dict[str, str] = {}

    drop_full = volume_unusable(stock_features, config.features.warmup)
    cols_full = [c for c in feature_names(include_benchmark=False) if not (drop_full and c in VOLUME_FEATURES)]
    ok, why = _profile_fits(stock_features, cols_full, config, n, config.data.min_sessions)
    if ok:
        allowed = tuple(c for c in feature_names(True) if not (drop_full and c in VOLUME_FEATURES))
        return AnalysisPlan("full", config, allowed, drop_full, req, n, first, problems)
    if why and n >= req["full"]:
        problems["full"] = why

    short = short_profile_config(config)
    drop_short = volume_unusable(stock_features, short.features.warmup)
    cols_short = [c for c in short_profile_feature_names(False) if not (drop_short and c in VOLUME_FEATURES)]
    ok, why = _profile_fits(stock_features, cols_short, short, n, None)
    if ok:
        allowed = tuple(c for c in short_profile_feature_names(True) if not (drop_short and c in VOLUME_FEATURES))
        return AnalysisPlan("short", short, allowed, drop_short, req, n, first, problems)
    if why and n >= req["short"]:
        problems["short"] = why
    return AnalysisPlan("basic", config, (), False, req, n, first, problems)


def _years(sessions: int) -> str:
    return trading_span(int(sessions))


def tier_explanation(plan: AnalysisPlan, ticker: str, missing: list[str] | None = None,
                     requested_start: str | None = None) -> str:
    """Plain-English explanation of the tier: why, and what is and is not included.

    For a short-history or basic analysis whose history starts at the chosen start date
    (``requested_start``; :func:`src.config.history_starts_at_start_date`) the sessions are said
    to be counted from that date, since the listing may have older data."""
    n, first, req = plan.sessions, plan.first_session, plan.requirements
    from_start = (plan.tier != "full" and requested_start is not None
                  and history_starts_at_start_date(first, requested_start))
    since = f"{first} (counted from the chosen start date; about {_years(n)})" if from_start else (
        f"{first} (about {_years(n)})")
    have = f"{ticker} has {n:,} usable daily sessions since {since}"
    if plan.tier == "full":
        text = (f"{have}, enough for the full research protocol: a machine-learning forecast tested "
                "walk-forward on data it had not seen, a forecast range, market regimes, feature "
                "importance and a backtest.")
    elif plan.tier == "short":
        if "full" in plan.data_problem:
            why = (f"{have}, but some inputs of the full analysis could not be computed from these data "
                   "(see the data notes), so this is a short-history analysis")
        else:
            why = (f"{have}; the full analysis needs about {req['full']:,} (about {_years(req['full'])}), "
                   "so this is a short-history analysis")
        text = (f"{why}: the same model and walk-forward testing with smaller training, calibration and "
                "test windows, no hyper-parameter tuning, and only inputs that need at most "
                f"{SHORT_PROFILE_MAX_LOOKBACK} sessions of history. It has fewer test points, so its results "
                "are less reliable.")
    else:
        if "short" in plan.data_problem:
            why = (f"{have}, but the model's inputs could not be computed from these data (see the data "
                   "notes), so no model could be tested honestly")
        else:
            why = (f"{have}. No machine-learning model could be tested honestly with {n:,} sessions; a "
                   f"tested model needs about {req['short']:,} (about {_years(req['short'])})")
        text = (f"{why}. This basic analysis shows recent volatility, simple estimates (EWMA and "
                f"historical volatility), the typical move they imply and how volatile {ticker} has been "
                "compared with its own short history. It has no model forecast, forecast range, market "
                "regimes, feature importance or backtest.")
    if plan.volume_dropped and plan.tier != "basic":
        text += " Volume data are missing, so volume-based inputs were left out."
    if missing:
        text += " Not included in this run: " + "; ".join(missing) + "."
    return text


def build_tier_info(plan: AnalysisPlan, ticker: str, missing: list[str] | None = None,
                    requested_start: str | None = None) -> dict:
    """``AnalysisTierInfo`` (web/src/api/types.ts) for ``plan``."""
    return {
        "tier": plan.tier,
        "label": TIER_LABELS[plan.tier],
        "sessions": int(plan.sessions),
        "first_session": plan.first_session,
        "explanation": tier_explanation(plan, ticker, missing, requested_start),
        "requirements": {k: int(v) for k, v in plan.requirements.items()},
    }


# ---------------------------------------------------------------------------------------
# Basic analysis
# ---------------------------------------------------------------------------------------
def _finite(value: object) -> float | None:
    try:
        v = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _percentile_below(value: float | None, history: pd.Series) -> float | None:
    """``100 * mean(history < value)`` (the glance's definition); None without data."""
    if value is None or len(history) == 0:
        return None
    return float(100.0 * np.mean(history.to_numpy(dtype=float) < value))


def compute_basic_analysis(prices: pd.DataFrame, returns: pd.Series, stock_features: pd.DataFrame,
                           config: ResearchConfig) -> BasicAnalysis:
    """Simple causal volatility estimates for a history too short for a tested model."""
    mcfg = config.model
    h = int(config.horizon)
    rv = {w: trailing_realized_vol(returns, w) for w in BASIC_VOL_WINDOWS}
    base = baseline_forecasts(returns, mcfg)
    close = prices["close"].astype(float)
    raw_close = prices["raw_close"].astype(float)
    last_close = float(raw_close.iloc[-1])

    realized = {w: _finite(rv[w].iloc[-1]) for w in BASIC_VOL_WINDOWS}
    hist_vol = _finite(base["hist"].iloc[-1])
    ewma_vol = _finite(base["ewma"].iloc[-1])
    latest_log = _finite(returns.iloc[-1]) if len(returns) >= 2 else None
    latest_ret = _finite(close.iloc[-1] / close.iloc[-2] - 1.0) if len(close) >= 2 else None
    typical = {hh: (ewma_vol * math.sqrt(hh / TRADING_DAYS) if ewma_vol is not None else None)
               for hh in sorted(set(SUPPORTED_HORIZONS) | {h})}
    move = typical[h]

    history = rv[20].dropna()
    history = history[np.isfinite(history.to_numpy())].rename(VOL_HISTORY_COLUMN)
    start = history.index[0] if len(history) else None
    if len(history):
        history_note = (f"Compared with only {len(history):,} readings of 20-day volatility since "
                        f"{start.strftime('%Y-%m-%d')} (about {_years(len(history))}), a short history: "
                        "'usual' here means usual for this short period only.")
    else:
        history_note = "There is not yet enough history to compare recent volatility with its own past."
    median = float(np.median(history.to_numpy())) if len(history) else None

    landscape_cols = [c for c in short_profile_feature_names(False) if c in stock_features.columns]
    first_rv60 = stock_features["rv_60"].first_valid_index() if "rv_60" in stock_features.columns else None
    landscape = (stock_features.loc[first_rv60:, landscape_cols] if first_rv60 is not None
                 else stock_features.iloc[0:0].loc[:, landscape_cols])

    estimates = pd.DataFrame(
        {"close": close, "raw_close": raw_close, "log_return": returns.astype(float),
         **{f"rv_{w}": rv[w].astype(float) for w in BASIC_VOL_WINDOWS},
         "hist_vol": base["hist"].astype(float), "ewma_vol": base["ewma"].astype(float)},
        index=prices.index,
    )
    notes = [
        "Simple estimates, not forecasts from a tested model: EWMA volatility (RiskMetrics, lambda "
        f"{mcfg.ewma_lambda:g}) and {mcfg.hist_vol_window}-day historical volatility at the last session. "
        "They describe the size of recent moves, not their direction.",
        history_note,
    ]
    return BasicAnalysis(
        horizon=h, n_sessions=int(len(prices)), first_session=prices.index[0], last_session=prices.index[-1],
        last_close=last_close, latest_return=latest_ret, latest_log_return=latest_log, realized_vol=realized,
        hist_vol=hist_vol, ewma_vol=ewma_vol, hist_vol_window=int(mcfg.hist_vol_window),
        ewma_lambda=float(mcfg.ewma_lambda), ewma_init_window=int(mcfg.ewma_init_window),
        typical_move_pct=move, typical_move_price=(last_close * move if move is not None else None),
        typical_moves=typical, vol_history=history, vol_history_start=start, vol_history_note=history_note,
        rv20_percentile=_percentile_below(realized[20], history),
        ewma_percentile=_percentile_below(ewma_vol, history), median_vol=median,
        features=landscape, estimates=estimates, notes=notes,
    )


# ---------------------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------------------
def run_research(
    config: ResearchConfig,
    provider: MarketDataProvider | None = None,
    cache: ParquetCache | None = None,
    refresh: bool = False,
    progress: ProgressFn | None = None,
    today: date | None = None,
) -> ResearchResult:
    """Run the research protocol for ``config`` and return a :class:`ResearchResult`.

    The analysis tier (full / short / basic) is decided from the clean history (module doc).
    Raises :class:`~src.data.errors.ResearchError` subclasses with user-readable messages for
    expected failures (invalid ticker, provider failure, fewer than 63 usable sessions, ...).
    """
    tracker = _Progress(progress)
    timings: dict[str, float] = {}
    warnings: list[str] = []
    notes: list[str] = []
    created = datetime.now(UTC).replace(microsecond=0)
    dcfg = config.data

    # ---- data -----------------------------------------------------------------------------
    tracker.start("data", f"Loading {dcfg.ticker} ({'synthetic demo data' if dcfg.mode == 'synthetic' else 'market data'})")
    t = time.perf_counter()
    provider = _resolve_provider(config, provider)
    prices, meta, quality = load_market_data(
        dcfg.ticker, dcfg.start, dcfg.end, provider, cache=cache, refresh=refresh,
        min_sessions=BASIC_MIN_SESSIONS, today=today,
    )
    check_instrument_type(meta)
    warnings += [f"Data quality ({meta.ticker}): {i.message}" for i in quality.issues if i.severity != "info"]
    notes += list(meta.notes)

    # ---- analysis tier (from the stock's own history; benchmark features never gate it) ----
    returns = log_returns(prices["close"]).rename("log_return")
    stock_features = build_features(prices, None, include_benchmark=False)
    plan = plan_analysis(prices, stock_features, config)
    eff = plan.effective_config
    logger.info("%s: %d sessions -> %s analysis (requirements %s)", meta.ticker, plan.sessions, plan.tier,
                plan.requirements)

    if plan.tier == "basic":
        return _finish_basic(config, plan, created, prices, meta, quality, returns, stock_features,
                             warnings, notes, timings, tracker, t)

    bench_prices, bench_meta, bench_quality, use_bench = _load_benchmark(
        config, provider, cache, refresh, today, meta, prices, warnings, notes)
    timings["data_s"] = time.perf_counter() - t

    # ---- features -------------------------------------------------------------------------
    tracker.start("features", "Building causal features and forward targets")
    t = time.perf_counter()
    asof = use_bench and benchmark_closes_later(meta, bench_meta)
    if asof:
        notes.append(f"{bench_meta.ticker} closes after {meta.ticker}'s exchange, so each {meta.ticker} session uses "
                     f"{bench_meta.ticker}'s previous close (the latest one known at {meta.ticker}'s close) for the "
                     "benchmark inputs.")
    features_all = build_features(prices, bench_prices if use_bench else None, include_benchmark=use_bench,
                                  benchmark_asof_before=asof)
    keep = [c for c in features_all.columns if c in plan.feature_names]
    if len(keep) != features_all.shape[1]:   # short profile or unusable volume only
        features_all = features_all.loc[:, keep]
    for problem in plan.data_problem.values():
        warnings.append(f"Full analysis not possible with these data: {problem}")
    if plan.volume_dropped:
        warnings.append(f"Volume data are missing for {meta.ticker}, so volume-based inputs were left out "
                        f"({', '.join(VOLUME_FEATURES)}).")
    start_pos = modelling_start(features_all, eff.features.warmup)   # benchmark columns never gate it
    features = features_all.iloc[start_pos:]
    if use_bench:
        dead = unusable_benchmark_features(features, int(eff.model.min_train_size))
        if dead:
            features = features.drop(columns=dead)
            warnings.append(
                f"The benchmark {bench_meta.ticker} does not trade on the same days as {meta.ticker} (for example "
                f"weekend sessions) or has no data for the start of its history, so these benchmark inputs could "
                f"not be computed and were left out: {', '.join(dead)}.")
            use_bench = any(c in features.columns for c in BENCHMARK_FEATURES)
    regime_features = build_regime_features(prices)
    baselines = baseline_forecasts(returns, eff.model).reindex(features.index)
    _check_history(len(features), eff)
    timings["features_s"] = time.perf_counter() - t

    # ---- forecasts + evaluation -----------------------------------------------------------
    forecasts: dict[int, WalkForwardResult] = {}
    evaluations: dict[int, EvaluationSummary] = {}
    gjr_holdout: dict[int, GjrComparison] = {}
    horizons = eff.horizons
    t = time.perf_counter()
    for k, h in enumerate(horizons):
        sub = tracker.sub("forecasts", k, len(horizons))
        sub(0.0, f"Walk-forward forecasts, {h}-session horizon")
        target = forward_realized_vol(returns, h).reindex(features.index)
        wf = run_walkforward(features, target, baselines, h, eff.model, progress=sub)
        forecasts[h] = wf
        evaluations[h] = evaluate_forecasts(wf, nominal=eff.model.interval_coverage)
        gjr_holdout[h] = compare_gjr(returns, wf.predictions, h, eff.model.max_train_size)
        if gjr_holdout[h].reason:
            warnings.append(f"GJR-GARCH comparison (h={h}) unavailable. {gjr_holdout[h].reason}")
        warnings += [f"Forecasts (h={h}): {w}" for w in wf.warnings]
        warnings += [f"Latest forecast (h={h}): {w}" for w in wf.latest.warnings]
    timings["forecasts_s"] = time.perf_counter() - t

    # ---- regimes --------------------------------------------------------------------------
    missing: list[str] = []
    tracker.start("regimes", "Fitting causal walk-forward regime model")
    t = time.perf_counter()
    regimes: RegimeResult | None
    if plan.tier == "full":
        regimes = run_regime_detection(regime_features, eff.regime)
        warnings += [f"Regimes: {w}" for w in regimes.warnings]
    else:
        regimes = _short_regimes(regime_features, eff, meta.ticker, notes, warnings, missing)
    timings["regimes_s"] = time.perf_counter() - t

    # ---- feature importance (audit on the final holdout) ----------------------------------
    tracker.start("importance", "Block permutation importance on the final holdout")
    t = time.perf_counter()
    importance: ImportanceResult | None
    try:
        importance = block_permutation_importance(forecasts[config.horizon], features, eff.importance)
        warnings += [f"Feature importance: {w}" for w in importance.warnings]
    except ValueError as exc:  # e.g. too few holdout rows for block permutation
        importance = None
        warnings.append(f"Feature importance not available: {exc}")
        missing.append("feature importance (the final test period is too short)")
    timings["importance_s"] = time.perf_counter() - t

    # ---- backtest (historical out-of-sample 20-session forecasts only) --------------------
    tracker.start("backtest", "Simulating volatility-targeting backtests")
    t = time.perf_counter()
    wf_bt = forecasts[BACKTEST_HORIZON]
    backtest: StrategyComparison | None
    if plan.tier == "full":
        backtest = run_strategy_comparison(
            prices, wf_bt.predictions["pred_ml"], wf_bt.predictions["pred_hist"], eff.backtest,
            holdout_start=wf_bt.holdout_start,
        )
    else:
        try:
            backtest = run_strategy_comparison(
                prices, wf_bt.predictions["pred_ml"], wf_bt.predictions["pred_hist"], eff.backtest,
                holdout_start=wf_bt.holdout_start,
            )
        except (InsufficientHistoryError, ValueError) as exc:
            backtest = None
            warnings.append(f"Backtest not available in this short-history analysis: {exc}")
            missing.append("the backtest (too few out-of-sample forecasts)")
    if backtest is not None:
        warnings += [f"Backtest: {w}" for w in backtest.warnings]
    timings["backtest_s"] = time.perf_counter() - t

    result = ResearchResult(
        run_id=make_run_id(created, meta.ticker, config.horizon, config.config_hash(), meta.is_synthetic),
        created_at=created.isoformat().replace("+00:00", "Z"),
        config=config,
        prices=prices,
        benchmark_prices=bench_prices,
        data_meta=meta,
        benchmark_meta=bench_meta,
        quality=quality,
        benchmark_quality=bench_quality,
        returns=returns,
        features=features,
        regime_features=regime_features,
        forecasts=forecasts,
        evaluations=evaluations,
        gjr_holdout=gjr_holdout,
        regimes=regimes,
        importance=importance,
        backtest=backtest,
        warnings=_dedupe(warnings),
        timings=timings,
        benchmark_features_used=use_bench,
        notes=_dedupe(notes),
        tier=plan.tier,
        tier_info=build_tier_info(plan, meta.ticker, missing if plan.tier != "full" else None,
                                  requested_start=meta.requested_start),
        effective_config=eff,
        basic=None,
    )
    return _finish(result, tracker)


def _finish_basic(config: ResearchConfig, plan: AnalysisPlan, created: datetime, prices: pd.DataFrame,
                  meta: DataMeta, quality: QualityReport, returns: pd.Series, stock_features: pd.DataFrame,
                  warnings: list[str], notes: list[str], timings: dict[str, float], tracker: "_Progress",
                  t_data: float) -> ResearchResult:
    """Basic analysis: simple causal estimates only (no model, no benchmark)."""
    bench = (config.data.benchmark or "").strip().upper() or None
    if bench is not None and config.features.include_benchmark_features and bench != meta.ticker:
        notes.append(f"The benchmark ({bench}) was not loaded: a basic analysis has no model that could use "
                     "benchmark inputs.")
    timings["data_s"] = time.perf_counter() - t_data
    tracker.start("features", "Computing simple volatility estimates (basic analysis)")
    t = time.perf_counter()
    basic = compute_basic_analysis(prices, returns, stock_features, config)
    regime_features = build_regime_features(prices)
    timings["features_s"] = time.perf_counter() - t
    for problem in plan.data_problem.values():
        warnings.append(f"Model inputs: {problem}")
    result = ResearchResult(
        run_id=make_run_id(created, meta.ticker, config.horizon, config.config_hash(), meta.is_synthetic),
        created_at=created.isoformat().replace("+00:00", "Z"),
        config=config,
        prices=prices,
        benchmark_prices=None,
        data_meta=meta,
        benchmark_meta=None,
        quality=quality,
        benchmark_quality=None,
        returns=returns,
        features=basic.features,
        regime_features=regime_features,
        forecasts={},
        evaluations={},
        regimes=None,
        importance=None,
        backtest=None,
        warnings=_dedupe(warnings),
        timings=timings,
        benchmark_features_used=False,
        notes=_dedupe(notes),
        tier="basic",
        tier_info=build_tier_info(plan, meta.ticker, requested_start=meta.requested_start),
        effective_config=config,
        basic=basic,
    )
    return _finish(result, tracker)


def _finish(result: ResearchResult, tracker: "_Progress") -> ResearchResult:
    """Manifest, total time, completion."""
    tracker.start("manifest", "Writing experiment manifest")
    t = time.perf_counter()
    from src.reporting.manifest import build_manifest  # local import: reporting depends on this module

    result.timings["manifest_s"] = 0.0
    result.manifest = build_manifest(result)
    result.timings["manifest_s"] = time.perf_counter() - t
    result.timings["total_s"] = sum(v for k, v in result.timings.items() if k.endswith("_s") and k != "total_s")
    tracker.done()
    logger.info("research run %s (%s) finished in %.1fs", result.run_id, result.tier, result.timings["total_s"])
    return result


def _short_regimes(regime_features: pd.DataFrame, eff: ResearchConfig, ticker: str, notes: list[str],
                   warnings: list[str], missing: list[str]) -> RegimeResult | None:
    """Regimes of a short-history analysis, only when enough complete regime-feature rows exist."""
    frame = regime_features.loc[:, list(REGIME_FEATURE_COLUMNS)].replace([np.inf, -np.inf], np.nan)
    have = int(frame.notna().all(axis=1).sum())
    need = int(eff.regime.min_train_size) + 1
    if have < need:
        total = need + MIN_SESSIONS_FOR_COMPLETE_FEATURES - 1
        notes.append(
            f"Market regimes are not included: the regime model needs {need} sessions with complete regime "
            f"inputs, and its 252-session drawdown input needs a year of history first (about {total:,} "
            f"sessions in total); {ticker} has {have:,} such sessions."
        )
        missing.append(f"market regimes (need about {total:,} sessions)")
        return None
    try:
        regimes = run_regime_detection(regime_features, eff.regime)
    except ResearchError as exc:
        notes.append(f"Market regimes are not included in this short-history analysis: {exc}")
        missing.append("market regimes (the regime model could not be fitted)")
        return None
    warnings += [f"Regimes: {w}" for w in regimes.warnings]
    return regimes


# ---------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------
def _resolve_provider(config: ResearchConfig, provider: MarketDataProvider | None) -> MarketDataProvider:
    """The provider must match the configured data mode -- never a silent substitution."""
    if provider is None:
        return get_provider(config.data.mode, config.data.synthetic_seed)
    wants_synthetic = config.data.mode == "synthetic"
    if bool(provider.is_synthetic) != wants_synthetic:
        raise ResearchError(
            f"The configured data mode is '{config.data.mode}' but the supplied provider "
            f"'{provider.name}' is {'synthetic' if provider.is_synthetic else 'a market-data provider'}. "
            "Data sources are never substituted automatically."
        )
    return provider


def _load_benchmark(config: ResearchConfig, provider: MarketDataProvider, cache: ParquetCache | None,
                    refresh: bool, today: date | None, meta: DataMeta, prices: pd.DataFrame,
                    warnings: list[str], notes: list[str]
                    ) -> tuple[pd.DataFrame | None, DataMeta | None, QualityReport | None, bool]:
    """Load the benchmark for the optional benchmark features.

    Returns ``(prices, meta, quality, use_benchmark_features)``. The benchmark is optional:
    if it cannot be loaded the run continues WITHOUT benchmark features and says so in the
    warnings (it is never replaced by another symbol).
    """
    dcfg = config.data
    bench = (dcfg.benchmark or "").strip().upper() or None
    if bench is None or not config.features.include_benchmark_features:
        notes.append("Benchmark features disabled in the configuration.")
        return None, None, None, False
    if bench == meta.ticker:
        notes.append(f"The benchmark ({bench}) is the analysed ticker itself, so benchmark features were "
                     "omitted (they would duplicate the ticker's own features).")
        return None, None, None, False
    try:
        b_prices, b_meta, b_quality = load_market_data(
            bench, dcfg.start, dcfg.end, provider, cache=cache, refresh=refresh,
            min_sessions=BENCHMARK_MIN_SESSIONS, today=today,
        )
    except ResearchError as exc:
        warnings.append(f"Benchmark {bench} could not be loaded ({exc}). The run continues WITHOUT "
                        "benchmark features.")
        return None, None, None, False
    issue = check_calendar_alignment(prices.index, b_prices.index, meta.ticker, bench)
    if issue is not None and issue.severity != "info":
        if benchmark_closes_later(meta, b_meta):
            # Another exchange (e.g. Riyadh, Tokyo, London): its own holidays and trading week differ
            # from the benchmark's by design, and the benchmark inputs use the benchmark's previous
            # close (see run_research), so these sessions are not missing stock data.
            notes.append(
                f"Calendar check: {meta.ticker} trades on a different exchange calendar from {bench} "
                f"({int(issue.count):,} {bench} session(s) between {meta.ticker}'s first and last sessions have no "
                f"{meta.ticker} session, for example its own holidays or trading week). Its benchmark inputs use "
                f"{bench}'s previous close, so they do not depend on matching dates.")
        else:
            warnings.append(f"Calendar check: {issue.message}")
    warnings += [f"Data quality ({bench}): {i.message}" for i in b_quality.issues if i.severity != "info"]
    return b_prices, b_meta, b_quality, True


#: Yahoo Finance instrument types that are not stocks or ETFs: they trade on other calendars
#: (crypto 365 days a year) or are not securities, so the 252-session annualisation and the
#: "trading days" wording would be wrong. Mutual funds stay allowed (daily NAV on trading days).
UNSUPPORTED_INSTRUMENT_TYPES: frozenset[str] = frozenset({"CRYPTOCURRENCY", "CURRENCY", "FUTURE", "INDEX", "OPTION"})
_INSTRUMENT_WORDS: dict[str, str] = {"CRYPTOCURRENCY": "a cryptocurrency", "CURRENCY": "a currency pair",
                                     "FUTURE": "a futures contract", "INDEX": "an index", "OPTION": "an option"}


def check_instrument_type(meta: DataMeta) -> None:
    """Raise :class:`InvalidTickerError` for an instrument the terminal cannot analyse honestly.

    The search offers only stocks and ETFs, but any symbol can be typed; the provider's
    instrument type (``DataMeta.instrument_type``) then decides. Unknown types pass.
    """
    kind = str(meta.instrument_type or "").strip().upper()
    if kind in UNSUPPORTED_INSTRUMENT_TYPES:
        raise InvalidTickerError(
            f"{meta.ticker} is {_INSTRUMENT_WORDS[kind]} on Yahoo Finance ({kind}); VolatilityLab analyses stocks and "
            "ETFs (252 trading days a year), so it cannot be analysed here. Nothing was substituted.")


def _close_utc(meta: DataMeta | None, day: date) -> pd.Timestamp | None:
    """The regular-session close of ``meta``'s exchange on calendar date ``day``, in UTC (None if unknown)."""
    if meta is None or not meta.exchange_timezone or not meta.trading_period_end:
        return None
    try:
        end = pd.Timestamp(meta.trading_period_end).tz_convert(meta.exchange_timezone)
        local = pd.Timestamp.combine(day, end.time()).tz_localize(meta.exchange_timezone)
        return local.tz_convert("UTC")
    except (TypeError, ValueError, OverflowError):
        return None


def benchmark_closes_later(stock: DataMeta | None, bench: DataMeta | None) -> bool:
    """True if, on the same calendar date, the stock's exchange closes before the benchmark's.

    Uses the provider's exchange time zones and regular-session end times (``DataMeta``); both
    must be known and the zones must differ (same zone, synthetic data or missing metadata:
    False, i.e. the same-date alignment). Then the benchmark's same-date close is not yet known
    at the stock's close, so the features use the benchmark's previous close
    (:func:`src.features.engineering.align_benchmark_close`).
    """
    if stock is None or bench is None or stock.is_synthetic or bench.is_synthetic:
        return False
    if not stock.exchange_timezone or stock.exchange_timezone == bench.exchange_timezone:
        return False
    try:   # compare both closes on one calendar date: the stock's current session (same DST state)
        ref = pd.Timestamp(stock.trading_period_end).tz_convert(stock.exchange_timezone).date()
    except (TypeError, ValueError):
        return False
    s, b = _close_utc(stock, ref), _close_utc(bench, ref)
    return s is not None and b is not None and s < b


def unusable_benchmark_features(features: pd.DataFrame, min_train_rows: int) -> list[str]:
    """Benchmark columns of the modelling frame that a model cannot use.

    A column is unusable if it has fewer than two distinct values (all missing, e.g. a benchmark
    that does not trade on the stock's days, such as Sunday sessions, blanks every 20- and
    60-session window) or no value at all in the first ``min_train_rows`` rows, which every
    training window contains (a benchmark history that starts later). Gradient boosting cannot
    fit on a column that is entirely missing in its training rows.
    """
    head = features.iloc[:max(int(min_train_rows), 1)]
    out = []
    for c in BENCHMARK_FEATURES:
        if c not in features.columns:
            continue
        col = features[c]
        if col.dropna().nunique() < 2 or not head[c].notna().any():
            out.append(c)
    return out


def _check_history(n_rows: int, config: ResearchConfig) -> None:
    """Fail early, with the full explanation, if the walk-forward cannot run."""
    for h in config.horizons:
        need = minimum_history_rows(h, config.model)
        if n_rows < need:
            raise InsufficientHistoryError(
                f"Not enough history for the {h}-session walk-forward protocol: {n_rows} modelling "
                f"sessions are available after the {config.features.warmup}-session feature warm-up, "
                f"but at least {need} are required (minimum training {config.model.min_train_size}, "
                f"two purge gaps of {h - 1}, minimum calibration {config.model.min_calibration_size}, "
                f"plus development and holdout evaluation rows). Choose an earlier start date; newly "
                "listed securities may not have enough history yet."
            )


def _dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


class _Progress:
    """Maps per-stage progress onto one 0..1 bar."""

    def __init__(self, fn: ProgressFn | None) -> None:
        self.fn = fn
        self.offsets: dict[str, float] = {}
        acc = 0.0
        for stage, w in _STAGE_WEIGHTS.items():
            self.offsets[stage] = acc
            acc += w

    def _emit(self, frac: float, msg: str) -> None:
        if self.fn is not None:
            self.fn(min(max(frac, 0.0), 1.0), msg)

    def start(self, stage: str, msg: str) -> None:
        self._emit(self.offsets[stage], msg)

    def sub(self, stage: str, k: int, n: int) -> ProgressFn:
        width = _STAGE_WEIGHTS[stage] / max(n, 1)
        base = self.offsets[stage] + k * width

        def inner(frac: float, msg: str) -> None:
            self._emit(base + width * min(max(frac, 0.0), 1.0), msg)

        return inner

    def done(self) -> None:
        self._emit(1.0, "Research run complete")
