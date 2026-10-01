"""Causal feature engineering for the volatility-forecasting and regime models.

Information set
---------------
Every value stored on row ``t`` is a function of the open/high/low/close/volume of sessions
``<= t`` only (and of the benchmark close on the stock's sessions ``<= t``), so it is
computable at the close of session ``t``, before the forecast for ``t+1 .. t+h`` is made.
This is enforced by construction:

* windows are trailing (``rolling(window, min_periods=window)``, i.e. rows ``t-window+1 .. t``)
  and are never centred;
* only non-negative (backward-looking) shifts are used; the single forward shift of the
  code base lives in :mod:`src.features.targets`;
* nothing is filled backwards, and the benchmark is aligned to the stock's sessions by
  ``reindex`` with no filling at all, so a missing benchmark session stays NaN (when the stock's
  exchange closes before the benchmark's, each session instead takes the benchmark close dated
  strictly before it, the latest one known at the stock's close; see
  :func:`align_benchmark_close`);
* there is no full-sample or expanding normalisation (no z-scoring with statistics of the
  whole history); the only normalisation, in ``volume_z_20``, uses the trailing 20 sessions;
* ``+inf``/``-inf`` (e.g. the log of a zero volume average) are replaced by NaN.

Learned preprocessing (imputation, scaling) is not done here; it lives inside the model
pipelines and is fitted on training rows only.

Notation
--------
``C, O, H, L, V`` are the adjusted close/open/high/low and the volume of the stock;
``B`` is the benchmark's adjusted close on the stock's sessions; ``r_t = ln(C_t / C_{t-1})``
and ``rb_t = ln(B_t / B_{t-1})``. Volatilities are decimals annualised with 252 sessions.

``FeatureSpec.lookback`` counts the observations of the underlying input series that must
be available, ending at session ``t``: daily returns for return-based features (so
``rv_20`` needs 20 returns = 21 closes) and OHLCV rows for price/volume-level features (so
``dist_ma_20`` needs 20 closes). ``ewma_vol`` needs 20 returns to initialise but then has
unbounded, exponentially decaying memory.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import TRADING_DAYS
from src.data.errors import InsufficientHistoryError
from src.features.targets import log_returns
from src.features.volatility import ewma_volatility, trailing_realized_vol

logger = logging.getLogger(__name__)

#: EWMA decay used by the ``ewma_vol`` feature (RiskMetrics daily value, the ModelConfig default).
EWMA_LAMBDA: float = 0.94
#: Number of returns averaged to initialise the EWMA variance (the ModelConfig default).
EWMA_INIT_WINDOW: int = 20
#: Rolling-correlation window and the minimum number of complete (stock, benchmark) pairs.
CORR_WINDOW: int = 60
CORR_MIN_PERIODS: int = 48
#: Largest floating-point overshoot of |correlation| above 1 that is clipped; beyond it -> NaN.
CORR_OVERSHOOT_TOL: float = 1e-6
#: Sessions (price rows) needed before every non-benchmark feature can be complete on clean
#: data: the longest window is drawdown_252 (closes t-251..t), first complete on row 251.
MIN_SESSIONS_FOR_COMPLETE_FEATURES: int = 252
#: Columns a price frame must contain.
REQUIRED_PRICE_COLUMNS: tuple[str, ...] = ("open", "high", "low", "close", "volume")
#: Display order of feature groups.
GROUP_ORDER: tuple[str, ...] = (
    "returns", "momentum", "volatility", "range", "trend", "volume", "drawdown", "benchmark",
)


@dataclass(frozen=True)
class FeatureSpec:
    """Human-readable definition of one feature column.

    Attributes:
        name: column name produced by :func:`build_features` / :func:`build_regime_features`.
        group: one of :data:`GROUP_ORDER`.
        formula: plain-text formula in the notation of the module docstring.
        lookback: observations of the underlying input (returns or OHLCV rows) required,
            ending at session ``t``.
        description: one plain-language sentence shown to users.
    """

    name: str
    group: str
    formula: str
    lookback: int
    description: str


_HALF_LIFE = math.log(0.5) / math.log(EWMA_LAMBDA)  # ~11.2 sessions for lambda = 0.94


def _rv_spec(k: int, extra: str = "") -> FeatureSpec:
    return FeatureSpec(
        f"rv_{k}", "volatility",
        f"sqrt((252/{k}) * sum_{{i=0..{k - 1}}} r_{{t-i}}^2)",
        k,
        f"Annualised root-mean-square of the last {k} daily log returns (no mean subtracted), "
        f"a trailing estimate of recent volatility{extra}.",
    )


def _mom_spec(k: int) -> FeatureSpec:
    return FeatureSpec(
        f"mom_{k}", "momentum",
        f"ln(C_t / C_{{t-{k}}}) = sum_{{i=0..{k - 1}}} r_{{t-i}}",
        k,
        f"Log change of the adjusted close over the last {k} sessions (signed momentum: "
        f"positive when the price rose).",
    )


def _dist_ma_spec(k: int) -> FeatureSpec:
    return FeatureSpec(
        f"dist_ma_{k}", "trend",
        f"C_t / SMA_{k}(C)_t - 1, where SMA_{k}(C)_t = (1/{k}) * sum_{{i=0..{k - 1}}} C_{{t-i}}",
        k,
        f"Relative distance of the close from its {k}-session simple moving average "
        f"(0.05 means 5% above the average, -0.05 means 5% below).",
    )


def _drawdown_spec(k: int, span: str) -> FeatureSpec:
    return FeatureSpec(
        f"drawdown_{k}", "drawdown",
        f"C_t / max(C_{{t-{k - 1}}}, ..., C_t) - 1",
        k,
        f"How far the close is below its highest close of the last {k} sessions ({span}); "
        f"0 at a new {k}-session high and -0.10 when 10% below it.",
    )


_SPEC_LIST: list[FeatureSpec] = [
    FeatureSpec(
        "ret_1d", "returns", "r_t = ln(C_t / C_{t-1})", 1,
        "The day's log return of the adjusted close (close of session t versus close of t-1).",
    ),
    FeatureSpec(
        "ret_1d_lag1", "returns", "r_{t-1} = ln(C_{t-1} / C_{t-2})", 2,
        "The daily log return one session earlier (session t-1 versus t-2).",
    ),
    FeatureSpec(
        "ret_1d_lag2", "returns", "r_{t-2} = ln(C_{t-2} / C_{t-3})", 3,
        "The daily log return two sessions earlier (session t-2 versus t-3).",
    ),
    _mom_spec(5),
    _mom_spec(10),
    _mom_spec(20),
    _mom_spec(60),
    _rv_spec(5),
    _rv_spec(10),
    _rv_spec(20, "; it equals the historical-volatility baseline forecast at the baseline's "
                 "default 20-session window"),
    _rv_spec(60),
    FeatureSpec(
        "rv_ratio_5_60", "volatility", "ln(rv_5_t / rv_60_t)", 60,
        "Log ratio of 5-session to 60-session realised volatility: positive when the last week "
        "was more volatile than the last three months, negative when it was calmer.",
    ),
    FeatureSpec(
        "ewma_vol", "volatility",
        "sqrt(252 * s2_t), s2_t = 0.94 * s2_{t-1} + 0.06 * r_t^2; s2 starts as the mean of the "
        "first 20 squared returns",
        EWMA_INIT_WINDOW,
        f"Exponentially weighted (RiskMetrics, lambda = 0.94) annualised volatility that gives "
        f"the most weight to recent returns (weight half-life about {_HALF_LIFE:.0f} sessions); "
        f"it is computed exactly like the EWMA baseline forecast at its default settings.",
    ),
    FeatureSpec(
        "downside_vol_20", "volatility",
        "sqrt((252/20) * sum_{i=0..19} min(r_{t-i}, 0)^2)", 20,
        "Annualised root-mean-square of the last 20 daily log returns with gains counted as "
        "zero, i.e. volatility coming from down days only.",
    ),
    FeatureSpec(
        "hl_range_1d", "range", "ln(H_t / L_t)", 1,
        "Width of the latest session's high-low trading range, as a log ratio.",
    ),
    FeatureSpec(
        "parkinson_vol_20", "range",
        "sqrt(252 / (4 * ln(2) * 20) * sum_{i=0..19} ln(H_{t-i} / L_{t-i})^2)", 20,
        "Parkinson range-based estimate of annualised volatility from the last 20 daily "
        "high-low ranges; it ignores overnight gaps and assumes continuous trading without drift.",
    ),
    FeatureSpec(
        "gap_abs_1d", "range", "abs(ln(O_t / C_{t-1}))", 2,
        "Absolute size of the overnight gap between the previous close and the latest open, "
        "in log terms.",
    ),
    _dist_ma_spec(20),
    _dist_ma_spec(50),
    _dist_ma_spec(200),
    FeatureSpec(
        "ma_slope_20", "trend", "ln(SMA_20(C)_t / SMA_20(C)_{t-5})", 25,
        "Log change of the 20-session moving average over the last 5 sessions: the direction "
        "and steepness of the short-term trend.",
    ),
    FeatureSpec(
        "ma_slope_50", "trend", "ln(SMA_50(C)_t / SMA_50(C)_{t-10})", 60,
        "Log change of the 50-session moving average over the last 10 sessions: the direction "
        "and steepness of the medium-term trend.",
    ),
    FeatureSpec(
        "efficiency_60", "trend",
        "abs(sum_{i=0..59} r_{t-i}) / sum_{i=0..59} abs(r_{t-i})", 60,
        "Kaufman efficiency ratio over 60 sessions: the net log price move divided by the sum "
        "of absolute daily moves, from 0 (choppy, no net direction) to 1 (a perfectly steady "
        "move in one direction).",
    ),
    FeatureSpec(
        "volume_ratio_5_60", "volume",
        "ln(mean(V_{t-4}, ..., V_t) / mean(V_{t-59}, ..., V_t))", 60,
        "Log ratio of average volume over the last 5 sessions to average volume over the last "
        "60 (which include those 5): positive when trading activity has recently picked up.",
    ),
    FeatureSpec(
        "volume_z_20", "volume",
        "(x_t - mean(x_{t-19}, ..., x_t)) / std(x_{t-19}, ..., x_t), x = ln(1 + V), sample std "
        "(ddof = 1); NaN if the 20 volumes are identical",
        20,
        "How unusual the latest volume is: the z-score of ln(1 + volume) against the last 20 "
        "sessions including the latest one (ln(1 + V) keeps zero-volume days finite).",
    ),
    _drawdown_spec(60, "about three months"),
    _drawdown_spec(252, "about one trading year"),
    FeatureSpec(
        "bench_mom_20", "benchmark", "ln(B_t / B_{t-20})", 20,
        "Log change of the benchmark's adjusted close over the stock's last 20 sessions "
        "(recent momentum of the benchmark).",
    ),
    FeatureSpec(
        "bench_rv_20", "benchmark",
        "sqrt((252/20) * sum_{i=0..19} rb_{t-i}^2), rb_t = ln(B_t / B_{t-1})", 20,
        "Annualised root-mean-square of the benchmark's last 20 daily log returns, measured on "
        "the stock's sessions (recent volatility of the benchmark).",
    ),
    FeatureSpec(
        "corr_bench_60", "benchmark",
        "Pearson corr of (r_{t-i}, rb_{t-i}), i = 0..59, over pairs where both returns exist; "
        "NaN if fewer than 48 pairs or if either return series is constant in the window",
        CORR_WINDOW,
        "Correlation between the stock's and the benchmark's daily log returns over the last 60 "
        "sessions (requires at least 48 sessions with both returns available).",
    ),
]

#: Every column produced by :func:`build_features` (benchmark features last), in display order.
FEATURE_SPECS: dict[str, FeatureSpec] = {spec.name: spec for spec in _SPEC_LIST}

#: Features used only by the regime model (not part of the ML feature set).
REGIME_ONLY_SPECS: dict[str, FeatureSpec] = {
    "log_rv_20": FeatureSpec(
        "log_rv_20", "volatility", "ln(rv_20_t)", 20,
        "Natural log of the 20-session realised volatility; the regime model uses the log "
        "because it is much less right-skewed than volatility itself, which suits a Gaussian "
        "mixture.",
    ),
}

#: Specs of every column produced by this module (ML features plus regime-only features).
ALL_FEATURE_SPECS: dict[str, FeatureSpec] = {**FEATURE_SPECS, **REGIME_ONLY_SPECS}

FEATURE_GROUPS: dict[str, list[str]] = {
    group: [name for name, spec in FEATURE_SPECS.items() if spec.group == group]
    for group in GROUP_ORDER
    if any(spec.group == group for spec in FEATURE_SPECS.values())
}
BENCHMARK_FEATURES: list[str] = list(FEATURE_GROUPS["benchmark"])
REGIME_FEATURES: list[str] = ["log_rv_20", "mom_20", "mom_60", "efficiency_60", "drawdown_252"]


def feature_names(include_benchmark: bool = True) -> list[str]:
    """ML feature column names in display order, optionally without benchmark features."""
    return [n for n in FEATURE_SPECS if include_benchmark or n not in BENCHMARK_FEATURES]


def features_within_lookback(max_lookback: int, include_benchmark: bool = True) -> list[str]:
    """ML feature names (display order) whose :attr:`FeatureSpec.lookback` is ``<= max_lookback``.

    Used by the short-history analysis profile (``max_lookback = 60`` drops ``dist_ma_200`` and
    ``drawdown_252``). Selecting columns never changes how any feature is computed.
    """
    if max_lookback < 1:
        raise ValueError("max_lookback must be >= 1")
    return [n for n in feature_names(include_benchmark) if FEATURE_SPECS[n].lookback <= max_lookback]


def get_feature_spec(name: str) -> FeatureSpec:
    """Spec of any column produced by this module (ML or regime-only). Raises ``KeyError``."""
    return ALL_FEATURE_SPECS[name]


# ------------------------------------------------------------------------------------------
# Small causal primitives. Each returns a Series aligned to its input; row t uses rows <= t.
# ------------------------------------------------------------------------------------------

def _log(x: pd.Series) -> pd.Series:
    """Natural log with log(0) = -inf and log(<0) = NaN silenced (infs are removed later)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(x)


def simple_moving_average(x: pd.Series, window: int) -> pd.Series:
    """``SMA_k(x)_t = (1/k) * sum_{i=0..k-1} x_{t-i}``; NaN unless all ``k`` values exist."""
    return x.rolling(window, min_periods=window).mean()


def log_change(x: pd.Series, lag: int) -> pd.Series:
    """``ln(x_t / x_{t-lag})`` for ``lag >= 1`` (a backward-looking difference)."""
    if lag < 1:
        raise ValueError("lag must be >= 1")
    return log_ratio(x, x.shift(lag))


def log_ratio(num: pd.Series, den: pd.Series) -> pd.Series:
    """Row-wise ``ln(num_t / den_t)`` (same session, no shift); zero/negative -> -inf/NaN."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return _log(num / den)


def rolling_drawdown(close: pd.Series, window: int) -> pd.Series:
    """``C_t / max(C_{t-window+1}, ..., C_t) - 1``; always ``<= 0``; NaN until ``window`` closes."""
    peak = close.rolling(window, min_periods=window).max()
    return close / peak - 1.0


def efficiency_ratio(returns: pd.Series, window: int) -> pd.Series:
    """Kaufman efficiency ratio ``abs(sum r) / sum abs(r)`` over the trailing ``window`` returns.

    Lies in ``[0, 1]`` (clipped at 1 to remove floating-point overshoot); NaN when the window
    is incomplete or all returns are zero (0/0).
    """
    net = returns.rolling(window, min_periods=window).sum().abs()
    path = returns.abs().rolling(window, min_periods=window).sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = net / path
    return ratio.clip(upper=1.0)


def downside_volatility(returns: pd.Series, window: int, trading_days: int = TRADING_DAYS) -> pd.Series:
    """``sqrt((trading_days/window) * sum_{i=0..window-1} min(r_{t-i}, 0)^2)`` (NaN kept as NaN)."""
    losses = returns.clip(upper=0.0)
    return trailing_realized_vol(losses, window, trading_days)


def parkinson_volatility(high: pd.Series, low: pd.Series, window: int,
                         trading_days: int = TRADING_DAYS) -> pd.Series:
    """Parkinson (1980) range volatility, annualised.

    ``sqrt(trading_days / (4 * ln(2) * window) * sum_{i=0..window-1} ln(H_{t-i} / L_{t-i})^2)``.
    """
    hl_sq = log_ratio(high, low) ** 2
    total = hl_sq.rolling(window, min_periods=window).sum()
    return np.sqrt(total * (trading_days / (4.0 * math.log(2.0) * window)))


def rolling_is_constant(x: pd.Series, window: int, min_periods: int) -> pd.Series:
    """True where the non-NaN values of the trailing window are all identical (exact test).

    Uses ``rolling max == rolling min``, which pandas computes exactly. The online rolling
    variance cannot be used for this: after large values have passed through the window it can
    leave a residual of about 1e-16 on a window of identical values, which would turn an
    undefined z-score or correlation into a spurious 0. Windows with fewer than
    ``min_periods`` values give False.
    """
    roll = x.rolling(window, min_periods=min_periods)
    return roll.max() == roll.min()


def volume_zscore(volume: pd.Series, window: int) -> pd.Series:
    """Trailing z-score of ``x = ln(1 + V)``: ``(x_t - mean_w(x)_t) / std_w(x)_t`` (ddof = 1).

    The window includes session ``t``. ``ln(1 + V)`` is finite for zero volume. A window with
    constant volume has zero dispersion, so the z-score is undefined and NaN (never +/-inf or
    a spurious 0).
    """
    x = np.log1p(volume.astype("float64"))
    mean = x.rolling(window, min_periods=window).mean()
    std = x.rolling(window, min_periods=window).std(ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (x - mean) / std
    return z.where((std > 0.0) & ~rolling_is_constant(x, window, window))


def rolling_correlation(a: pd.Series, b: pd.Series, window: int = CORR_WINDOW,
                        min_periods: int = CORR_MIN_PERIODS) -> pd.Series:
    """Trailing Pearson correlation over pairs where both series are non-NaN.

    Requires at least ``min_periods`` complete pairs among the last ``window`` rows.

    The correlation is undefined, and therefore NaN, when either series is constant over the
    window's complete pairs. This is detected exactly (see :func:`rolling_is_constant`) because
    pandas may instead return ``+/-inf`` (rounding in the covariance divided by an exact zero)
    or ``0`` (a residual variance left by earlier large values). Values beyond
    ``1 + CORR_OVERSHOOT_TOL`` in magnitude indicate numerical breakdown and are also NaN; only
    the remaining floating-point overshoot is clipped to ``[-1, 1]``. (Clipping first would
    turn an undefined correlation into a "perfect" +/-1.)
    """
    corr = a.rolling(window, min_periods=min_periods).corr(b)
    pair = a.notna() & b.notna()
    degenerate = (rolling_is_constant(a.where(pair), window, min_periods)
                  | rolling_is_constant(b.where(pair), window, min_periods))
    corr = corr.where(np.isfinite(corr) & ~degenerate)
    corr = corr.where(corr.abs() <= 1.0 + CORR_OVERSHOOT_TOL)
    return corr.clip(lower=-1.0, upper=1.0)


def align_benchmark_close(benchmark: pd.DataFrame, index: pd.DatetimeIndex,
                          asof_before: bool = False) -> pd.Series:
    """Benchmark adjusted close on the stock's sessions.

    Default (same-date alignment, used when the benchmark closes no later than the stock, e.g. a
    US listing against SPY): ``reindex`` with NO filling. Sessions where the benchmark has no row
    are NaN; benchmark rows on dates the stock did not trade are dropped. Returns computed from
    the aligned close therefore span exactly the same intervals as the stock's returns.

    ``asof_before=True`` (used when the stock's exchange closes BEFORE the benchmark's on the same
    calendar date, e.g. Tokyo or London against SPY): each stock session ``D`` gets the latest
    benchmark close dated strictly before ``D``, the last benchmark value known at the stock's
    close. The same-date close would come from later in the day and leak information into a
    forecast made at the stock's close. A session before the benchmark's first close is NaN.
    Nothing is invented: every value is a real benchmark close, used as of a later moment.
    """
    if "close" not in benchmark.columns:
        raise ValueError("benchmark frame must contain a 'close' column")
    if not isinstance(benchmark.index, pd.DatetimeIndex):
        raise ValueError("benchmark index must be a DatetimeIndex")
    if not benchmark.index.is_unique:
        raise ValueError("benchmark index contains duplicate dates; clean it before building features")
    if str(benchmark.index.tz) != str(index.tz):
        # Exact-date alignment is only meaningful when both indexes use the same clock
        # (the contract: tz-naive session dates normalised to midnight).
        raise ValueError(
            f"stock and benchmark indexes must share the same tz (both tz-naive per the data "
            f"contract); got stock tz={index.tz}, benchmark tz={benchmark.index.tz}"
        )
    if asof_before:
        b = benchmark["close"].astype("float64").sort_index()
        values = b.to_numpy()
        out = np.full(len(index), np.nan)
        if len(values):
            pos = b.index.searchsorted(index, side="left") - 1   # last benchmark date strictly before D
            ok = pos >= 0
            out[ok] = values[pos[ok]]
        return pd.Series(out, index=index, dtype="float64", name="bench_close")
    aligned = benchmark["close"].astype("float64").reindex(index)
    n_missing = int(aligned.isna().sum())
    if len(index) and n_missing == len(index):
        logger.warning("benchmark shares no session date with the stock; every benchmark feature "
                       "will be NaN (check that both indexes are normalised session dates)")
    elif n_missing:
        logger.info("benchmark close missing on %d of %d stock sessions; left as NaN (no filling)",
                    n_missing, len(index))
    return aligned.rename("bench_close")


def _validate_prices(prices: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED_PRICE_COLUMNS if c not in prices.columns]
    if missing:
        raise ValueError(f"price frame is missing required columns: {missing}")
    if not isinstance(prices.index, pd.DatetimeIndex):
        raise ValueError("price frame index must be a DatetimeIndex")
    if not prices.index.is_unique:
        raise ValueError("price frame index contains duplicate dates")
    if not prices.index.is_monotonic_increasing:
        # Trailing windows are only causal on a chronologically sorted frame.
        raise ValueError("price frame index must be sorted in increasing date order")


def _finalise(columns: dict[str, pd.Series], order: list[str], index: pd.DatetimeIndex) -> pd.DataFrame:
    frame = pd.DataFrame({name: columns[name] for name in order}, index=index).astype("float64")
    frame = frame.mask(np.isinf(frame))
    frame.columns.name = None
    return frame


def _stock_features(prices: pd.DataFrame) -> dict[str, pd.Series]:
    """All non-benchmark ML features plus ``log_rv_20`` (row t uses sessions <= t only)."""
    close = prices["close"].astype("float64")
    open_ = prices["open"].astype("float64")
    high = prices["high"].astype("float64")
    low = prices["low"].astype("float64")
    volume = prices["volume"].astype("float64")
    r = log_returns(close)

    out: dict[str, pd.Series] = {
        "ret_1d": r,
        "ret_1d_lag1": r.shift(1),
        "ret_1d_lag2": r.shift(2),
    }
    for k in (5, 10, 20, 60):
        out[f"mom_{k}"] = log_change(close, k)
    for k in (5, 10, 20, 60):
        out[f"rv_{k}"] = trailing_realized_vol(r, k)
    out["rv_ratio_5_60"] = log_ratio(out["rv_5"], out["rv_60"])
    out["ewma_vol"] = ewma_volatility(r, lam=EWMA_LAMBDA, init_window=EWMA_INIT_WINDOW)
    out["downside_vol_20"] = downside_volatility(r, 20)
    out["hl_range_1d"] = log_ratio(high, low)
    out["parkinson_vol_20"] = parkinson_volatility(high, low, 20)
    out["gap_abs_1d"] = log_ratio(open_, close.shift(1)).abs()
    sma = {k: simple_moving_average(close, k) for k in (20, 50, 200)}
    for k in (20, 50, 200):
        out[f"dist_ma_{k}"] = close / sma[k] - 1.0
    out["ma_slope_20"] = log_change(sma[20], 5)
    out["ma_slope_50"] = log_change(sma[50], 10)
    out["efficiency_60"] = efficiency_ratio(r, 60)
    vol_mean_5 = simple_moving_average(volume, 5)
    vol_mean_60 = simple_moving_average(volume, 60)
    out["volume_ratio_5_60"] = log_ratio(vol_mean_5, vol_mean_60)
    out["volume_z_20"] = volume_zscore(volume, 20)
    out["drawdown_60"] = rolling_drawdown(close, 60)
    out["drawdown_252"] = rolling_drawdown(close, 252)
    out["log_rv_20"] = _log(out["rv_20"])
    return out


def _benchmark_features(stock_returns: pd.Series, bench_close: pd.Series) -> dict[str, pd.Series]:
    """Benchmark features from the benchmark close already aligned to the stock's sessions."""
    rb = log_returns(bench_close)
    return {
        "bench_mom_20": log_change(bench_close, 20),
        "bench_rv_20": trailing_realized_vol(rb, 20),
        "corr_bench_60": rolling_correlation(stock_returns, rb, CORR_WINDOW, CORR_MIN_PERIODS),
    }


def build_features(prices: pd.DataFrame, benchmark: pd.DataFrame | None = None,
                   include_benchmark: bool = True, benchmark_asof_before: bool = False) -> pd.DataFrame:
    """Build the ML feature table (see :data:`FEATURE_SPECS` for every formula).

    Args:
        prices: standard price frame (adjusted ``open, high, low, close`` and ``volume``),
            sorted, unique DatetimeIndex.
        benchmark: optional benchmark price frame (needs ``close``). It is aligned to
            ``prices.index`` by ``reindex`` without filling, or as of the previous benchmark
            close when ``benchmark_asof_before`` (see :func:`align_benchmark_close`).
        include_benchmark: add :data:`BENCHMARK_FEATURES` when a benchmark is supplied.
        benchmark_asof_before: the stock's exchange closes before the benchmark's, so each
            session uses the latest benchmark close strictly before its date.

    Returns:
        float64 frame with ``index == prices.index`` and columns in :data:`FEATURE_SPECS`
        order (benchmark columns only if ``benchmark is not None and include_benchmark``).
        Row ``t`` depends on sessions ``<= t`` only; incomplete windows are NaN; +/-inf -> NaN.
    """
    _validate_prices(prices)
    columns = _stock_features(prices)
    order = feature_names(include_benchmark=False)
    if benchmark is not None and include_benchmark:
        bench_close = align_benchmark_close(benchmark, prices.index, asof_before=benchmark_asof_before)
        columns.update(_benchmark_features(columns["ret_1d"], bench_close))
        order = feature_names(include_benchmark=True)
    features = _finalise(columns, order, prices.index)
    logger.debug("built %d features for %d sessions", features.shape[1], features.shape[0])
    return features


def build_regime_features(prices: pd.DataFrame) -> pd.DataFrame:
    """Trailing regime features, columns == :data:`REGIME_FEATURES`.

    Uses exactly the same computations as :func:`build_features`, so ``mom_20``, ``mom_60``,
    ``efficiency_60`` and ``drawdown_252`` are identical to the ML feature columns, and
    ``log_rv_20 = ln(rv_20)``. No normalisation is applied here: the regime model standardises
    with statistics of its training rows only.
    """
    _validate_prices(prices)
    return _finalise(_stock_features(prices), list(REGIME_FEATURES), prices.index)


def modelling_start(features: pd.DataFrame, warmup: int) -> int:
    """First row position ``p >= warmup`` at which every non-benchmark feature is non-NaN.

    Benchmark features are excluded because a missing benchmark session must not discard
    stock rows (models handle NaN inputs). On clean data the result is
    ``max(warmup, MIN_SESSIONS_FOR_COMPLETE_FEATURES - 1)``.

    Raises:
        InsufficientHistoryError: no such row exists. The message states how many sessions
            are available and how many are needed or, when the history is long enough, which
            features are never complete after the warm-up (a data problem such as constant
            or zero volume or stale prices).
    """
    if warmup < 0:
        raise ValueError("warmup must be >= 0")
    cols = [c for c in features.columns if c not in BENCHMARK_FEATURES]
    if not cols:
        raise ValueError("features contain no non-benchmark columns")
    complete = features[cols].notna().all(axis=1).to_numpy()
    candidates = np.flatnonzero(complete[warmup:]) if warmup < len(complete) else np.array([], dtype=int)
    if candidates.size == 0:
        have = len(features)
        need = max(warmup + 1, MIN_SESSIONS_FOR_COMPLETE_FEATURES)
        dated = have > 0 and isinstance(features.index, pd.DatetimeIndex)
        since = f" from {features.index[0].date()}" if dated else ""
        if have < need:
            msg = (
                f"Not enough history to build complete features: have {have} sessions{since}, need at "
                f"least {need} (a {warmup}-session warm-up and complete trailing windows; the longest, "
                f"drawdown_252, spans {MIN_SESSIONS_FOR_COMPLETE_FEATURES} sessions)."
            )
        else:
            tail = features[cols].iloc[warmup:]
            never = [c for c in cols if tail[c].isna().all()]
            detail = (f"these features are never available after the warm-up: {', '.join(never)}"
                      if never else "no session has every feature available at the same time")
            msg = (
                f"Have {have} sessions{since} (need {need}), but {detail}. This usually indicates a "
                f"data problem such as zero or constant volume or long runs of unchanged prices."
            )
        raise InsufficientHistoryError(msg)
    return int(warmup + candidates[0])


def _md_escape(text: str) -> str:
    return text.replace("|", "\\|")


def _spec_table(specs: list[FeatureSpec]) -> list[str]:
    lines = [
        "| Feature | Group | Formula | Lookback | Description |",
        "|---|---|---|---:|---|",
    ]
    for s in specs:
        lines.append(
            f"| `{s.name}` | {s.group} | `{_md_escape(s.formula)}` | {s.lookback} | {_md_escape(s.description)} |"
        )
    return lines


def feature_documentation_markdown() -> str:
    """Markdown reference of every feature (used to generate ``docs/features.md``)."""
    ml_specs = list(FEATURE_SPECS.values())
    lines: list[str] = [
        "# Feature reference",
        "",
        "_Generated from `src.features.engineering.FEATURE_SPECS` by "
        "`feature_documentation_markdown()`; edit the specs, not this file._",
        "",
        "## Notation and timing",
        "",
        "* `C, O, H, L, V`: the stock's split- and dividend-adjusted close, open, high, low and its "
        "volume on session `t`. `B`: the benchmark's adjusted close on the stock's session `t`.",
        "* `r_t = ln(C_t / C_{t-1})` and `rb_t = ln(B_t / B_{t-1})` are daily log returns.",
        "* Every feature on row `t` uses only data from sessions `<= t`, so it is known at the close "
        "of session `t`. The forecast target on row `t` uses the returns of sessions `t+1 .. t+h`: "
        "`sigma_(t,h) = sqrt((252/h) * sum_{i=1..h} r_{t+i}^2)`, observable at the close of `t+h`.",
        "* Rolling windows are trailing (sessions `t-k+1 .. t`) and must be complete: one missing "
        "input inside the window makes the value NaN. Momentum features (`mom_*`, `bench_mom_20`) "
        "only need the closes at their two end points; each moving-average slope needs both of its "
        "moving averages to be complete. Exceptions: `corr_bench_60` needs at least "
        f"{CORR_MIN_PERIODS} of {CORR_WINDOW} complete pairs (and is NaN when either return series "
        "is constant over the window, because a correlation is then undefined), and `ewma_vol` "
        "carries its last value through a missing return.",
        "* **Lookback** counts the observations of the underlying input that must exist up to and "
        "including session `t`: daily returns for return-based features (`rv_20` needs 20 returns, "
        "i.e. 21 closes) and daily OHLCV rows for level-based features (`dist_ma_20` needs 20 closes).",
        "* Volatilities are decimals (0.20 = 20%) annualised with 252 sessions per year and are "
        "root-mean-square (no mean is subtracted).",
        "* No centred windows, no backward filling and no full-sample or expanding normalisation. "
        "Imputation and scaling happen inside the model pipelines, fitted on training rows only. "
        "Infinite values (for example the log of a zero volume average) are stored as NaN.",
        "* The benchmark is aligned to the stock's sessions with `reindex` and no filling: a session "
        "missing from the benchmark stays NaN, and benchmark returns cover the same intervals as "
        "the stock's returns. Exception: when the stock's exchange closes before the benchmark's on the "
        "same calendar date (for example Tokyo, London or Frankfurt against SPY), each session `t` uses "
        "the latest benchmark close dated strictly before `t`, the last value known at the stock's close; "
        "the same-date close would come from later in the day. Benchmark inputs that cannot be computed "
        "at all on the stock's calendar (for example a listing that trades on Sundays) are left out of "
        "that run with a warning.",
        "",
        "## Model features",
        "",
        *_spec_table(ml_specs),
        "",
        "Benchmark features (`" + "`, `".join(BENCHMARK_FEATURES) + "`) are included only when a "
        "benchmark is selected.",
        "",
        "## Regime-model features",
        "",
        "The regime model uses `" + "`, `".join(REGIME_FEATURES) + "`. All but the one below are "
        "the model features documented above.",
        "",
        *_spec_table(list(REGIME_ONLY_SPECS.values())),
        "",
        "## Caveats",
        "",
        "* Many features are strongly correlated (the `rv_*` windows, `ewma_vol`, "
        "`parkinson_vol_20`, `downside_vol_20`), which matters when reading feature importance.",
        "* `parkinson_vol_20` assumes continuous trading without drift; it ignores overnight gaps, "
        "so it tends to understate total volatility when gaps are large.",
        "* Features use the provider's split- and dividend-adjusted prices. Every price-based "
        "feature is built from ratios of prices, so a later rescaling of all past prices by one "
        "factor (for example a new dividend adjustment) leaves earlier feature values essentially "
        "unchanged, but provider revisions and corrections can still change history between "
        "downloads: free data is not point-in-time.",
        "* Volume is used as delivered by the provider; the ratio and z-score forms reduce, but do "
        "not remove, sensitivity to how the provider treats splits and to reporting changes.",
        "",
    ]
    return "\n".join(lines)
