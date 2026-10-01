"""Deterministic synthetic daily OHLCV data (SYNTHETIC DEMO DATA).

Purpose: offline demos and tests. Every frame produced here is simulated and must be
labelled "SYNTHETIC DEMO DATA" wherever it is shown or exported. Nothing here resembles
any real security's history.

Determinism and range independence
----------------------------------
Every call simulates the *same* path on a fixed weekday calendar that starts at
:data:`SYNTHETIC_EPOCH` (1970-01-02, the earliest start date the terminal accepts) and runs
to ``max(end, PRICE_ANCHOR_DATE)``, then returns the rows inside ``[start, end]``. Each random
input (market shocks, regime uniforms, idiosyncratic shocks, overnight gaps, high/low draws,
volume noise) has its own ``np.random.default_rng`` stream seeded with a ``SeedSequence``
entropy list built from ``seed``, a stream id and - for ticker streams - ``zlib.crc32(ticker)``
(never Python's salted ``hash()``). NumPy draws array elements sequentially, so element ``i``
of a stream does not depend on how many elements are drawn. Consequently the value on a
given date depends only on ``(ticker, seed, date)``, not on the requested range: extending
``end`` appends sessions without rewriting history (like real end-of-day data), a later
``start`` is a pure slice, and a stock and a benchmark loaded with different ranges still
share the same market factor. NumPy does not promise identical ``Generator`` streams across
releases, so outputs can change with the NumPy version (recorded in the provider version).

Model (all returns are log returns, one row per weekday from ``pd.bdate_range``)
-------------------------------------------------------------------------------
Market factor (seeded by ``seed`` only, so every synthetic ticker shares it):

* 2-state Markov volatility regime ``s_t in {calm, stress}`` with
  ``P(calm->stress) = 0.004`` and ``P(stress->calm) = 0.015`` (stationary stress share
  ~21%, mean stress spell ~67 sessions); multiplier ``m_t = 1`` (calm) or ``2`` (stress).
  The state on the epoch is drawn from the stationary distribution.
* GARCH(1,1) innovations ``e_t = sqrt(h_t) z_t`` with
  ``h_{t+1} = w + a e_t^2 + b h_t``, ``a = 0.07``, ``b = 0.90``, unconditional
  variance ``0.14^2 / 252``; ``z_t`` standardised Student-t (5 df), clipped at +/-8.
* Market shock ``M_t = m_t e_t``; market drift ``0.06 / 252`` per session.

Ticker ``k`` (parameters drawn once from a stream seeded by ``(seed, crc32(ticker))``):

* beta ~ U(0.6, 1.4); idiosyncratic vol ~ U(8%, 30%) annualised; alpha ~ U(-2%, 3%) per
  year; idiosyncratic GARCH(1,1) (``a = 0.05``, ``b = 0.93``) with standardised t(5) shocks.
* ``r_t = (beta * 0.06 + alpha) / 252 + beta * M_t + u_t``.

This gives annualised volatility of roughly 13%-40% over a decade with high-volatility
episodes during stress spells, fat tails and volatility clustering.

Price level and OHLC construction (consistent by construction):

* ``close_t = P0 exp(C_t - C_anchor)`` with ``C_t = sum_{i<=t} r_i`` (cumulated from the
  epoch) and ``anchor`` the first session on/after :data:`PRICE_ANCHOR_DATE`, so the close
  on 2016-01-04 equals the ticker's ``start_price`` P0 ~ U(20, 400) whatever range is asked.
* Conditional daily sd ``sigma_t = sqrt(beta^2 m_t^2 h_t + g_t)``.
* Overnight gap ``gap_t = phi r_t + sqrt(phi (1 - phi)) sigma_t n_t`` with ``phi = 0.25``
  and ``n_t ~ N(0, 1)``; intraday ``x_t = r_t - gap_t``. This keeps ``gap_t + x_t = r_t``
  and makes gap and intraday moves uncorrelated with variances ``phi sigma^2`` and
  ``(1 - phi) sigma^2``.
* ``open_t = close_t exp(-x_t)`` (equivalently ``close_{t-1} exp(gap_t)``).
* Intraday high/low use the Brownian-bridge maximum given the endpoint ``x`` and intraday
  sd ``s = sigma_t sqrt(1 - phi)`` (each drawn from its exact marginal, independently):
  ``up = (x + sqrt(x^2 + 2 s^2 E1)) / 2``, ``dn = (-x + sqrt(x^2 + 2 s^2 E2)) / 2`` with
  ``E1, E2 ~ Exp(1)``; ``high = open exp(up) >= max(open, close)``,
  ``low = open exp(-dn) <= min(open, close)``.
* Volume (whole shares, > 0): ``ln V_t = ln V0 + 0.35 |r_t| / sigma_t + 0.6 ln(sigma_t / sigma_bar) + a_t``
  with an AR(1) term ``a_t = 0.7 a_{t-1} + 0.2 N(0,1)``, so volume rises with |return| and
  with the volatility level.
* ``raw_close = close``, ``adj_factor = 1``, ``dividends = splits = 0`` (no corporate actions).
"""

from __future__ import annotations

import logging
import math
import zlib
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from src.config import TRADING_DAYS
from src.data.validation import INDEX_UNIT, MIN_START_DATE, STANDARD_COLUMNS, normalize_ticker, to_date

logger = logging.getLogger(__name__)

GENERATOR_VERSION = "synthetic-v2"
SYNTHETIC_LABEL = "SYNTHETIC DEMO DATA"

#: First simulated session (a Friday). Every path starts here, whatever range is requested.
SYNTHETIC_EPOCH: date = MIN_START_DATE
#: The close on the first session on/after this date equals the ticker's ``start_price``.
PRICE_ANCHOR_DATE: date = date(2016, 1, 4)

# Market factor.
MARKET_CALM_VOL = 0.14
MARKET_STRESS_MULTIPLIER = 2.0
MARKET_DRIFT = 0.06
P_CALM_TO_STRESS = 0.004
P_STRESS_TO_CALM = 0.015
MARKET_GARCH = (0.07, 0.90)  # (alpha, beta); alpha^2*kurt(z) + 2ab + b^2 < 1 -> finite kurtosis
IDIO_GARCH = (0.05, 0.93)
T_DF = 5.0
SHOCK_CLIP = 8.0
OVERNIGHT_SHARE = 0.25

# Stream identifiers mixed into the SeedSequence entropy.
_MARKET_STREAM = 0x4D4B54  # "MKT"
_TICKER_STREAM = 0x544B52  # "TKR"
# Sub-streams: one independent generator per random input (keeps every stream prefix-stable).
_MKT_SHOCKS, _MKT_REGIME = 1, 2
_TKR_PARAMS, _TKR_SHOCKS, _TKR_GAP, _TKR_UP, _TKR_DOWN, _TKR_VOLUME = 0, 1, 2, 3, 4, 5


@dataclass(frozen=True)
class SyntheticTickerParams:
    """Ticker-specific parameters (drawn deterministically from ``(seed, crc32(ticker))``)."""

    beta: float
    idio_vol: float        # annualised idiosyncratic volatility (decimal)
    alpha: float           # annual idiosyncratic log drift (decimal)
    start_price: float     # close on the first session on/after PRICE_ANCHOR_DATE
    base_volume: float


def ticker_crc(ticker: str) -> int:
    """Stable 32-bit hash of the normalised ticker (``zlib.crc32`` of its UTF-8 bytes)."""
    return zlib.crc32(ticker.encode("utf-8")) & 0xFFFFFFFF


def _check_seed(seed: int) -> int:
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}")
    return int(seed)


def _market_rng(seed: int, sub: int) -> np.random.Generator:
    return np.random.default_rng([seed, _MARKET_STREAM, sub])


def _ticker_rng(seed: int, crc: int, sub: int) -> np.random.Generator:
    return np.random.default_rng([seed, _TICKER_STREAM, crc, sub])


def ticker_params(ticker: str, seed: int) -> SyntheticTickerParams:
    """Draw the ticker-specific parameters (deterministic in ``(ticker, seed)``)."""
    rng = _ticker_rng(_check_seed(seed), ticker_crc(normalize_ticker(ticker)), _TKR_PARAMS)
    return SyntheticTickerParams(
        beta=float(rng.uniform(0.6, 1.4)),
        idio_vol=float(rng.uniform(0.08, 0.30)),
        alpha=float(rng.uniform(-0.02, 0.03)),
        start_price=float(rng.uniform(20.0, 400.0)),
        base_volume=float(10.0 ** rng.uniform(6.0, 7.7)),
    )


def _standardized_t(rng: np.random.Generator, n: int, df: float = T_DF) -> np.ndarray:
    """Student-t draws rescaled to unit variance and clipped at +/-SHOCK_CLIP."""
    z = rng.standard_t(df, size=n) / np.sqrt(df / (df - 2.0))
    return np.clip(z, -SHOCK_CLIP, SHOCK_CLIP)


def _garch_path(z: np.ndarray, uncond_var: float, alpha: float, beta: float) -> tuple[np.ndarray, np.ndarray]:
    """GARCH(1,1): ``e_t = sqrt(h_t) z_t``, ``h_{t+1} = w + alpha e_t^2 + beta h_t``.

    ``w = uncond_var (1 - alpha - beta)`` and ``h_0 = uncond_var``. Returns ``(e, h)``.
    (Plain-float loop: ~15k sessions since the epoch take a few milliseconds.)
    """
    omega = uncond_var * (1.0 - alpha - beta)
    zs = z.tolist()
    e = [0.0] * len(zs)
    h = [0.0] * len(zs)
    h_t = float(uncond_var)
    sqrt = math.sqrt
    for i, z_i in enumerate(zs):
        h[i] = h_t
        e_t = sqrt(h_t) * z_i
        e[i] = e_t
        h_t = omega + alpha * e_t * e_t + beta * h_t
    return np.asarray(e), np.asarray(h)


def _regime_path(u: np.ndarray, u0: float) -> np.ndarray:
    """2-state Markov chain (0 = calm, 1 = stress) driven by uniforms ``u``.

    The initial state is drawn from the stationary distribution using ``u0``; ``u[i]``
    decides the transition *after* session ``i``.
    """
    stationary_stress = P_CALM_TO_STRESS / (P_CALM_TO_STRESS + P_STRESS_TO_CALM)
    state = 1 if u0 < stationary_stress else 0
    out = [0] * u.size
    for i, u_i in enumerate(u.tolist()):
        out[i] = state
        if state == 0:
            state = 1 if u_i < P_CALM_TO_STRESS else 0
        else:
            state = 0 if u_i < P_STRESS_TO_CALM else 1
    return np.asarray(out, dtype=np.int8)


def _ar1(noise: np.ndarray, phi: float = 0.7, scale: float = 0.2) -> np.ndarray:
    """``a_t = phi a_{t-1} + scale * noise_t`` with ``a_{-1} = 0``."""
    out = [0.0] * noise.size
    a_t = 0.0
    for i, n_i in enumerate(noise.tolist()):
        a_t = phi * a_t + scale * n_i
        out[i] = a_t
    return np.asarray(out)


def _market_factor(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(shock M_t, variance m_t^2 h_t)`` of the shared market factor for ``n`` sessions from the epoch."""
    z = _standardized_t(_market_rng(seed, _MKT_SHOCKS), n)
    u = _market_rng(seed, _MKT_REGIME).random(n + 1)  # u[0] = initial state, u[1:] = transitions
    uncond = MARKET_CALM_VOL**2 / TRADING_DAYS
    e, h = _garch_path(z, uncond, *MARKET_GARCH)
    regime = _regime_path(u[1:], float(u[0]))
    mult = np.where(regime == 1, MARKET_STRESS_MULTIPLIER, 1.0)
    return mult * e, (mult**2) * h


def _empty_frame() -> pd.DataFrame:
    index = pd.DatetimeIndex([], name="date").as_unit(INDEX_UNIT)
    return pd.DataFrame({c: pd.Series(dtype="float64") for c in STANDARD_COLUMNS}, index=index)


def _simulation_calendar(end: date) -> pd.DatetimeIndex:
    """Weekdays from :data:`SYNTHETIC_EPOCH` to ``max(end, PRICE_ANCHOR_DATE)`` (inclusive)."""
    last = max(end, PRICE_ANCHOR_DATE)
    index = pd.bdate_range(SYNTHETIC_EPOCH, last, name="date").as_unit(INDEX_UNIT)
    return pd.DatetimeIndex(index, name="date", freq=None)


def generate_synthetic_ohlcv(ticker: str, start: date, end: date, seed: int) -> pd.DataFrame:
    """Generate a deterministic synthetic standard price frame for ``[start, end]``.

    The calendar is every weekday in the inclusive range (``pd.bdate_range``; exchange
    holidays are not modelled). Columns follow the standard price frame
    (``open, high, low, close, volume, raw_close, adj_factor, dividends, splits``, float64)
    with a tz-naive ``datetime64[us]`` index named ``"date"``. Identical inputs give
    bit-identical frames, and a date's row does not depend on the requested range (see the
    module docstring). Raises ``ValueError`` if ``start > end``, ``start`` is before
    :data:`SYNTHETIC_EPOCH` or ``seed`` is not a non-negative integer.
    """
    symbol = normalize_ticker(ticker)
    seed = _check_seed(seed)
    start_d, end_d = to_date(start, "start date"), to_date(end, "end date")
    if start_d > end_d:
        raise ValueError(f"start ({start_d}) must not be after end ({end_d})")
    if start_d < SYNTHETIC_EPOCH:
        raise ValueError(f"synthetic data start on {SYNTHETIC_EPOCH.isoformat()}; got start {start_d}")

    calendar = _simulation_calendar(end_d)
    keep = np.asarray((calendar >= pd.Timestamp(start_d)) & (calendar <= pd.Timestamp(end_d)))
    if not keep.any():
        return _empty_frame()
    n = len(calendar)
    anchor = int(np.searchsorted(calendar.values, np.datetime64(PRICE_ANCHOR_DATE, "us")))

    params = ticker_params(symbol, seed)
    market_shock, market_var = _market_factor(n, seed)

    crc = ticker_crc(symbol)
    z_idio = _standardized_t(_ticker_rng(seed, crc, _TKR_SHOCKS), n)
    n_gap = _ticker_rng(seed, crc, _TKR_GAP).standard_normal(n)
    e_up = _ticker_rng(seed, crc, _TKR_UP).standard_exponential(n)
    e_dn = _ticker_rng(seed, crc, _TKR_DOWN).standard_exponential(n)
    vol_noise = _ticker_rng(seed, crc, _TKR_VOLUME).standard_normal(n)

    idio_uncond = params.idio_vol**2 / TRADING_DAYS
    idio, idio_var = _garch_path(z_idio, idio_uncond, *IDIO_GARCH)

    drift = (params.beta * MARKET_DRIFT + params.alpha) / TRADING_DAYS
    r = drift + params.beta * market_shock + idio
    sigma = np.sqrt(params.beta**2 * market_var + idio_var)

    phi = OVERNIGHT_SHARE
    gap = phi * r + np.sqrt(phi * (1.0 - phi)) * sigma * n_gap
    intraday = r - gap

    cum = np.cumsum(r)  # sequential, so every prefix is identical whatever the range
    log_close = np.log(params.start_price) + (cum - cum[anchor])
    log_open = log_close - intraday
    s_intra = sigma * np.sqrt(1.0 - phi)
    up = 0.5 * (intraday + np.sqrt(intraday**2 + 2.0 * s_intra**2 * e_up))
    dn = 0.5 * (-intraday + np.sqrt(intraday**2 + 2.0 * s_intra**2 * e_dn))

    close = np.exp(log_close)
    open_ = np.exp(log_open)
    high = np.exp(log_open + up)
    low = np.exp(log_open - dn)
    # Guard against floating-point ties so OHLC consistency holds exactly.
    high = np.maximum(high, np.maximum(open_, close))
    low = np.minimum(low, np.minimum(open_, close))

    sigma_bar = np.sqrt(params.beta**2 * (MARKET_CALM_VOL**2 / TRADING_DAYS) + idio_uncond)
    log_volume = (
        np.log(params.base_volume)
        + 0.35 * np.abs(r) / sigma
        + 0.6 * np.log(sigma / sigma_bar)
        + _ar1(vol_noise)
    )
    volume = np.maximum(np.round(np.exp(log_volume)), 1.0)

    frame = pd.DataFrame(
        {
            "open": open_[keep],
            "high": high[keep],
            "low": low[keep],
            "close": close[keep],
            "volume": volume[keep],
            "raw_close": close[keep].copy(),
            "adj_factor": np.ones(int(keep.sum())),
            "dividends": np.zeros(int(keep.sum())),
            "splits": np.zeros(int(keep.sum())),
        },
        index=calendar[keep],
    ).astype("float64")
    frame.index = pd.DatetimeIndex(frame.index, name="date", freq=None)
    logger.debug("Generated %d synthetic sessions for %s (seed=%d)", len(frame), symbol, seed)
    return frame
