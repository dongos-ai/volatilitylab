"""Trader-facing "At a glance" summary of one research run (pure functions, no UI code).

Decision SUPPORT, never a trade signal: every function here describes the SIZE of expected
moves (volatility), where the forecast sits in the stock's own history, how strong the
out-of-sample evidence is and what the backtest's mechanical sizing rule implies. Nothing here
says buy, sell or hold, gives a price target or predicts a direction; :data:`BANNED_PHRASES`
and :func:`assert_no_trading_instructions` let the tests check that for every produced text.

Every number is either a pipeline value copied unchanged (the latest forecast, its interval,
the baselines, the holdout comparisons, the backtest metrics) or derived here from pipeline
values with the definitions below (normative, see the trader brief):

* **Volatility history** (:func:`vol_history`): all finite values of ``features["rv_20"]``, the
  trailing 20-session annualised realised volatility over the modelling frame.
  ``percentile_below(x, history) = 100 * mean(history < x)`` (strictly below). The forecast's
  percentile gives the level (:func:`classify_vol_level`): ``p < 25`` low, ``25 <= p < 75``
  normal, ``75 <= p < 90`` elevated, ``p >= 90`` high. This places the forecast within the
  stock's own history; it is not a prediction of returns. Without any finite history (not
  expected in practice) the contract's non-nullable level falls back to "normal" with the label
  :data:`NO_HISTORY_LABEL`, the percentiles are null and watchlist rows carry a null level.
  Percentiles in sentences are rounded DOWN so the text never crosses a level threshold.
* **Expected move** over ``h`` sessions (:func:`expected_move`): ``sigma = vol * sqrt(h / 252)``
  for the point forecast and for the interval bounds; price moves are ``price_basis * sigma``
  with ``price_basis`` the last reported close (``prices["raw_close"]``). One standard
  deviation, size only, either direction.
* **Evidence grade** (:func:`grade_evidence`) from the holdout verdicts versus the
  historical-volatility and EWMA baselines and the holdout QLIKE point estimates: "unavailable"
  without scored holdout rows (``n > 0``); "weak" iff any scored verdict is "worse" (whether or
  not its QLIKE values are finite) or the ML QLIKE is >= the better baseline's QLIKE;
  "stronger" iff both verdicts are "better" AND the ML QLIKE and both baseline QLIKEs are finite
  (so the ">= better baseline" test could be evaluated); otherwise "mixed". A development/holdout
  direction flip against a baseline downgrades "stronger" to "mixed" and is always mentioned.
* **Sizing rule** (:func:`rule_weight`): the backtest's volatility-targeting rule
  ``weight = min(target_vol / vol, max_weight)`` with ``0 < max_weight <= 1`` (no leverage). The
  ML weight uses the latest forecast of the backtest horizon (20 sessions: the forecast the
  backtested rule used); the historical-volatility weight uses that forecast's ``hist_vol``
  baseline (trailing 20-session realised volatility at the last close).

Analysis tiers (``result.tier``):

* **full**: as above (``outlook.source == "ml"``).
* **short**: as above; the headline, the evidence sentence and the caveats say that a
  short-history analysis has fewer test points and is less reliable. Market regimes or the
  backtest may be missing; the regime text and the backtest sentence then say so.
* **basic** (no model): the outlook is the simple EWMA estimate (``source == "ewma"``, labelled
  "Simple estimate (EWMA), not a tested model") compared with the stock's own short history
  (``result.basic.vol_history`` with the same percentile definition), with no interval (null
  bounds); the expected move comes from the EWMA estimate; the evidence grade is "unavailable"
  with the reason; the regime is not available; sizing shows only the historical-volatility rule
  (``ml_weight`` null); the caveats lead with the tier.

Money in sentences uses the listing currency (``src.reporting.markdown.fmt_money``): "$" only for
USD, "pence" for GBp, the provider's code otherwise; ``Glance.currency`` carries the code for the
price fields (``price_basis``, ``price_move``, ``last_close``).

Deterministic: the same ResearchResult always gives the same Glance.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from src.config import BACKTEST_HORIZON, TRADING_DAYS
from src.regimes.labeling import (
    CHOPPY,
    DIRECTIONAL_SWINGS,
    IN_DRAWDOWN,
    NEAR_HIGHS,
    PERSISTENT_TREND,
    TREND_WORDS,
    VOL_LEVELS,
    format_state,
)
from src.reporting.markdown import NA, as_float, fmt_date, fmt_int, fmt_money, fmt_num, fmt_p
from src.reporting.summary import (
    BASELINES,
    POINT_OUTSIDE_RANGE_NOTE,
    SIMPLE_ESTIMATE_LABEL,
    BaselineComparison,
    asymmetric_move_note,
    baseline_comparisons,
    basic_reason,
    is_basic,
    is_short,
    listing_currency,
    point_outside_range,
    tier_info_of,
    tier_of,
)

if TYPE_CHECKING:  # pragma: no cover
    from src.pipeline import ResearchResult

# ---------------------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------------------
VOL_HISTORY_COLUMN = "rv_20"
TRAILING_WINDOW = 20
PERCENTILE_LOW = 25.0
PERCENTILE_ELEVATED = 75.0
PERCENTILE_HIGH = 90.0
MAX_CAVEATS = 4

VOL_LEVEL_KEYS: tuple[str, ...] = ("low", "normal", "elevated", "high")
VOL_LEVEL_LABELS: dict[str, str] = {
    "low": "Lower than usual",
    "normal": "About normal",
    "elevated": "Higher than usual",
    "high": "Much higher than usual",
}
#: Label used when there is no volatility history to compare with (level falls back to "normal").
NO_HISTORY_LABEL = "No history to compare with"

EVIDENCE_GRADES: tuple[str, ...] = ("stronger", "mixed", "weak", "unavailable")
EVIDENCE_LABELS: dict[str, str] = {
    "stronger": "Stronger evidence",
    "mixed": "Mixed evidence",
    "weak": "Weak evidence",
    "unavailable": "Not available",
}

#: What ``outlook.forecast_vol`` is.
SOURCE_LABELS: dict[str, str] = {"ml": "ML forecast", "ewma": SIMPLE_ESTIMATE_LABEL}

#: Plain names of the two baselines ("the simple ... forecast").
BASELINE_PLAIN: dict[str, str] = {"hist": "historical-volatility", "ewma": "EWMA"}

#: Reader-facing names of the data providers (``data_meta.provider`` is a library or service key).
PROVIDER_NAMES: dict[str, str] = {"yfinance": "Yahoo Finance"}

#: Narrow no-break space between a number and its unit ("10.3 %"), so the pair never wraps apart
#: (the frontend's UNIT_SPACE).
UNIT_SPACE = " "

#: Words and phrases that would turn a description into a trading instruction, a price target or
#: a directional call. Matched case-insensitively as whole words (a space may also be a hyphen),
#: so "holdout" or "threshold" never match "hold".
BANNED_PHRASES: tuple[str, ...] = (
    "buy", "buys", "buying", "sell", "sells", "selling", "hold", "holds", "holding",
    "you should", "you must", "we recommend", "i recommend", "strong buy",
    "go long", "go short", "going long", "going short", "enter", "entering", "exit", "exiting",
    "take profit", "stop loss", "price target", "target price", "bullish", "bearish",
    "outperform", "underperform", "overweight", "underweight",
    "will rise", "will fall", "will go up", "will go down",
)
_BANNED_RE = re.compile(
    r"(?<![A-Za-z])(?:" + "|".join(r"[\s\-]+".join(re.escape(w) for w in p.split()) for p in BANNED_PHRASES)
    + r")(?![A-Za-z])",
    re.IGNORECASE,
)

#: Advice / recommendation / direction phrases. Stricter BANNED_PHRASES apply to the plain-language
#: summary written here; research prose elsewhere (reports, conventions, trade logs) may name the
#: benchmark strategy ("buy-and-hold"), positions ("holdings") or the simulation's "exit cost", but
#: must never contain these phrases.
ADVICE_PHRASES: tuple[str, ...] = (
    "you should", "you must", "we recommend", "i recommend", "we suggest", "strong buy", "strong sell",
    "buy signal", "sell signal", "go long", "go short", "going long", "going short",
    "take profit", "stop loss", "price target", "target price", "bullish", "bearish",
    "overweight", "underweight", "will rise", "will fall", "will go up", "will go down",
)
_ADVICE_RE = re.compile(
    r"(?<![A-Za-z])(?:" + "|".join(r"[\s\-]+".join(re.escape(w) for w in p.split()) for p in ADVICE_PHRASES)
    + r")(?![A-Za-z])",
    re.IGNORECASE,
)


def find_advice_phrases(text: str) -> list[str]:
    """Advice / recommendation / direction phrases found in ``text`` (see :data:`ADVICE_PHRASES`)."""
    return [m.group(0) for m in _ADVICE_RE.finditer(text or "")]


#: Plain words for the regime labelling rule's vocabulary (src.regimes.labeling).
REGIME_VOL_PLAIN: dict[str, str] = {
    VOL_LEVELS[0]: "much calmer than usual",
    VOL_LEVELS[1]: "calmer than usual",
    VOL_LEVELS[2]: "about as volatile as usual",
    VOL_LEVELS[3]: "more volatile than usual",
    VOL_LEVELS[4]: "much more volatile than usual",
}
REGIME_TREND_PLAIN: dict[str, str] = {
    TREND_WORDS[0]: "a strong downward drift over the previous 60 trading days",
    TREND_WORDS[1]: "a downward drift over the previous 60 trading days",
    TREND_WORDS[2]: "no clear drift over the previous 60 trading days",
    TREND_WORDS[3]: "an upward drift over the previous 60 trading days",
    TREND_WORDS[4]: "a strong upward drift over the previous 60 trading days",
}
REGIME_EFFICIENCY_PLAIN: dict[str, str] = {
    PERSISTENT_TREND: "steady rather than choppy price moves",
    DIRECTIONAL_SWINGS: "large swings that did not add up to a clear direction",
    CHOPPY: "choppy back-and-forth price moves",
}
REGIME_DRAWDOWN_PLAIN: dict[str, str] = {
    IN_DRAWDOWN: "prices well below their previous 1-year high",
    NEAR_HIGHS: "prices close to their 1-year high",
}
REGIME_DISCLAIMER_SHORT = (
    "The probability says how well the last session fits this group inside the fitted model. It is not a "
    "forecast of direction or of profit, and the groups can change when the model is refitted."
)


# ---------------------------------------------------------------------------------------
# Result containers (field names mirror the Glance* interfaces of web/src/api/types.ts)
# ---------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Outlook:
    level: str
    label: str
    forecast_vol: float | None
    lower: float | None
    upper: float | None
    coverage: float | None
    trailing_vol_20: float | None
    long_run_median_vol: float | None
    forecast_percentile: float | None
    trailing_percentile: float | None
    history_start: str | None
    sentence: str
    source: str = "ml"                      # "ml" (tested ML forecast) | "ewma" (basic analysis)
    source_label: str = SOURCE_LABELS["ml"]


@dataclass(frozen=True)
class ExpectedMove:
    horizon: int
    sigma_pct: float | None
    low_pct: float | None
    high_pct: float | None
    price_basis: float | None
    price_move: float | None
    price_low: float | None
    price_high: float | None
    sentence: str
    caveat: str


@dataclass(frozen=True)
class RegimeSummary:
    state_id: int | None
    display: str | None
    plain: str
    probability: float | None
    sentence: str
    disclaimer: str


@dataclass(frozen=True)
class Evidence:
    grade: str
    label: str
    sentence: str
    details: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Sizing:
    target_vol: float
    max_weight: float
    forecast_vol: float | None
    hist_vol: float | None
    ml_weight: float | None
    hist_weight: float | None
    last_close: float | None
    sentence: str
    caveat: str
    backtest_sentence: str


@dataclass(frozen=True)
class Glance:
    ticker: str
    is_synthetic: bool
    last_session: str
    horizon: int
    headline: str
    outlook: Outlook
    expected_move: ExpectedMove
    regime: RegimeSummary
    evidence: Evidence
    sizing: Sizing
    caveats: list[str]
    data_note: str
    tier: str = "full"                      # "full" | "short" | "basic"
    currency: str | None = None             # listing currency of the price fields (None: synthetic / unknown)

    def to_dict(self) -> dict[str, Any]:
        """Plain nested dict with the contract's field names (``GlanceView``)."""
        return asdict(self)


# ---------------------------------------------------------------------------------------
# Formatting (display strings only; numbers in the containers are never rounded)
# ---------------------------------------------------------------------------------------
def _pct(x: float | None, dp: int = 1) -> str:
    """Decimal -> ``"10.3 %"`` with a narrow no-break space (``"n/a"`` when missing)."""
    v = as_float(x)
    return NA if v is None else f"{v * 100:.{dp}f}{UNIT_SPACE}%"


def _pm_pct(x: float | None, dp: int = 1) -> str:
    v = as_float(x)
    return NA if v is None else f"±{abs(v) * 100:.{dp}f}{UNIT_SPACE}%"


def _money(x: float | None, synthetic: bool = False, currency: str | None = "USD") -> str:
    """Absolute amount in the listing currency ("$12.34" for USD, "3.56 pence" for GBp, "12.34 EUR")."""
    v = as_float(x)
    if v is None:
        return NA
    return fmt_money(abs(v), currency, synthetic=synthetic)


def _change(improvement_pct: float | None) -> str:
    """Relative change of the ML model's error score versus a baseline (positive = lower = better)."""
    x = as_float(improvement_pct)
    if x is None:
        return "not comparable"
    if x > 0:
        return f"{abs(x):.1f}{UNIT_SPACE}% lower"
    if x < 0:
        return f"{abs(x):.1f}{UNIT_SPACE}% higher"
    return "equal"


def _percentile_text(p: float | None) -> str:
    """Whole-number percentile, rounded DOWN so the text never crosses a level threshold."""
    v = as_float(p)
    return NA if v is None else f"{math.floor(v)}{UNIT_SPACE}%"


def _iso(value: Any) -> str | None:
    text = fmt_date(value)
    return None if text == NA else text


def _join(parts: Sequence[str]) -> str:
    parts = [p for p in parts if p]
    if len(parts) <= 1:
        return "".join(parts)
    return ", ".join(parts[:-1]) + " and " + parts[-1]


def _ticker_label(ticker: str, synthetic: bool) -> str:
    return f"{ticker} (synthetic demo data)" if synthetic else ticker


# ---------------------------------------------------------------------------------------
# Trading-instruction guard
# ---------------------------------------------------------------------------------------
def find_trading_instructions(text: str) -> list[str]:
    """Banned words or phrases found in ``text`` (empty list when there are none)."""
    return [m.group(0) for m in _BANNED_RE.finditer(str(text or ""))]


def assert_no_trading_instructions(text: str) -> None:
    """Raise ``AssertionError`` if ``text`` contains a phrase of :data:`BANNED_PHRASES`."""
    found = find_trading_instructions(text)
    if found:
        raise AssertionError(f"trading-instruction language {found!r} in: {text!r}")


def glance_texts(glance: Glance) -> list[str]:
    """Every user-facing string of ``glance`` (for the no-trading-instruction checks)."""
    out = [glance.headline, glance.data_note, *glance.caveats]
    out += [glance.outlook.label, glance.outlook.sentence, glance.outlook.source_label]
    out += [glance.expected_move.sentence, glance.expected_move.caveat]
    out += [glance.regime.plain, glance.regime.sentence, glance.regime.disclaimer, glance.regime.display or ""]
    out += [glance.evidence.label, glance.evidence.sentence, *glance.evidence.details]
    out += [glance.sizing.sentence, glance.sizing.caveat, glance.sizing.backtest_sentence]
    return [t for t in out if t]


# ---------------------------------------------------------------------------------------
# Volatility history, percentiles and level
# ---------------------------------------------------------------------------------------
def vol_history(features: pd.DataFrame) -> pd.Series:
    """All finite values of ``features["rv_20"]`` (empty float Series when the column is missing)."""
    if features is None or VOL_HISTORY_COLUMN not in features.columns:
        return pd.Series(dtype=float)
    values = pd.to_numeric(features[VOL_HISTORY_COLUMN], errors="coerce").astype(float)
    return values[np.isfinite(values.to_numpy())]


def percentile_below(value: float | None, history: Iterable[float] | pd.Series | np.ndarray) -> float | None:
    """``100 * mean(history < value)``: the share of the history strictly below ``value``.

    ``None`` when ``value`` is missing or the history has no finite values.
    """
    v = as_float(value)
    arr = np.asarray(list(history) if not isinstance(history, (pd.Series, np.ndarray)) else history, dtype=float)
    arr = arr[np.isfinite(arr)]
    if v is None or arr.size == 0:
        return None
    return float(100.0 * np.mean(arr < v))


def classify_vol_level(percentile: float | None) -> str | None:
    """``"low"`` (p < 25), ``"normal"`` (25 <= p < 75), ``"elevated"`` (75 <= p < 90), ``"high"`` (p >= 90)."""
    p = as_float(percentile)
    if p is None:
        return None
    if p < PERCENTILE_LOW:
        return "low"
    if p < PERCENTILE_ELEVATED:
        return "normal"
    if p < PERCENTILE_HIGH:
        return "elevated"
    return "high"


def vol_level_label(level: str | None) -> str:
    return VOL_LEVEL_LABELS.get(level or "", NO_HISTORY_LABEL)


# ---------------------------------------------------------------------------------------
# Expected move
# ---------------------------------------------------------------------------------------
def horizon_scale(horizon: int, trading_days: int = TRADING_DAYS) -> float:
    """``sqrt(h / 252)``: turns an annualised volatility into a one-standard-deviation move over h sessions."""
    if int(horizon) <= 0:
        raise ValueError("horizon must be a positive number of sessions")
    return math.sqrt(int(horizon) / float(trading_days))


def expected_move(forecast_vol: float | None, lower: float | None, upper: float | None, horizon: int,
                  price_basis: float | None) -> dict[str, float | None]:
    """One-standard-deviation move over ``horizon`` sessions, in decimals and in price units.

    ``sigma_pct = forecast_vol * sqrt(h / 252)``; ``low_pct`` / ``high_pct`` likewise from the
    interval bounds; ``price_move = price_basis * sigma_pct`` (``price_low`` / ``price_high``
    likewise). Missing inputs give ``None`` for the values that need them.
    """
    scale = horizon_scale(horizon)
    basis = as_float(price_basis)

    def scaled(vol: float | None) -> float | None:
        v = as_float(vol)
        return None if v is None else v * scale

    sigma, low, high = scaled(forecast_vol), scaled(lower), scaled(upper)

    def money(frac: float | None) -> float | None:
        return None if basis is None or frac is None else basis * frac

    return {"sigma_pct": sigma, "low_pct": low, "high_pct": high, "price_basis": basis,
            "price_move": money(sigma), "price_low": money(low), "price_high": money(high)}


# ---------------------------------------------------------------------------------------
# Sizing rule
# ---------------------------------------------------------------------------------------
def rule_weight(target_vol: float, vol: float | None, max_weight: float = 1.0) -> float | None:
    """The volatility-targeting rule ``min(target_vol / vol, max_weight)`` (no leverage).

    ``None`` when ``vol`` is missing, not finite or not positive (the backtest's "no signal").
    Raises ``ValueError`` for a non-positive target or a ``max_weight`` outside ``(0, 1]``.
    """
    t = as_float(target_vol)
    m = as_float(max_weight)
    if t is None or t <= 0:
        raise ValueError("target_vol must be a positive decimal volatility")
    if m is None or not 0.0 < m <= 1.0:
        raise ValueError("max_weight must be in (0, 1]; leverage is not supported")
    v = as_float(vol)
    if v is None or v <= 0:
        return None
    return min(t / v, m)


def position_example(account: float, weight: float | None, last_close: float | None,
                     vol: float | None) -> dict[str, float | int | None]:
    """What a rule weight means for an account (the calculator's arithmetic, for reference and tests).

    ``notional = weight * account``; ``shares = floor(notional / last_close)``; the approximate
    one-standard-deviation DAILY move of that position is ``notional * vol / sqrt(252)``.
    """
    a, w, c, v = as_float(account), as_float(weight), as_float(last_close), as_float(vol)
    notional = None if a is None or w is None else w * a
    shares = None if notional is None or c is None or c <= 0 else int(math.floor(notional / c))
    daily = None if notional is None or v is None else notional * v / math.sqrt(TRADING_DAYS)
    return {"notional": notional, "shares": shares, "daily_move": daily}


# ---------------------------------------------------------------------------------------
# Evidence grade
# ---------------------------------------------------------------------------------------
def direction_flips(holdout: Sequence[BaselineComparison], dev: Sequence[BaselineComparison]
                    ) -> list[tuple[BaselineComparison, BaselineComparison]]:
    """``(development, holdout)`` pairs per baseline whose QLIKE improvements have opposite signs
    (both non-zero; same rule as the Forecasts view's flip warning)."""
    dev_by = {c.baseline: c for c in dev}
    out = []
    for hc in holdout:
        dc = dev_by.get(hc.baseline)
        if dc is None:
            continue
        h, d = as_float(hc.improvement_pct), as_float(dc.improvement_pct)
        if h is None or d is None or h == 0 or d == 0:
            continue
        if (h > 0) != (d > 0):
            out.append((dc, hc))
    return out


def _scored(holdout: Sequence[BaselineComparison]) -> list[BaselineComparison]:
    """Holdout comparisons with at least one scored forecast (their verdicts count)."""
    return [c for c in holdout if c.n > 0]


def _evaluable(holdout: Sequence[BaselineComparison]) -> list[BaselineComparison]:
    """Scored comparisons whose ML QLIKE is finite (their QLIKE values can be compared)."""
    return [c for c in _scored(holdout) if as_float(c.ml_qlike) is not None]


def grade_evidence(holdout: Sequence[BaselineComparison], dev: Sequence[BaselineComparison] = ()
                   ) -> tuple[str, list[tuple[BaselineComparison, BaselineComparison]]]:
    """``(grade, flips)`` for one horizon (see the module docstring for the rule).

    A "worse" verdict on any scored row is never hidden (not even when its QLIKE values are not
    finite), and "stronger" needs every input of the rule: both verdicts "better", a finite ML
    QLIKE and a finite QLIKE for every baseline.
    """
    flips = direction_flips(holdout, dev)
    scored = _scored(holdout)
    if not scored:
        return "unavailable", flips
    if any(c.verdict == "worse" for c in scored):
        return "weak", flips
    comps = _evaluable(holdout)
    verdicts = {c.baseline: c.verdict for c in scored}
    ml = as_float(comps[0].ml_qlike) if comps else None
    base_q = {c.baseline: q for c in comps if (q := as_float(c.baseline_qlike)) is not None}
    best = min(base_q.values()) if base_q else None
    if ml is not None and best is not None and ml >= best:
        return "weak", flips
    if (ml is not None and all(verdicts.get(b) == "better" for b in BASELINES)
            and all(b in base_q for b in BASELINES)):
        return ("mixed" if flips else "stronger"), flips
    return "mixed", flips


def _base_name(c: BaselineComparison) -> str:
    return BASELINE_PLAIN.get(c.baseline, c.baseline_label)


def _period_text(c: BaselineComparison) -> str:
    return f"{fmt_int(c.n)} forecasts from {fmt_date(c.start)} to {fmt_date(c.end)}"


def _versus(c: BaselineComparison) -> str:
    """"26.1 % lower than the EWMA forecast" (grammatical for equal and missing changes too)."""
    change = _change(c.improvement_pct)
    if change == "equal":
        return f"the same as the {_base_name(c)} forecast"
    if change == "not comparable":
        return f"not comparable with the {_base_name(c)} forecast"
    return f"{change} than the {_base_name(c)} forecast"


def _simple_names(comps: Sequence[BaselineComparison]) -> str:
    """"the simple EWMA forecast", or "both simple forecasts" when every baseline is meant."""
    if len(comps) == len(BASELINES) == 2 and {c.baseline for c in comps} == set(BASELINES):
        return "both simple forecasts"
    return _join([f"the simple {_base_name(c)} forecast" for c in comps])


def _clear_of_chance(comps: Sequence[BaselineComparison]) -> str:
    """Which of the listed gaps passed the significance test (verdict "better"), in plain words."""
    clear = [i for i, c in enumerate(comps) if c.verdict == "better"]
    if not clear:
        return "the gap is not clear of chance" if len(comps) == 1 else "no gap is clear of chance"
    if len(comps) == 2 and len(clear) == 1:
        return f"only the {'first' if clear[0] == 0 else 'second'} gap is clear of chance"
    return "only the gap to " + _join([f"the {_base_name(comps[i])} forecast" for i in clear]) + " is clear of chance"


def _all_gaps_clear(comps: Sequence[BaselineComparison]) -> str:
    return {1: "the gap is clear of chance", 2: "both gaps are clear of chance"}.get(len(comps),
                                                                                    "every gap is clear of chance")


def _flip_sentence(flips: Sequence[tuple[BaselineComparison, BaselineComparison]]) -> str:
    """" In the earlier development period the model did worse than ..." (empty without flips)."""
    if not flips:
        return ""
    groups: list[str] = []
    for word, keep in (("worse", lambda x: x < 0), ("better", lambda x: x > 0)):
        names = [f"the {_base_name(dc)} forecast" for dc, _ in flips if keep(as_float(dc.improvement_pct) or 0.0)]
        if not names:
            continue
        both = len(names) == len(BASELINES) == 2
        groups.append(f"{word} than {'both simple forecasts' if both else _join(names)}")
    return f" In the earlier development period the model did {_join(groups)}." if groups else ""


def evidence_summary(holdout: Sequence[BaselineComparison], dev: Sequence[BaselineComparison] = ()) -> Evidence:
    """Grade, label, a short plain paragraph (two or three sentences, no jargon) and the supporting
    facts (the error score's name, every percentage, p-value and verdict) for one horizon."""
    grade, flips = grade_evidence(holdout, dev)
    scored, comps = _scored(holdout), _evaluable(holdout)
    if grade == "unavailable":
        sentence = ("No forecasts in the final test period (holdout) could be scored, so this run has no "
                    "out-of-sample evidence either way for this horizon.")
        return Evidence(grade=grade, label=EVIDENCE_LABELS[grade], sentence=sentence, details=[])
    first = scored[0]
    lead = f"On {fmt_int(first.n)} forecasts it had not seen (final test, {fmt_date(first.start)} to {fmt_date(first.end)})"
    vs = _join([_versus(c) for c in comps])
    errors = f"the model's errors were {vs}" if comps else ""
    if grade == "stronger":
        body = f"{lead}, {errors}, and {_all_gaps_clear(comps)}. This is evidence, not proof."
    elif grade == "weak":
        worse = [c for c in scored if c.verdict == "worse"]
        if worse:
            gap = "that gap is" if len(worse) == 1 else "those gaps are"
            if comps:
                body = f"{lead}, {errors}: it did worse than {_simple_names(worse)}, and {gap} clear of chance."
            else:  # a "worse" verdict whose QLIKE values are not finite: the verdict alone is reported
                body = f"{lead}, the model did worse than {_simple_names(worse)}, and {gap} clear of chance."
        else:
            best = min((c for c in comps if as_float(c.baseline_qlike) is not None),
                       key=lambda c: (c.baseline_qlike, BASELINES.index(c.baseline) if c.baseline in BASELINES else 9))
            body = f"{lead}, {errors}: {_simple_names([best])} was at least as accurate as the model."
    else:  # mixed
        not_clear = [c for c in scored if c.verdict != "better"]
        if not comps:
            body = (f"{lead}, the model's errors could not be scored, so they cannot be compared with the simple "
                    "forecasts.")
        elif not_clear:
            verb = "was" if len(not_clear) == 1 else "were"
            body = (f"{lead}, {errors} ({_clear_of_chance(comps)}): {_simple_names(not_clear)} {verb} about as "
                    "good.")
        else:  # every scored verdict is "better", yet not "stronger"
            missing = [b for b in BASELINES if b not in {c.baseline for c in scored}]
            if missing:  # a baseline has no scored comparison: the rule needs both
                reason = "but there is no comparison with " + _join(
                    [f"the simple {BASELINE_PLAIN.get(b, b)} forecast" for b in missing])
            elif not flips:  # an error score is missing, so the rule could not be checked in full
                reason = "but not every error score could be computed"
            else:  # downgraded because the development period pointed the other way (said below)
                reason = ""
            body = (f"{lead}, {errors}, and {_all_gaps_clear(comps)}"
                    + (f", {reason}, so the evidence is mixed." if reason else "."))
    flip_text = _flip_sentence(flips)
    if (grade == "mixed" and flips and comps and not [c for c in scored if c.verdict != "better"]
            and "so the evidence is mixed" not in body):
        flip_text += " So the evidence is mixed."
    details = ["Errors are measured with the forecast error score (QLIKE; lower is better) on the same dates "
               "for every forecast."]
    details += [f"Versus the {_base_name(c)} forecast: errors {_change(c.improvement_pct)}, "
                f"p = {fmt_p(c.pvalue)}, verdict: {c.verdict}." for c in scored]
    details.append(f"Final test period (holdout): {_period_text(first)}.")
    for dc, hc in flips:
        details.append(f"Development period ({fmt_date(dc.start)} to {fmt_date(dc.end)}): errors "
                       f"{_change(dc.improvement_pct)} than the {_base_name(dc)} forecast (p = {fmt_p(dc.pvalue)}), "
                       f"but {_change(hc.improvement_pct)} in the final test period.")
    details.append("“Better” or “worse” needs p < 0.05 in an approximate Diebold-Mariano test; otherwise the "
                   "verdict is “no clear difference”.")
    return Evidence(grade=grade, label=EVIDENCE_LABELS[grade], sentence=f"{body}{flip_text}", details=details)


# ---------------------------------------------------------------------------------------
# Regime
# ---------------------------------------------------------------------------------------
def regime_plain(vol_level: str | None, trend: str | None, efficiency_level: str | None = None,
                 drawdown_level: str | None = None) -> str:
    """Plain description of a state's training-period characteristics (past sessions, not a forecast)."""
    vol = REGIME_VOL_PLAIN.get(str(vol_level or ""))
    drift = REGIME_TREND_PLAIN.get(str(trend or ""))
    if vol is None and drift is None:
        return "No plain description is available for this state."
    items = ([drift] if drift else []) + [x for x in (REGIME_EFFICIENCY_PLAIN.get(str(efficiency_level or "")),
                                                      REGIME_DRAWDOWN_PLAIN.get(str(drawdown_level or ""))) if x]
    head = "Sessions in this state were " + (vol or "of mixed volatility")
    return head + (", with " + _join(items) if items else "") + "."


def _profile_row(profiles: pd.DataFrame | None, state_id: int) -> pd.Series | None:
    if profiles is None or profiles.empty:
        return None
    for key in (state_id, f"S{state_id}", str(state_id)):
        if key in profiles.index:
            return profiles.loc[key]
    return None


def regime_summary(result: "ResearchResult") -> RegimeSummary:
    if result.regimes is None:
        if is_basic(result):
            plain = ("Market regimes are not part of a basic analysis: the regime model needs a longer history "
                     "than this security has.")
        else:
            plain = ("Market regimes are not included in this short-history analysis: the regime model needs a "
                     "longer history.")
        return RegimeSummary(state_id=None, display=None, plain=plain, probability=None,
                             sentence="Not available for this analysis.", disclaimer=REGIME_DISCLAIMER_SHORT)
    cur = result.regimes.current or {}
    sid = cur.get("state_id")
    if sid is None:
        return RegimeSummary(state_id=None, display=None, plain="The regime model produced no current state for "
                             "this run.", probability=None, sentence="No regime is available for the last session.",
                             disclaimer=REGIME_DISCLAIMER_SHORT)
    sid = int(sid)
    display = format_state(sid, cur.get("label"))
    prob = as_float(cur.get("probability"))
    row = _profile_row(result.regimes.profiles, sid)
    if row is not None:
        plain = regime_plain(row.get("vol_level"), row.get("trend"), row.get("efficiency_level"),
                             row.get("drawdown_level"))
    else:
        plain = "No plain description is available for this state."
    sentence = (f"On {fmt_date(cur.get('date'))} the regime model grouped the last session with state {display} "
                f"(membership probability {_pct(prob)}). Historically: {plain[0].lower()}{plain[1:]}")
    return RegimeSummary(state_id=sid, display=display, plain=plain, probability=prob, sentence=sentence,
                         disclaimer=REGIME_DISCLAIMER_SHORT)


# ---------------------------------------------------------------------------------------
# Backtest sentence
# ---------------------------------------------------------------------------------------
def _metric(frame: pd.DataFrame | None, strategy: str, metric: str) -> float | None:
    if frame is None or frame.empty or strategy not in frame.index or metric not in frame.columns:
        return None
    return as_float(frame.loc[strategy, metric])


def _compare(ml: float | None, hist: float | None) -> str | None:
    """"lower" / "higher" / "about the same" after rounding to 2 decimals (as displayed)."""
    if ml is None or hist is None:
        return None
    if round(ml, 2) == round(hist, 2):
        return "about the same"
    return "higher" if ml > hist else "lower"


def backtest_sentence(result: "ResearchResult") -> str:
    """How the two volatility-targeting rules did in this run's backtest (net Sharpe ratios)."""
    bt = result.backtest
    if bt is None:
        if is_basic(result):
            return (f"A basic analysis has no backtest, so there is no record of how this rule did for "
                    f"{result.ticker}.")
        return ("This short-history analysis has no backtest (too few out-of-sample forecasts), so there is no "
                f"record of how the rule did for {result.ticker}.")
    net = bt.metrics_net
    ml, hist = _metric(net, "vt_ml", "sharpe"), _metric(net, "vt_hist", "sharpe")
    word = _compare(ml, hist)
    if word is None:
        return "This run's backtest could not compare the two sizing rules (one of them has no results)."
    where = f"In this run's backtest ({fmt_date(bt.start)} to {fmt_date(bt.end)}, net of illustrative costs)"
    if word == "about the same":
        text = (f"{where}, sizing with the model's forecast gave about the same Sharpe ratio (return per unit of "
                f"risk) as sizing with historical volatility: {fmt_num(ml)} vs {fmt_num(hist)}.")
    else:
        text = (f"{where}, sizing with the model's forecast gave a {word} Sharpe ratio (return per unit of risk) "
                f"than sizing with historical volatility: {fmt_num(ml)} vs {fmt_num(hist)}.")
    h_ml, h_hist = _metric(bt.metrics_holdout, "vt_ml", "sharpe"), _metric(bt.metrics_holdout, "vt_hist", "sharpe")
    h_word = _compare(h_ml, h_hist)
    if h_word is not None:
        text += (f" In the final test period (from {fmt_date(bt.holdout_start)}) it was {h_word}: "
                 f"{fmt_num(h_ml)} vs {fmt_num(h_hist)}.")
    return text + " This is one simulated path with no significance test, not live trading."


# ---------------------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------------------
def _latest_close(prices: pd.DataFrame) -> float | None:
    if prices is None or prices.empty or "raw_close" not in prices.columns:
        return None
    return as_float(prices["raw_close"].iloc[-1])


def _horizon(result: "ResearchResult", horizon: int | None) -> int:
    h = int(result.config.horizon if horizon is None else horizon)
    if is_basic(result):
        moves = result.basic.typical_moves if getattr(result, "basic", None) is not None else {}
        if h not in moves:
            raise KeyError(f"horizon {h} is not available in this basic analysis (available: {sorted(moves)})")
        return h
    if h not in result.forecasts or h not in result.evaluations:
        raise KeyError(f"horizon {h} was not computed in this run (available: {sorted(result.forecasts)})")
    return h


def _sessions(result: "ResearchResult") -> int:
    return int(tier_info_of(result).get("sessions") or len(result.prices))


def _basic_outlook(result: "ResearchResult") -> Outlook:
    """Basic analysis: the simple EWMA estimate against the stock's own (short) volatility history."""
    b = result.basic
    history = b.vol_history
    point = as_float(b.ewma_vol)
    trailing = as_float(b.realized_vol.get(TRAILING_WINDOW))
    p_point, p_trailing = as_float(b.ewma_percentile), as_float(b.rv20_percentile)
    start = _iso(b.vol_history_start)
    level = classify_vol_level(p_point)
    label = vol_level_label(level)
    sentence = f"Simple estimate (EWMA) of volatility: {_pct(point)} a year. It is not a forecast from a tested model."
    if level is not None:
        sentence += (f" That is {label.lower()} for {result.ticker} compared with its own short history: above "
                     f"{_percentile_text(p_point)} of its {fmt_int(len(history))} {TRAILING_WINDOW}-day volatility "
                     f"readings since {start} (typical level {_pct(b.median_vol)} a year).")
    if trailing is not None:
        sentence += f" Over the last {TRAILING_WINDOW} trading days it was {_pct(trailing)} a year."
    return Outlook(level=level or "normal", label=label, forecast_vol=point, lower=None, upper=None, coverage=None,
                   trailing_vol_20=trailing, long_run_median_vol=as_float(b.median_vol),
                   forecast_percentile=p_point, trailing_percentile=p_trailing, history_start=start,
                   sentence=sentence, source="ewma", source_label=SOURCE_LABELS["ewma"])


def build_outlook(result: "ResearchResult", horizon: int | None = None) -> Outlook:
    h = _horizon(result, horizon)
    if is_basic(result):
        return _basic_outlook(result)
    latest = result.forecasts[h].latest
    history = vol_history(result.features)
    point = as_float(latest.point)
    trailing = as_float(history.iloc[-1]) if len(history) else None
    p_forecast = percentile_below(point, history)
    p_trailing = percentile_below(trailing, history)
    median = float(np.median(history.to_numpy())) if len(history) else None
    start = _iso(history.index[0]) if len(history) else None
    level = classify_vol_level(p_forecast)
    label = vol_level_label(level)
    sentence = (f"Forecast for the next {h} trading days: {_pct(point)} a year "
                f"({_pct(latest.coverage, 0)} range {_pct(latest.lower)} to {_pct(latest.upper)}).")
    if level is not None:
        sentence += (f" That is {label.lower()} for {result.ticker}: above {_percentile_text(p_forecast)} of its "
                     f"{TRAILING_WINDOW}-day volatility readings since {start} (typical level {_pct(median)} a year).")
    if trailing is not None:
        sentence += f" Over the last {TRAILING_WINDOW} trading days it was {_pct(trailing)} a year."
    if point_outside_range(latest):
        sentence += f" {POINT_OUTSIDE_RANGE_NOTE}"
    return Outlook(level=level or "normal", label=label, forecast_vol=point, lower=as_float(latest.lower),
                   upper=as_float(latest.upper), coverage=as_float(latest.coverage), trailing_vol_20=trailing,
                   long_run_median_vol=median, forecast_percentile=p_forecast, trailing_percentile=p_trailing,
                   history_start=start, sentence=sentence, source="ml", source_label=SOURCE_LABELS["ml"])


def _basic_expected_move(result: "ResearchResult", h: int) -> ExpectedMove:
    """Basic analysis: the one-standard-deviation move implied by the EWMA estimate (no interval)."""
    b = result.basic
    synthetic, currency = bool(result.is_synthetic), listing_currency(result)
    m = expected_move(b.ewma_vol, None, None, h, _latest_close(result.prices))
    money = (f" (about ±{_money(m['price_move'], synthetic, currency)})"
             if m["price_move"] is not None else "")
    sentence = (f"A typical move over the next {h} trading days is about {_pm_pct(m['sigma_pct'])}{money}, in either "
                "direction, based on the simple EWMA estimate.")
    caveat = ("This is the size of a move, not its direction. It is one standard deviation from a simple estimate "
              "(EWMA), not a forecast from a tested model, so there is no forecast range. Real returns have fat "
              "tails, so larger moves happen more often than a normal curve suggests.")
    asym = asymmetric_move_note(m["sigma_pct"], UNIT_SPACE)
    if asym:
        caveat += f" {asym}"
    return ExpectedMove(horizon=h, sentence=sentence, caveat=caveat, **m)


def build_expected_move(result: "ResearchResult", horizon: int | None = None) -> ExpectedMove:
    h = _horizon(result, horizon)
    if is_basic(result):
        return _basic_expected_move(result, h)
    latest = result.forecasts[h].latest
    synthetic, currency = bool(result.is_synthetic), listing_currency(result)
    m = expected_move(latest.point, latest.lower, latest.upper, h, _latest_close(result.prices))
    money = f" (about ±{_money(m['price_move'], synthetic, currency)})" if m["price_move"] is not None else ""
    sentence = (f"A typical move over the next {h} trading days is about {_pm_pct(m['sigma_pct'])}{money}, "
                "in either direction.")
    caveat = ("This is the size of a move, not its direction. It is one standard deviation: real returns have fat "
              "tails, so larger moves happen more often than a normal curve suggests. It also rests on a forecast "
              f"that can be wrong: across the forecast's {_pct(latest.coverage, 0)} range, a typical move is about "
              f"{_pm_pct(m['low_pct'])} to {_pm_pct(m['high_pct'])}.")
    asym = asymmetric_move_note(m["sigma_pct"], UNIT_SPACE)
    if asym:
        caveat += f" {asym}"
    return ExpectedMove(horizon=h, sentence=sentence, caveat=caveat, **m)


def build_evidence(result: "ResearchResult", horizon: int | None = None) -> Evidence:
    h = _horizon(result, horizon)
    if is_basic(result):
        req = (tier_info_of(result).get("requirements") or {}).get("short")
        sentence = (f"{basic_reason(result)}, so there is no evidence either way: the numbers here are simple "
                    "estimates, not forecasts from a tested model.")
        details = ["A basic analysis has no model and no final test period (holdout)."]
        if req:
            details.append(f"A tested model needs about {fmt_int(req)} usable daily sessions; {result.ticker} has "
                           f"{fmt_int(_sessions(result))} (since {fmt_date(tier_info_of(result).get('first_session'))}).")
        return Evidence(grade="unavailable", label=EVIDENCE_LABELS["unavailable"], sentence=sentence, details=details)
    ev = evidence_summary(baseline_comparisons(result, h, "holdout"), baseline_comparisons(result, h, "dev"))
    if is_short(result):
        n = next((c.n for c in baseline_comparisons(result, h, "holdout") if c.n > 0), 0)
        extra = (f" Short history: only {fmt_int(n)} test points, so this evidence is less reliable than in a full "
                 "analysis." if n else " Short history: fewer test points, so this evidence is less reliable.")
        ev = Evidence(grade=ev.grade, label=ev.label, sentence=ev.sentence + extra,
                      details=[*ev.details, "This is a short-history analysis: smaller training, calibration and "
                                            "test windows and no tuning."])
    return ev


def _basic_sizing(result: "ResearchResult") -> Sizing:
    """Basic analysis: only the historical-volatility rule (there is no tested model forecast)."""
    cfg = result.config.backtest
    target, cap = float(cfg.target_vol), float(cfg.max_weight)
    b = result.basic
    hist = as_float(b.hist_vol)
    w_hist = rule_weight(target, hist, cap)
    implied = (f" With a {_pct(target, 0)} target it implies a position of about {_pct(w_hist, 0)} of the account "
               f"using recent {b.hist_vol_window}-day historical volatility ({_pct(hist)} a year)."
               if w_hist is not None else " It gives no size here because the volatility input is missing.")
    sentence = (f"The volatility-targeting rule sizes the position as target volatility ÷ volatility, capped at "
                f"{_pct(cap, 0)} of the account (no leverage).{implied} A basic analysis has no model forecast, so "
                "only the historical-volatility rule is shown.")
    caveat = ("This is what the volatility-targeting rule implies: a mechanical rule output, not a recommendation. "
              "It ignores your costs, taxes, other positions and risk limits.")
    return Sizing(target_vol=target, max_weight=cap, forecast_vol=None, hist_vol=hist, ml_weight=None,
                  hist_weight=w_hist, last_close=_latest_close(result.prices), sentence=sentence, caveat=caveat,
                  backtest_sentence=backtest_sentence(result))


def build_sizing(result: "ResearchResult") -> Sizing:
    if is_basic(result):
        return _basic_sizing(result)
    cfg = result.config.backtest
    target, cap = float(cfg.target_vol), float(cfg.max_weight)
    h = BACKTEST_HORIZON if BACKTEST_HORIZON in result.forecasts else int(result.config.horizon)
    latest = result.forecasts[h].latest
    vol, hist = as_float(latest.point), as_float(latest.hist_vol)
    w_ml, w_hist = rule_weight(target, vol, cap), rule_weight(target, hist, cap)
    close = _latest_close(result.prices)
    parts = []
    if w_ml is not None:
        parts.append(f"about {_pct(w_ml, 0)} of the account using the model's {h}-day forecast ({_pct(vol)} a year)")
    if w_hist is not None:
        parts.append(f"about {_pct(w_hist, 0)}{'' if parts else ' of the account'} using recent "
                     f"{TRAILING_WINDOW}-day historical volatility ({_pct(hist)} a year)")
    implied = (f" With a {_pct(target, 0)} target it implies a position of " + ", or ".join(parts) + "."
               if parts else " It gives no size here because the volatility inputs are missing.")
    sentence = (f"The volatility-targeting rule sizes the position as target volatility ÷ forecast volatility, "
                f"capped at {_pct(cap, 0)} of the account (no leverage).{implied}")
    caveat = ("This is what the volatility-targeting rule implies: a mechanical rule output, not a recommendation. "
              "It ignores your costs, taxes, other positions and risk limits.")
    return Sizing(target_vol=target, max_weight=cap, forecast_vol=vol, hist_vol=hist, ml_weight=w_ml,
                  hist_weight=w_hist, last_close=close, sentence=sentence, caveat=caveat,
                  backtest_sentence=backtest_sentence(result))


EVIDENCE_CAVEATS: dict[str, str] = {
    "stronger": ("The model beat both simple forecasts on data it had not seen, but past accuracy does not "
                 "guarantee future accuracy."),
    "mixed": "The model was not clearly better than simple forecasts on data it had not seen.",
    "weak": "On data it had not seen, the model was no better than a simple forecast.",
    "unavailable": "The model's accuracy could not be checked on data it had not seen in this run.",
}


def build_caveats(result: "ResearchResult", outlook: Outlook, evidence: Evidence, horizon: int) -> list[str]:
    """At most :data:`MAX_CAVEATS` short caveats, most important first (order from the brief).

    A short-history or basic analysis leads with its tier caveat.
    """
    last = fmt_date(result.last_session)
    if result.is_synthetic:
        eod = f"End-of-day data: the latest numbers use the simulated close of {last}; nothing here is a live price."
    else:
        eod = f"End-of-day data: the latest numbers use the close of {last}, not live prices."
    if is_basic(result):
        b = result.basic
        out = [f"Basic analysis: with only {fmt_int(_sessions(result))} sessions no model could be tested, so these "
               "are simple estimates (EWMA and historical volatility), not tested forecasts.", eod,
               (f"“Usual” here means usual for a short history ({fmt_int(len(b.vol_history))} readings since "
                f"{fmt_date(b.vol_history_start)})." if len(b.vol_history) else b.vol_history_note)]
        if result.is_synthetic:
            out.append("Synthetic demo data: simulated prices, not real market data.")
        out.append(f"This looks at {security_noun(result)} on its own; a typical move is a size, not a direction.")
        return out[:MAX_CAVEATS]
    uncertain = (f"Forecasts are uncertain: the {_pct(outlook.coverage, 0)} range for the next {horizon} trading days "
                 f"is {_pct(outlook.lower)} to {_pct(outlook.upper)} a year, and actual volatility can land outside it.")
    if is_short(result):
        # the tier caveat leads and carries the evidence caveat, so the synthetic label always fits
        out = [f"Short-history analysis: {result.ticker} has {fmt_int(_sessions(result))} sessions, so the model was "
               f"tested on fewer points and its results are less reliable than a full analysis. "
               f"{EVIDENCE_CAVEATS[evidence.grade]}", eod, uncertain]
    else:
        out = [eod, EVIDENCE_CAVEATS[evidence.grade], uncertain]
    if result.is_synthetic:
        out.append("Synthetic demo data: simulated prices, not real market data.")
    out.append(f"This looks at {security_noun(result)} on its own, and a backtest is a simulation, not live trading.")
    return out[:MAX_CAVEATS]


#: The provider's instrument types with a plainer noun than "security" (``DataMeta.instrument_type``).
INSTRUMENT_NOUNS: dict[str, str] = {"EQUITY": "one stock", "ETF": "one ETF", "MUTUALFUND": "one fund"}


def security_noun(result: "ResearchResult") -> str:
    """"one stock", "one ETF", "one fund" or "one security" (synthetic data and unknown types)."""
    if result.is_synthetic:
        return "one security"
    kind = str(getattr(result.data_meta, "instrument_type", None) or "").strip().upper()
    return INSTRUMENT_NOUNS.get(kind, "one security")


def data_note(result: "ResearchResult") -> str:
    last = fmt_date(result.last_session)
    if result.is_synthetic:
        return (f"Synthetic demo data: simulated end-of-day prices up to {last}. Not real market data and not live "
                "prices. Research and education only, not investment advice.")
    provider = PROVIDER_NAMES.get(str(result.data_meta.provider), str(result.data_meta.provider))
    return (f"End-of-day data from {provider}: the last session is {last}. These are not live "
            "prices. Research and education only, not investment advice.")


def headline(result: "ResearchResult", outlook: Outlook, move: ExpectedMove, evidence: Evidence) -> str:
    ticker = result.ticker
    level_text = ""
    if outlook.forecast_percentile is not None:
        level_text = f", {outlook.label.lower()} for {ticker}"
    grade_word = {"stronger": "stronger", "mixed": "mixed", "weak": "weak", "unavailable": "not available"}[
        evidence.grade]
    if is_basic(result):
        if outlook.forecast_percentile is not None:
            level_text = f", {outlook.label.lower()} for {ticker} compared with its short history"
        return (f"{_ticker_label(ticker, bool(result.is_synthetic))}: a simple estimate (EWMA) puts volatility at "
                f"{_pct(outlook.forecast_vol)} a year{level_text}, which means a typical move of about "
                f"{_pm_pct(move.sigma_pct)} over the next {move.horizon} trading days. Basic analysis: no model "
                f"could be tested with {fmt_int(_sessions(result))} sessions.")
    text = (f"{_ticker_label(ticker, bool(result.is_synthetic))}: volatility over the next {move.horizon} trading days "
            f"is forecast at {_pct(outlook.forecast_vol)} a year{level_text}, which means a typical move of about "
            f"{_pm_pct(move.sigma_pct)}. Evidence that the model beats simple forecasts: {grade_word}.")
    if is_short(result):
        text += " Short-history analysis: fewer test points, so less reliable."
    return text


def build_glance(result: "ResearchResult", horizon: int | None = None) -> Glance:
    """The complete trader-facing summary of ``result`` for ``horizon`` (default: the run's horizon)."""
    h = _horizon(result, horizon)
    outlook = build_outlook(result, h)
    move = build_expected_move(result, h)
    evidence = build_evidence(result, h)
    return Glance(
        ticker=result.ticker,
        is_synthetic=bool(result.is_synthetic),
        last_session=fmt_date(result.last_session),
        horizon=h,
        headline=headline(result, outlook, move, evidence),
        outlook=outlook,
        expected_move=move,
        regime=regime_summary(result),
        evidence=evidence,
        sizing=build_sizing(result),
        caveats=build_caveats(result, outlook, evidence, h),
        data_note=data_note(result),
        tier=tier_of(result),
        currency=listing_currency(result),
    )


__all__ = [
    "BANNED_PHRASES",
    "EVIDENCE_GRADES",
    "EVIDENCE_LABELS",
    "SOURCE_LABELS",
    "Evidence",
    "ExpectedMove",
    "Glance",
    "Outlook",
    "RegimeSummary",
    "Sizing",
    "VOL_LEVEL_LABELS",
    "assert_no_trading_instructions",
    "backtest_sentence",
    "build_glance",
    "classify_vol_level",
    "direction_flips",
    "evidence_summary",
    "expected_move",
    "find_trading_instructions",
    "glance_texts",
    "grade_evidence",
    "percentile_below",
    "position_example",
    "regime_plain",
    "rule_weight",
    "security_noun",
    "vol_history",
]
