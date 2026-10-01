"""Readable, characteristic-derived descriptions for Gaussian-mixture market regimes.

A regime state is a cluster found by a Gaussian mixture model (see ``src.regimes.gmm``). The
descriptions produced here are *summaries of the training-period characteristics* of the
sessions assigned to a state; they are not predetermined narratives, they carry no claim about
future returns, and they are recomputed from each fit's own training rows only. Every displayed
description keeps the numeric state id (``format_state(2, "Low-vol uptrend") == "S2 · Low-vol
uptrend"``), and :func:`label_states` records the numbers behind every word (``rationale``).

Notation
--------
For one fit, the *training rows* are the sessions the mixture was fitted on. For training row
``i`` let ``v_i = exp(log_rv_20_i)`` (annualised trailing 20-session realised volatility,
decimal). For a state ``s`` let ``A_s`` be the training rows whose posterior argmax is ``s``; the
state's *profile* is the mean over ``A_s`` of ``v`` (``ann_vol``), ``mom_20``, ``mom_60``,
``efficiency_60`` and ``drawdown_252``. Percentile cut points are ``numpy.quantile`` (linear
interpolation) over *all* training rows of the fit.

Description = ``"<volatility word> <direction>"`` + optional qualifiers
----------------------------------------------------------------------
1. **Volatility word** (relative to this asset's own training history). With cut points
   ``c20, c40, c60, c80`` = the 20th/40th/60th/80th percentiles of ``v`` over the training rows:
   ``ann_vol < c20`` "Very low-vol"; ``c20 <= ann_vol < c40`` "Low-vol";
   ``c40 <= ann_vol <= c60`` "Moderate-vol"; ``c60 < ann_vol <= c80`` "Elevated-vol";
   ``ann_vol > c80`` "High-vol" (values exactly on a cut point go to the bin nearer the middle).
   Because the words are relative, "Low-vol" for a volatile stock can be a higher number than
   "High-vol" for an index; the cut points are exposed so the UI can show them. A state mean
   averages many sessions and is pulled towards the middle of the row distribution, so the outer
   bins are used only for states whose sessions are concentrated in the tails.
2. **Direction** from the annualised mean 60-session log momentum ``a = mean(mom_60) * 252/60``
   (fixed thresholds, identical for every ticker and refit, chosen a priori, not tuned):
   ``a > +25%`` "strong uptrend"; ``+8% < a <= +25%`` "uptrend"; ``-8% <= a <= +8%`` "sideways";
   ``-25% <= a < -8%`` "downtrend"; ``a < -25%`` "strong downtrend".
   Justification: 8% a year is about the size of a typical long-run annual stock-index return, so
   "uptrend"/"downtrend" means the sessions' trailing 60-session moves averaged at least that pace
   (about +/-1.9% per 60 sessions); 25% a year (about +/-6% per 60 sessions) is roughly three
   times that bound and marks "strong". These describe *past* (trailing) moves, not forecasts.
3. **Efficiency qualifier** (relative): with ``e25, e75`` the 25th/75th percentiles of
   ``efficiency_60`` over the training rows, ``mean(efficiency_60) > e75`` adds
   "persistent trend" (or "directional swings" when the direction is "sideways", i.e. the
   sessions moved efficiently but not on average in one direction) and
   ``mean(efficiency_60) < e25`` adds "choppy". The efficiency ratio's typical level depends on
   the asset's noise (about 0.1 for a driftless random walk over 60 sessions), hence the relative
   rule.
4. **Drawdown qualifier** (absolute): ``mean(drawdown_252) < -15%`` adds "in drawdown";
   ``mean(drawdown_252) > -3%`` adds "near highs".

Qualifiers are appended in that order, comma-separated, e.g.
``"Low-vol strong uptrend, persistent trend, near highs"``.

Distinguishing states that would share a description
----------------------------------------------------
States whose descriptions are identical are separated by the profile characteristic with the
largest *standardised* difference ``|mean_a - mean_b| / sd`` where ``sd`` is the population
standard deviation of that characteristic over the fit's training rows (for ``ann_vol`` the sd of
``v``). Candidates, in tie-break order: ``ann_vol``, ``mom_60``, ``drawdown_252``,
``efficiency_60``, ``mom_20``. For a group of two states the higher one gets e.g.
"higher momentum than S3" and the other "lower momentum than S1". A larger group is split at the
largest standardised gap between consecutive states (over all characteristics) into a higher and
a lower subgroup, each phrased relative to the other subgroup, and each subgroup is split again
the same way. Only when no characteristic differs by at least :data:`MIN_SEPARATION_SD`
(0.25 training standard deviations) are the states treated as practically identical, and the id
is appended instead (``"Moderate-vol uptrend (S3)"``); :func:`format_state` drops that suffix
because it already prefixes the id.
"""

from __future__ import annotations

import logging
import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from src.config import TRADING_DAYS

logger = logging.getLogger(__name__)

MOMENTUM_WINDOW: int = 60
"""Look-back (sessions) of the ``mom_60`` feature used for the direction word."""

MOMENTUM_ANNUALIZATION: float = TRADING_DAYS / MOMENTUM_WINDOW
"""``252 / 60 = 4.2``: factor turning a mean 60-session log momentum into an annual rate."""

VOL_PERCENTILE_EDGES: tuple[float, float, float, float] = (20.0, 40.0, 60.0, 80.0)
"""Training-row percentiles of annualised vol that separate the five volatility words."""

VOL_LEVELS: tuple[str, str, str, str, str] = (
    "Very low-vol", "Low-vol", "Moderate-vol", "Elevated-vol", "High-vol",
)

TREND_THRESHOLD_ANNUAL: float = 0.08
"""Annualised mean ``mom_60`` above +8% -> "uptrend", below -8% -> "downtrend"."""

STRONG_TREND_THRESHOLD_ANNUAL: float = 0.25
"""Annualised mean ``mom_60`` above +25% -> "strong uptrend", below -25% -> "strong downtrend"."""

TREND_WORDS: tuple[str, str, str, str, str] = (
    "strong downtrend", "downtrend", "sideways", "uptrend", "strong uptrend",
)

DRAWDOWN_THRESHOLD: float = -0.15
"""Mean ``drawdown_252`` below -15% -> "in drawdown"."""

NEAR_HIGH_THRESHOLD: float = -0.03
"""Mean ``drawdown_252`` above -3% -> "near highs"."""

EFFICIENCY_PERCENTILE_EDGES: tuple[float, float] = (25.0, 75.0)
"""Training-row percentiles of ``efficiency_60`` below/above which "choppy"/"persistent trend" apply."""

MIN_SEPARATION_SD: float = 0.25
"""Smallest standardised difference (training sds) that is phrased as a comparative qualifier."""

IN_DRAWDOWN: str = "in drawdown"
NEAR_HIGHS: str = "near highs"
PERSISTENT_TREND: str = "persistent trend"
DIRECTIONAL_SWINGS: str = "directional swings"
CHOPPY: str = "choppy"

CHARACTERISTICS: tuple[str, ...] = ("ann_vol", "mom_60", "drawdown_252", "efficiency_60", "mom_20")
"""Profile characteristics used to separate states with identical descriptions (tie-break order)."""

CHARACTERISTIC_NAMES: dict[str, str] = {
    "ann_vol": "annualised 20-session realised volatility",
    "mom_60": "60-session momentum",
    "drawdown_252": "drawdown from the 252-session high",
    "efficiency_60": "60-session trend efficiency",
    "mom_20": "20-session momentum",
}

COMPARATIVE_PHRASES: dict[str, tuple[str, str]] = {
    "ann_vol": ("higher vol", "lower vol"),
    "mom_60": ("higher momentum", "lower momentum"),
    "drawdown_252": ("shallower drawdown", "deeper drawdown"),
    "efficiency_60": ("more persistent trend", "choppier"),
    "mom_20": ("higher recent momentum", "lower recent momentum"),
}
"""``(phrase for the higher mean, phrase for the lower mean)`` per characteristic."""

EMPTY_STATE_LABEL: str = "Unpopulated state (no training sessions assigned)"
STATE_SEPARATOR: str = " · "

REGIME_DISCLAIMER: str = (
    "Regime membership probabilities are posterior probabilities within the fitted Gaussian "
    "mixture model: the model's relative weighting of its estimated clusters for a session's "
    "trailing features. They always sum to 100%, even for an unusual session that resembles no "
    "cluster well, and values near 0% or 100% are common because they ignore the uncertainty "
    "in the estimated model; they are not a calibrated measure of how reliable the "
    "classification is. They are not probabilities of profit, not probabilities of future "
    "price direction, and not probabilities that the state will persist. State descriptions "
    "summarise the training-period averages of the sessions assigned to each cluster; they "
    "are statistical groupings, not economic facts, and they can change when the model is "
    "refitted."
)

RETROSPECTIVE_LABEL: str = (
    "RETROSPECTIVE (in-sample): posteriors from one mixture fitted on the full sample, so every "
    "historical session is classified by a model that had already seen later data. Not an "
    "out-of-sample result; use the causal walk-forward assignments for historical analysis."
)

_REQUIRED_STATS: tuple[str, ...] = ("ann_vol", "mom_60", "drawdown_252", "efficiency_60")


def state_column(state_id: int) -> str:
    """Column name used for a state's posterior probability: ``1 -> "S1"``."""
    return f"S{int(state_id)}"


def parse_state_id(value: int | str) -> int:
    """Inverse of :func:`state_column`; accepts ``2``, ``"2"`` or ``"S2"``."""
    if isinstance(value, str):
        text = value.strip()
        if text[:1] in ("S", "s"):
            text = text[1:]
        return int(text)
    return int(value)


class StateKeyDict(dict):
    """A plain ``dict`` keyed by state ids that also accepts the other spelling on lookup.

    Keys are stored in one canonical form, either int ids ``1..k`` (``labels``, ``avg_duration``)
    or column names ``"S1".."Sk"`` (``current["probabilities"]``). Lookups with ``d[key]``,
    ``d.get(key)`` and ``key in d`` also accept ``2``, ``"2"``, ``"S2"`` or ``numpy.int64(2)``
    for the same state. Iteration, ``len``, equality, pickling and JSON serialisation are those
    of the underlying ``dict``, so iteration yields the canonical keys only.

    Why: the contract writes ``current["probabilities"]`` as ``{state: p}``, which can mean
    either key type, so consumers written against either reading keep working.
    """

    @staticmethod
    def _alternatives(key: object) -> tuple[object, ...]:
        """``(id, "S<id>")`` for an integral id or an ``"S<id>"``/``"<id>"`` string, else ``()``."""
        if isinstance(key, bool):
            return ()
        if isinstance(key, (int, np.integer)):
            sid = int(key)
        elif isinstance(key, str):
            text = key.strip()
            text = text[1:] if text[:1] in ("S", "s") else text
            if not text.isdigit():
                return ()
            sid = int(text)
        else:
            return ()
        return (sid, state_column(sid))

    def __missing__(self, key: object) -> object:
        for alt in self._alternatives(key):
            if dict.__contains__(self, alt):
                return dict.__getitem__(self, alt)
        raise KeyError(key)

    def __contains__(self, key: object) -> bool:
        if dict.__contains__(self, key):
            return True
        return any(dict.__contains__(self, alt) for alt in self._alternatives(key))

    def get(self, key: object, default: object = None) -> object:
        try:
            return self[key]
        except KeyError:
            return default


# --------------------------------------------------------------------------------------
# Training-period distribution: cut points and standard deviations
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class LabelThresholds:
    """Training-period numbers one fit's labelling rule uses (see the module docstring).

    ``vol_cut_points``: the 20/40/60/80th percentiles of annualised vol over the training rows.
    ``efficiency_cut_points``: the 25/75th percentiles of ``efficiency_60``.
    ``characteristic_sd``: population sd over the training rows of each profile characteristic
    (``ann_vol`` = the rows' annualised vol), used to standardise differences between states.
    """

    vol_cut_points: tuple[float, float, float, float]
    efficiency_cut_points: tuple[float, float]
    characteristic_sd: Mapping[str, float] = field(default_factory=dict)
    n_train_rows: int = 0
    train_start: str | None = None
    train_end: str | None = None

    def to_dict(self) -> dict:
        """JSON-serialisable summary: every threshold, the fixed rule constants and the rules as text."""
        return {
            "source": "training rows of the fit that produced the descriptions",
            "n_train_rows": int(self.n_train_rows),
            "train_start": self.train_start,
            "train_end": self.train_end,
            "vol_percentile_edges": list(VOL_PERCENTILE_EDGES),
            "vol_cut_points": [float(x) for x in self.vol_cut_points],
            "vol_levels": list(VOL_LEVELS),
            "momentum_annualization": MOMENTUM_ANNUALIZATION,
            "trend_threshold_annual": TREND_THRESHOLD_ANNUAL,
            "strong_trend_threshold_annual": STRONG_TREND_THRESHOLD_ANNUAL,
            "trend_words": list(TREND_WORDS),
            "efficiency_percentile_edges": list(EFFICIENCY_PERCENTILE_EDGES),
            "efficiency_cut_points": [float(x) for x in self.efficiency_cut_points],
            "drawdown_threshold": DRAWDOWN_THRESHOLD,
            "near_high_threshold": NEAR_HIGH_THRESHOLD,
            "min_separation_sd": MIN_SEPARATION_SD,
            "characteristic_sd": {k: float(v) for k, v in self.characteristic_sd.items()},
            "rules": label_rules(self),
        }


def _finite(values: Iterable[float] | np.ndarray) -> np.ndarray:
    raw = values if hasattr(values, "__array__") else list(values)
    arr = np.asarray(raw, dtype=float).ravel()
    return arr[np.isfinite(arr)]


def percentile_cut_points(values: Iterable[float] | np.ndarray, percentiles: Sequence[float]) -> tuple[float, ...]:
    """``numpy.quantile`` (linear interpolation) of the finite ``values`` at ``percentiles`` (0-100)."""
    arr = _finite(values)
    if arr.size == 0:
        raise ValueError("percentile_cut_points needs at least one finite value")
    return tuple(float(x) for x in np.quantile(arr, np.asarray(percentiles, dtype=float) / 100.0))


def percentile_rank(value: float, values: Iterable[float] | np.ndarray) -> float:
    """Where ``value`` sits in ``values`` on the same scale as ``numpy.quantile`` (0-100).

    The inverse of the linear-interpolation quantile function: ``p`` with
    ``np.quantile(values, p / 100) == value`` (0 below the minimum, 100 above the maximum; for
    tied values one point of the tied interval). NaN if ``value`` is not finite.
    """
    if not math.isfinite(float(value)):
        return float("nan")
    arr = np.sort(_finite(values))
    if arr.size == 0:
        raise ValueError("percentile_rank needs at least one finite value")
    if arr.size == 1:
        return 0.0 if value < arr[0] else (100.0 if value > arr[0] else 50.0)
    return 100.0 * float(np.interp(float(value), arr, np.linspace(0.0, 1.0, arr.size)))


def compute_label_thresholds(train: pd.DataFrame) -> LabelThresholds:
    """Cut points and standard deviations of one fit's training rows.

    ``train`` holds the regime features (``log_rv_20, mom_20, mom_60, efficiency_60,
    drawdown_252``) of the training rows only; nothing else is read.
    """
    ann_vol_rows = np.exp(train["log_rv_20"].to_numpy(dtype=float))
    vol_cuts = percentile_cut_points(ann_vol_rows, VOL_PERCENTILE_EDGES)
    eff_cuts = percentile_cut_points(train["efficiency_60"].to_numpy(dtype=float), EFFICIENCY_PERCENTILE_EDGES)
    columns = {"ann_vol": ann_vol_rows}
    for name in CHARACTERISTICS:
        if name != "ann_vol" and name in train.columns:
            columns[name] = train[name].to_numpy(dtype=float)
    sd: dict[str, float] = {}
    for name in CHARACTERISTICS:
        arr = _finite(columns.get(name, np.array([])))
        sd[name] = float(np.std(arr)) if arr.size else float("nan")
    start = end = None
    if isinstance(train.index, pd.DatetimeIndex) and len(train.index):
        start = train.index[0].date().isoformat()
        end = train.index[-1].date().isoformat()
    return LabelThresholds(
        vol_cut_points=vol_cuts,  # type: ignore[arg-type]
        efficiency_cut_points=eff_cuts,  # type: ignore[arg-type]
        characteristic_sd=sd,
        n_train_rows=len(train),
        train_start=start,
        train_end=end,
    )


# --------------------------------------------------------------------------------------
# Single-state rules
# --------------------------------------------------------------------------------------
def classify_vol_level(ann_vol: float, cut_points: Sequence[float]) -> str:
    """Volatility word from the state's mean annualised vol and the four training cut points.

    ``< c20`` Very low; ``[c20, c40)`` Low; ``[c40, c60]`` Moderate; ``(c60, c80]`` Elevated;
    ``> c80`` High.
    """
    c20, c40, c60, c80 = (float(c) for c in cut_points)
    if ann_vol < c20:
        return VOL_LEVELS[0]
    if ann_vol < c40:
        return VOL_LEVELS[1]
    if ann_vol <= c60:
        return VOL_LEVELS[2]
    if ann_vol <= c80:
        return VOL_LEVELS[3]
    return VOL_LEVELS[4]


def annualized_momentum(mom: float, window: int = MOMENTUM_WINDOW, trading_days: int = TRADING_DAYS) -> float:
    """Annualise a ``window``-session log momentum: ``mom * trading_days / window``."""
    return float(mom) * trading_days / window


def trend_word(annual_momentum: float) -> str:
    """Direction word from an *annualised* momentum (thresholds +/-8% and +/-25%, strict)."""
    if annual_momentum > STRONG_TREND_THRESHOLD_ANNUAL:
        return TREND_WORDS[4]
    if annual_momentum > TREND_THRESHOLD_ANNUAL:
        return TREND_WORDS[3]
    if annual_momentum < -STRONG_TREND_THRESHOLD_ANNUAL:
        return TREND_WORDS[0]
    if annual_momentum < -TREND_THRESHOLD_ANNUAL:
        return TREND_WORDS[1]
    return TREND_WORDS[2]


def classify_trend(mom_60_mean: float) -> str:
    """Direction word from the mean 60-session log momentum, annualised with 252/60."""
    return trend_word(annualized_momentum(mom_60_mean))


def classify_efficiency(efficiency_60_mean: float, cut_points: Sequence[float], trend: str = "") -> str:
    """"persistent trend" (or "directional swings" if sideways) above ``e75``; "choppy" below ``e25``; else ``""``."""
    low, high = (float(c) for c in cut_points)
    if efficiency_60_mean > high:
        return DIRECTIONAL_SWINGS if trend == TREND_WORDS[2] else PERSISTENT_TREND
    if efficiency_60_mean < low:
        return CHOPPY
    return ""


def classify_drawdown(drawdown_252_mean: float) -> str:
    """"in drawdown" below -15%, "near highs" above -3%, otherwise ``""``."""
    if drawdown_252_mean < DRAWDOWN_THRESHOLD:
        return IN_DRAWDOWN
    if drawdown_252_mean > NEAR_HIGH_THRESHOLD:
        return NEAR_HIGHS
    return ""


def describe_state(
    ann_vol: float,
    mom_60_mean: float,
    drawdown_252_mean: float,
    efficiency_60_mean: float,
    thresholds: LabelThresholds,
) -> str:
    """Description of one state from its own training-period means (no comparison with others).

    ``"<vol word> <direction>[, <efficiency qualifier>][, <drawdown qualifier>]"``; returns
    :data:`EMPTY_STATE_LABEL` if any statistic is not finite (a state with no training rows).
    """
    stats = (ann_vol, mom_60_mean, drawdown_252_mean, efficiency_60_mean)
    if not all(math.isfinite(float(x)) for x in stats):
        return EMPTY_STATE_LABEL
    trend = classify_trend(mom_60_mean)
    parts = [f"{classify_vol_level(ann_vol, thresholds.vol_cut_points)} {trend}"]
    parts += [q for q in (classify_efficiency(efficiency_60_mean, thresholds.efficiency_cut_points, trend),
                          classify_drawdown(drawdown_252_mean)) if q]
    return ", ".join(parts)


# --------------------------------------------------------------------------------------
# Distinguishing states with identical descriptions
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Comparison:
    """One comparative qualifier: this state's mean ``characteristic`` is ``direction`` ("higher" or
    "lower") than that of ``others`` by at least ``std_gap`` training standard deviations."""

    characteristic: str
    direction: str
    others: tuple[int, ...]
    std_gap: float


def _join_ids(ids: Iterable[int]) -> str:
    names = [state_column(s) for s in sorted(set(ids))]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def comparison_text(comparisons: Sequence[Comparison]) -> str:
    """Render comparisons, merging those with the same characteristic and direction.

    ``[mom_60 higher than 1, mom_60 higher than 2]`` -> ``"higher momentum than S1 and S2"``.
    """
    merged: dict[tuple[str, str], set[int]] = {}
    for comp in comparisons:
        merged.setdefault((comp.characteristic, comp.direction), set()).update(comp.others)
    parts = []
    for (char, direction), others in merged.items():
        higher, lower = COMPARATIVE_PHRASES[char]
        parts.append(f"{higher if direction == 'higher' else lower} than {_join_ids(others)}")
    return ", ".join(parts)


def separate_states(
    group: Iterable[int],
    stats: Mapping[int, Mapping[str, float]],
    characteristic_sd: Mapping[str, float],
    min_sd: float = MIN_SEPARATION_SD,
) -> tuple[dict[int, list[Comparison]], set[int]]:
    """Comparative qualifiers that tell apart states sharing one description.

    Standardised means ``z_c(s) = stats[s][c] / sd_c``. The group is split at the largest gap
    between consecutive sorted ``z_c`` over all characteristics ``c`` (ties: earlier
    characteristic in :data:`CHARACTERISTICS`, then the lower split point); the upper part gets
    ``"higher"`` and the lower part ``"lower"`` relative to the other part, and both parts are
    split again. A (sub)group whose largest gap is below ``min_sd`` is practically identical:
    its states are returned in the second element (they get the id suffix).
    """
    members = sorted({int(s) for s in group})
    comparisons: dict[int, list[Comparison]] = {s: [] for s in members}
    identical: set[int] = set()
    z: dict[str, dict[int, float]] = {}
    for char in CHARACTERISTICS:
        sd = float(characteristic_sd.get(char, float("nan")))
        if not (math.isfinite(sd) and sd > 0):
            continue
        values = {s: float(stats[s].get(char, float("nan"))) / sd for s in members}
        if all(math.isfinite(v) for v in values.values()):
            z[char] = values
    pending: list[list[int]] = [members]
    while pending:
        current = pending.pop(0)
        if len(current) < 2:
            continue
        best: tuple[float, str, list[int], int] | None = None
        for char in CHARACTERISTICS:
            if char not in z:
                continue
            ordered = sorted(current, key=lambda s, zc=z[char]: (zc[s], s))
            for i in range(len(ordered) - 1):
                gap = z[char][ordered[i + 1]] - z[char][ordered[i]]
                if best is None or gap > best[0]:
                    best = (gap, char, ordered, i)
        if best is None or best[0] < min_sd:
            identical.update(current)
            continue
        gap, char, ordered, i = best
        low, high = ordered[: i + 1], ordered[i + 1 :]
        for s in high:
            comparisons[s].append(Comparison(char, "higher", tuple(low), float(gap)))
        for s in low:
            comparisons[s].append(Comparison(char, "lower", tuple(high), float(gap)))
        pending.extend([low, high])
    return comparisons, identical


def disambiguate_labels(labels: Mapping[int, str]) -> dict[int, str]:
    """Make descriptions unique by appending ``" (S<id>)"`` to every duplicated description."""
    counts = Counter(labels.values())
    out: dict[int, str] = {}
    for state_id, label in labels.items():
        sid = int(state_id)
        out[sid] = f"{label} ({state_column(sid)})" if counts[label] > 1 else label
    return out


# --------------------------------------------------------------------------------------
# All states of one fit
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class StateDescription:
    """Label of one state and the characteristics that support it.

    ``label`` is unique within the fit and has no ``"S<id> · "`` prefix (see :func:`format_state`);
    ``base_label`` is the description from the state's own characteristics before any comparison.
    """

    state_id: int
    label: str
    base_label: str
    vol_level: str = ""
    vol_pctile: float = float("nan")
    trend: str = ""
    mom_60_ann: float = float("nan")
    efficiency_level: str = ""
    efficiency_pctile: float = float("nan")
    drawdown_level: str = ""
    comparison: str = ""
    comparisons: tuple[Comparison, ...] = ()
    id_suffix: bool = False
    rationale: str = ""

    @property
    def qualifiers(self) -> str:
        """The single-state qualifiers, comma-separated (``""`` if none)."""
        return ", ".join(q for q in (self.efficiency_level, self.drawdown_level) if q)


def label_states(
    stats: Mapping[int, Mapping[str, float]],
    thresholds: LabelThresholds,
    vol_rows: Iterable[float] | np.ndarray | None = None,
    efficiency_rows: Iterable[float] | np.ndarray | None = None,
) -> dict[int, StateDescription]:
    """Unique, characteristic-derived descriptions for every state of one fit.

    ``stats[s]`` holds the state's training means (``ann_vol, mom_60, drawdown_252,
    efficiency_60``, optionally ``mom_20``); NaN statistics mark an unpopulated state.
    ``vol_rows`` / ``efficiency_rows`` (the training rows' annualised vol and efficiency) are only
    used for the displayed percentile ranks; the words use the cut points in ``thresholds``.
    The result does not depend on the order of ``stats``.
    """
    ids = sorted(int(s) for s in stats)
    base: dict[int, str] = {}
    for sid in ids:
        st = stats[sid]
        base[sid] = describe_state(*(float(st.get(k, float("nan"))) for k in _REQUIRED_STATS), thresholds)

    comparisons: dict[int, list[Comparison]] = {sid: [] for sid in ids}
    id_suffix: set[int] = set()
    groups: dict[str, list[int]] = {}
    for sid in ids:
        groups.setdefault(base[sid], []).append(sid)
    for text, members in groups.items():
        if len(members) < 2:
            continue
        if text == EMPTY_STATE_LABEL:
            id_suffix.update(members)
            continue
        found, identical = separate_states(members, {s: stats[s] for s in members}, thresholds.characteristic_sd)
        for sid, comps in found.items():
            comparisons[sid].extend(comps)
        id_suffix.update(identical)

    labels: dict[int, str] = {}
    for sid in ids:
        text = base[sid]
        comp = comparison_text(comparisons[sid])
        if comp:
            text = f"{text}, {comp}"
        if sid in id_suffix:
            text = f"{text} ({state_column(sid)})"
        labels[sid] = text
    if len(set(labels.values())) < len(labels):  # defensive: the rules above should make this unreachable
        logger.warning("Regime descriptions were not unique after comparison; appending state ids.")
        labels = disambiguate_labels(labels)

    vol_arr = None if vol_rows is None else _finite(vol_rows)
    eff_arr = None if efficiency_rows is None else _finite(efficiency_rows)
    out: dict[int, StateDescription] = {}
    for sid in ids:
        st = stats[sid]
        if base[sid] == EMPTY_STATE_LABEL:
            out[sid] = StateDescription(
                state_id=sid, label=labels[sid], base_label=base[sid], id_suffix=sid in id_suffix,
                rationale="No training session of this fit has this state as its most likely state, so it "
                          "has no profile and no description.",
            )
            continue
        ann_vol, mom_60 = float(st["ann_vol"]), float(st["mom_60"])
        eff, dd = float(st["efficiency_60"]), float(st["drawdown_252"])
        trend = classify_trend(mom_60)
        desc = StateDescription(
            state_id=sid,
            label=labels[sid],
            base_label=base[sid],
            vol_level=classify_vol_level(ann_vol, thresholds.vol_cut_points),
            vol_pctile=percentile_rank(ann_vol, vol_arr) if vol_arr is not None and vol_arr.size else float("nan"),
            trend=trend,
            mom_60_ann=annualized_momentum(mom_60),
            efficiency_level=classify_efficiency(eff, thresholds.efficiency_cut_points, trend),
            efficiency_pctile=percentile_rank(eff, eff_arr) if eff_arr is not None and eff_arr.size else float("nan"),
            drawdown_level=classify_drawdown(dd),
            comparison=comparison_text(comparisons[sid]),
            comparisons=tuple(comparisons[sid]),
            id_suffix=sid in id_suffix,
        )
        shared = [s for s in groups[base[sid]] if s != sid]
        out[sid] = _with_rationale(desc, st, thresholds, shared)
    return out


# --------------------------------------------------------------------------------------
# Explanations for the UI / report
# --------------------------------------------------------------------------------------
def _pct(x: float, digits: int = 1) -> str:
    return f"{100.0 * x:.{digits}f}%"


def _signed_pct(x: float, digits: int = 1) -> str:
    return f"{100.0 * x:+.{digits}f}%"


def _vol_bin_text(level: str, cuts: Sequence[float]) -> str:
    c20, c40, c60, c80 = cuts
    return {
        VOL_LEVELS[0]: f"below the training 20th percentile, {_pct(c20)}",
        VOL_LEVELS[1]: f"between the training 20th and 40th percentiles, {_pct(c20)} and {_pct(c40)}",
        VOL_LEVELS[2]: f"between the training 40th and 60th percentiles, {_pct(c40)} and {_pct(c60)}",
        VOL_LEVELS[3]: f"between the training 60th and 80th percentiles, {_pct(c60)} and {_pct(c80)}",
        VOL_LEVELS[4]: f"above the training 80th percentile, {_pct(c80)}",
    }[level]


_UP, _STRONG_UP = _signed_pct(TREND_THRESHOLD_ANNUAL, 0), _signed_pct(STRONG_TREND_THRESHOLD_ANNUAL, 0)
_DOWN, _STRONG_DOWN = _signed_pct(-TREND_THRESHOLD_ANNUAL, 0), _signed_pct(-STRONG_TREND_THRESHOLD_ANNUAL, 0)
_TREND_RANGE_TEXT: dict[str, str] = {
    TREND_WORDS[4]: f"above {_STRONG_UP} a year",
    TREND_WORDS[3]: f"{_UP} to {_STRONG_UP} a year",
    TREND_WORDS[2]: f"{_DOWN} to {_UP} a year",
    TREND_WORDS[1]: f"{_STRONG_DOWN} to {_DOWN} a year",
    TREND_WORDS[0]: f"below {_STRONG_DOWN} a year",
}


def _with_rationale(
    desc: StateDescription, st: Mapping[str, float], thr: LabelThresholds, shared: Sequence[int]
) -> StateDescription:
    """Attach a plain-English account of the numbers behind every word of ``desc.label``."""
    ann_vol, mom_60 = float(st["ann_vol"]), float(st["mom_60"])
    eff, dd = float(st["efficiency_60"]), float(st["drawdown_252"])
    n = thr.n_train_rows
    rank = f" (percentile {desc.vol_pctile:.0f} of the {n} training sessions)" if math.isfinite(desc.vol_pctile) else ""
    parts = [
        f"Volatility: mean annualised 20-session realised vol {_pct(ann_vol)}{rank} -> {desc.vol_level} "
        f"({_vol_bin_text(desc.vol_level, thr.vol_cut_points)}; relative to this asset's own history).",
        f"Direction: mean 60-session log momentum {_signed_pct(mom_60)}, {_signed_pct(desc.mom_60_ann)} a year "
        f"(x252/60) -> {desc.trend} ({_TREND_RANGE_TEXT[desc.trend]}).",
    ]
    e25, e75 = thr.efficiency_cut_points
    eff_rank = f", percentile {desc.efficiency_pctile:.0f}" if math.isfinite(desc.efficiency_pctile) else ""
    if desc.efficiency_level == CHOPPY:
        eff_rule = f"below the 25th-percentile value {e25:.3f} -> \"{CHOPPY}\""
    elif desc.efficiency_level:
        eff_rule = f"above the 75th-percentile value {e75:.3f} -> \"{desc.efficiency_level}\""
    else:
        eff_rule = f"between the 25th- and 75th-percentile values {e25:.3f} and {e75:.3f}: no qualifier"
    parts.append(f"Trend efficiency: mean 60-session efficiency ratio {eff:.3f}{eff_rank} ({eff_rule}).")
    if desc.drawdown_level == IN_DRAWDOWN:
        dd_rule = f"below {_pct(DRAWDOWN_THRESHOLD, 0)} -> \"{IN_DRAWDOWN}\""
    elif desc.drawdown_level == NEAR_HIGHS:
        dd_rule = f"above {_pct(NEAR_HIGH_THRESHOLD, 0)} -> \"{NEAR_HIGHS}\""
    else:
        dd_rule = f"between {_pct(DRAWDOWN_THRESHOLD, 0)} and {_pct(NEAR_HIGH_THRESHOLD, 0)}: no qualifier"
    parts.append(f"Drawdown: mean distance below the 252-session high {_pct(dd)} ({dd_rule}).")
    if shared:
        parts.append(f"The same description \"{desc.base_label}\" also fits {_join_ids(shared)}.")
        for comp in desc.comparisons:
            if comp.characteristic == "drawdown_252":
                word = "shallower (closer to the high)" if comp.direction == "higher" else "deeper"
            else:
                word = comp.direction
            parts.append(
                f"Its mean {CHARACTERISTIC_NAMES[comp.characteristic]} is {word} than that of "
                f"{_join_ids(comp.others)} by at least {comp.std_gap:.2f} training standard deviations "
                "(the largest standardised difference among the profile characteristics)."
            )
        if desc.id_suffix:
            parts.append(
                f"No profile characteristic differs by {MIN_SEPARATION_SD:.2f} training standard deviations "
                "or more from the remaining state(s) with this description, so only the state id tells them apart."
            )
    return replace(desc, rationale=" ".join(parts))


def label_rules(thresholds: LabelThresholds) -> list[str]:
    """The labelling rules with this fit's numbers, one sentence per rule (for UI and report)."""
    c20, c40, c60, c80 = thresholds.vol_cut_points
    e25, e75 = thresholds.efficiency_cut_points
    return [
        "Volatility word: the state's mean annualised 20-session realised vol compared with this asset's "
        f"training sessions: below the 20th percentile ({_pct(c20)}) Very low-vol; 20th-40th "
        f"({_pct(c20)}-{_pct(c40)}) Low-vol; 40th-60th ({_pct(c40)}-{_pct(c60)}) Moderate-vol; 60th-80th "
        f"({_pct(c60)}-{_pct(c80)}) Elevated-vol; above the 80th ({_pct(c80)}) High-vol. Relative to this "
        "asset's own history, not an absolute scale.",
        "Direction: mean 60-session log momentum annualised with 252/60: "
        + "; ".join(f"{_TREND_RANGE_TEXT[w]} {w}" for w in reversed(TREND_WORDS))
        + ". Fixed thresholds describing past moves, not forecasts.",
        f"Trend efficiency: mean 60-session efficiency ratio above the training 75th percentile ({e75:.3f}) "
        f"adds \"{PERSISTENT_TREND}\" (\"{DIRECTIONAL_SWINGS}\" when sideways); below the 25th percentile "
        f"({e25:.3f}) adds \"{CHOPPY}\".",
        f"Drawdown: mean distance below the 252-session high under {_pct(DRAWDOWN_THRESHOLD, 0)} adds "
        f"\"{IN_DRAWDOWN}\"; above {_pct(NEAR_HIGH_THRESHOLD, 0)} adds \"{NEAR_HIGHS}\".",
        "States that would share a description get a comparative qualifier from the profile characteristic "
        "with the largest standardised difference (difference of means divided by the training standard "
        f"deviation), e.g. \"deeper drawdown than S3\"; only when no characteristic differs by "
        f"{MIN_SEPARATION_SD:.2f} standard deviations or more is the state id appended instead.",
    ]


def format_state(state_id: int | str, label: str | None) -> str:
    """Display string that always shows the state id: ``format_state(2, "Low-vol uptrend")``
    -> ``"S2 · Low-vol uptrend"``.

    A trailing ``" (S<id>)"`` disambiguation suffix for the same id is dropped because the id is
    already the prefix. With no label, only the id is returned.
    """
    sid = parse_state_id(state_id)
    prefix = state_column(sid)
    if not label:
        return prefix
    suffix = f" ({prefix})"
    text = label[: -len(suffix)] if label.endswith(suffix) else label
    return f"{prefix}{STATE_SEPARATOR}{text}"


__all__ = [
    "CHARACTERISTICS",
    "CHARACTERISTIC_NAMES",
    "CHOPPY",
    "COMPARATIVE_PHRASES",
    "Comparison",
    "DIRECTIONAL_SWINGS",
    "DRAWDOWN_THRESHOLD",
    "EFFICIENCY_PERCENTILE_EDGES",
    "EMPTY_STATE_LABEL",
    "IN_DRAWDOWN",
    "LabelThresholds",
    "MIN_SEPARATION_SD",
    "MOMENTUM_ANNUALIZATION",
    "MOMENTUM_WINDOW",
    "NEAR_HIGHS",
    "NEAR_HIGH_THRESHOLD",
    "PERSISTENT_TREND",
    "REGIME_DISCLAIMER",
    "RETROSPECTIVE_LABEL",
    "STATE_SEPARATOR",
    "STRONG_TREND_THRESHOLD_ANNUAL",
    "StateDescription",
    "StateKeyDict",
    "TREND_THRESHOLD_ANNUAL",
    "TREND_WORDS",
    "VOL_LEVELS",
    "VOL_PERCENTILE_EDGES",
    "annualized_momentum",
    "classify_drawdown",
    "classify_efficiency",
    "classify_trend",
    "classify_vol_level",
    "comparison_text",
    "compute_label_thresholds",
    "describe_state",
    "disambiguate_labels",
    "format_state",
    "label_rules",
    "label_states",
    "parse_state_id",
    "percentile_cut_points",
    "percentile_rank",
    "separate_states",
    "state_column",
    "trend_word",
]
