"""Tests of ``src.reporting.glance``: hand-checked values on small constructed inputs, then the
complete summary of a real synthetic run and of a real SPY market run (from the local data cache)
checked against the pipeline's own numbers. No text may contain a trading instruction."""

from __future__ import annotations

import copy
import dataclasses
import json
import math
import shutil
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import load_default_config
from src.regimes.labeling import format_state
from src.reporting import glance as G
from src.reporting.summary import BaselineComparison, baseline_comparisons
from src.settings import PROJECT_ROOT

NNBSP = "\u202f"  # narrow no-break space between a number and "%" (never wraps apart)


# ---------------------------------------------------------------------------------------
# Volatility history, percentiles and level
# ---------------------------------------------------------------------------------------
def test_vol_history_keeps_finite_rv_20_values_only() -> None:
    idx = pd.bdate_range("2024-01-01", periods=5)
    frame = pd.DataFrame({"rv_20": [np.nan, 0.1, np.inf, 0.2, -np.inf], "other": 1.0}, index=idx)
    hist = G.vol_history(frame)
    assert hist.tolist() == [0.1, 0.2] and list(hist.index) == [idx[1], idx[3]]
    assert G.vol_history(frame.drop(columns="rv_20")).empty


def test_percentile_is_the_share_strictly_below() -> None:
    history = [0.1, 0.2, 0.3, 0.4]
    assert G.percentile_below(0.25, history) == 50.0
    assert G.percentile_below(0.1, history) == 0.0  # equal values are not "below"
    assert G.percentile_below(0.3, history) == 50.0
    assert G.percentile_below(0.45, history) == 100.0
    assert G.percentile_below(0.25, [0.1, np.nan, 0.3, np.inf]) == 50.0  # non-finite values are ignored
    assert G.percentile_below(0.25, []) is None and G.percentile_below(None, history) is None
    assert G.percentile_below(float("nan"), history) is None


@pytest.mark.parametrize("value, percentile, level", [
    (1, 0.0, "low"),
    (25, 24.0, "low"),         # 24 of 1..100 are below 25
    (25.5, 25.0, "normal"),    # exactly the 25 boundary
    (75, 74.0, "normal"),
    (75.5, 75.0, "elevated"),  # exactly the 75 boundary
    (90, 89.0, "elevated"),
    (90.5, 90.0, "high"),      # exactly the 90 boundary
    (101, 100.0, "high"),
])
def test_level_thresholds_at_25_75_90(value: float, percentile: float, level: str) -> None:
    history = np.arange(1, 101, dtype=float)  # 1, 2, ..., 100
    p = G.percentile_below(value, history)
    assert p == percentile
    assert G.classify_vol_level(p) == level
    assert G.vol_level_label(level) == {"low": "Lower than usual", "normal": "About normal",
                                        "elevated": "Higher than usual", "high": "Much higher than usual"}[level]


def test_level_boundaries_directly() -> None:
    assert [G.classify_vol_level(p) for p in (24.999, 25.0, 74.999, 75.0, 89.999, 90.0)] == [
        "low", "normal", "normal", "elevated", "elevated", "high"]
    assert G.classify_vol_level(None) is None and G.vol_level_label(None) == G.NO_HISTORY_LABEL


# ---------------------------------------------------------------------------------------
# Expected move
# ---------------------------------------------------------------------------------------
def test_expected_move_math() -> None:
    # 63 sessions = a quarter of 252, so sqrt(63/252) = 0.5 exactly.
    m = G.expected_move(0.2, 0.1, 0.4, 63, 50.0)
    assert m["sigma_pct"] == 0.1 and m["low_pct"] == 0.05 and m["high_pct"] == 0.2
    assert m["price_basis"] == 50.0
    assert m["price_move"] == pytest.approx(5.0) and m["price_low"] == pytest.approx(2.5)
    assert m["price_high"] == pytest.approx(10.0)
    one_year = G.expected_move(0.3, 0.2, 0.4, 252, 10.0)
    assert (one_year["sigma_pct"], one_year["low_pct"], one_year["high_pct"]) == (0.3, 0.2, 0.4)
    # 20 sessions: sqrt(20/252) = 0.281718084909506 (hand-checked), so 20 % a year -> 5.634 %.
    m20 = G.expected_move(0.2, None, None, 20, None)
    assert m20["sigma_pct"] == pytest.approx(0.2 * 0.281718084909506, rel=1e-12)
    assert m20["sigma_pct"] == pytest.approx(0.0563436169819011, rel=1e-12)
    assert m20["low_pct"] is None and m20["price_basis"] is None and m20["price_move"] is None
    with pytest.raises(ValueError):
        G.expected_move(0.2, 0.1, 0.3, 0, 10.0)


# ---------------------------------------------------------------------------------------
# Sizing rule
# ---------------------------------------------------------------------------------------
def test_rule_weight_is_target_over_vol_capped_without_leverage() -> None:
    assert G.rule_weight(0.10, 0.20) == 0.5
    assert G.rule_weight(0.10, 0.10) == 1.0
    assert G.rule_weight(0.10, 0.05) == 1.0          # 2.0 capped at max_weight 1
    assert G.rule_weight(0.10, 0.10, 0.8) == 0.8      # 1.0 capped at 0.8
    assert G.rule_weight(0.10, 0.25, 0.8) == pytest.approx(0.4)  # below the cap: unchanged
    for missing in (None, 0.0, -0.1, float("nan"), float("inf")):
        assert G.rule_weight(0.10, missing) is None, missing  # no signal, like the backtest
    for bad_cap in (0.0, 1.5, -1.0):
        with pytest.raises(ValueError):
            G.rule_weight(0.10, 0.2, bad_cap)
    with pytest.raises(ValueError):
        G.rule_weight(0.0, 0.2)


def test_position_example_hand_checked() -> None:
    out = G.position_example(100_000, 0.5, 123.0, 0.2)
    assert out["notional"] == 50_000.0
    assert out["shares"] == 406  # 406 * 123 = 49,938 <= 50,000 < 407 * 123 = 50,061
    # 50,000 * 0.2 / sqrt(252) = 10,000 / 15.874507866387544 = 629.940788348712
    assert out["daily_move"] == pytest.approx(629.940788348712, rel=1e-12)
    none = G.position_example(100_000, None, 123.0, 0.2)
    assert none == {"notional": None, "shares": None, "daily_move": None}
    assert G.position_example(100_000, 0.5, None, 0.2)["shares"] is None


# ---------------------------------------------------------------------------------------
# Evidence grade
# ---------------------------------------------------------------------------------------
def comp(baseline: str, verdict: str, improvement: float | None, ml: float = 0.40, base: float = 0.50,
         p: float | None = 0.01, n: int = 500, segment: str = "holdout") -> BaselineComparison:
    return BaselineComparison(horizon=20, segment=segment, baseline=baseline, ml_qlike=ml, baseline_qlike=base,
                              improvement_pct=improvement, dm_stat=None, pvalue=p, verdict=verdict, n=n,
                              start="2024-01-02", end="2025-12-31")


def dev(baseline: str, improvement: float) -> BaselineComparison:
    return comp(baseline, "no clear difference", improvement, p=0.3, n=900, segment="dev")


BOTH_BETTER = [comp("hist", "better", 20.0), comp("ewma", "better", 10.0, base=0.45)]


@pytest.mark.parametrize("holdout, development, grade", [
    (BOTH_BETTER, [], "stronger"),
    (BOTH_BETTER, [dev("hist", 5.0), dev("ewma", 2.0)], "stronger"),  # same direction: no flip
    (BOTH_BETTER, [dev("hist", -5.0)], "mixed"),                       # flip downgrades "stronger"
    (BOTH_BETTER, [dev("hist", 0.0)], "stronger"),                     # zero change is not a flip
    ([comp("hist", "better", 20.0), comp("ewma", "no clear difference", 5.0, base=0.42, p=0.2)], [], "mixed"),
    ([comp("hist", "no clear difference", 8.0, p=0.3), comp("ewma", "no clear difference", 4.0, base=0.42, p=0.4)],
     [], "mixed"),
    ([comp("hist", "better", 20.0)], [], "mixed"),                     # one baseline cannot give "stronger"
    ([comp("hist", "better", 20.0), comp("ewma", "worse", -10.0, ml=0.40, base=0.36)], [], "weak"),
    # no "worse" verdict, but the ML QLIKE is above the better baseline's: weak
    ([comp("hist", "no clear difference", 5.0, ml=0.40, base=0.42, p=0.3),
      comp("ewma", "no clear difference", -2.0, ml=0.40, base=0.39, p=0.6)], [], "weak"),
    # ML QLIKE equal to the better baseline's (>=): weak
    ([comp("hist", "no clear difference", 0.0, ml=0.40, base=0.40, p=0.9),
      comp("ewma", "no clear difference", 9.0, ml=0.40, base=0.44, p=0.2)], [], "weak"),
    ([], [], "unavailable"),
    ([comp("hist", "better", 20.0, n=0), comp("ewma", "better", 10.0, n=0)], [], "unavailable"),
    # Scored rows whose ML QLIKE is not finite: evidence exists, but "stronger" cannot be confirmed.
    ([comp("hist", "better", 20.0, ml=float("nan")), comp("ewma", "better", 10.0, ml=float("nan"))], [], "mixed"),
    # A "worse" verdict is never hidden, not even when its QLIKE values are not finite.
    ([comp("hist", "worse", None, ml=float("nan")), comp("ewma", "no clear difference", None, ml=float("nan"), p=0.4)],
     [], "weak"),
    ([comp("hist", "worse", None, ml=float("nan"), base=float("nan")), comp("ewma", "better", 10.0, base=0.45)],
     [], "weak"),
    # Both verdicts "better" but a baseline QLIKE is missing: the ">= better baseline" test cannot run.
    ([comp("hist", "better", 20.0), comp("ewma", "better", 10.0, base=None)], [], "mixed"),
    ([comp("hist", "better", 20.0), comp("ewma", "better", 10.0, base=float("nan"))], [], "mixed"),
    # Only scored rows count: an unscored row's verdict is ignored either way.
    ([comp("hist", "better", 20.0), comp("ewma", "better", 10.0, n=0)], [], "mixed"),
    ([comp("hist", "worse", -5.0, n=0), comp("ewma", "no clear difference", 4.0, base=0.42, p=0.3)], [], "mixed"),
])
def test_evidence_grade_truth_table(holdout, development, grade) -> None:
    got, _ = G.grade_evidence(holdout, development)
    assert got == grade
    ev = G.evidence_summary(holdout, development)
    assert ev.grade == grade and ev.label == G.EVIDENCE_LABELS[grade]
    assert ev.sentence and G.find_trading_instructions(ev.sentence) == []
    # Short and plain: at most three sentences and 70 words; the jargon stays in the details.
    assert len(ev.sentence.split()) <= 70 and ev.sentence.count(". ") <= 2, ev.sentence
    assert "QLIKE" not in ev.sentence and "p <" not in ev.sentence and "p =" not in ev.sentence
    if grade != "unavailable":
        assert sum("QLIKE" in d for d in ev.details) == 1  # the error score is named once, in the details
    if grade == "unavailable":
        assert "no out-of-sample evidence either way" in ev.sentence
    else:
        assert "no out-of-sample evidence either way" not in ev.sentence
    worse = [c for c in holdout if c.n > 0 and c.verdict == "worse"]
    if worse:  # every scored "worse" verdict is named in the sentence
        assert "did worse than" in ev.sentence
        assert ("did worse than both simple forecasts" in ev.sentence if len(worse) == 2 else
                all(f"the simple {G.BASELINE_PLAIN[c.baseline]} forecast" in ev.sentence for c in worse))


def test_flip_is_mentioned_and_detailed() -> None:
    ev = G.evidence_summary(BOTH_BETTER, [dev("hist", -40.1)])
    assert ev.grade == "mixed" and ev.label == "Mixed evidence"
    assert ev.sentence == (
        f"On 500 forecasts it had not seen (final test, 2024-01-02 to 2025-12-31), the model's errors were "
        f"20.0{NNBSP}% lower than the historical-volatility forecast and 10.0{NNBSP}% lower than the EWMA forecast, "
        "and both gaps are clear of chance. In the earlier development period the model did worse than the "
        "historical-volatility forecast. So the evidence is mixed.")
    assert any(d.startswith(f"Development period (2024-01-02 to 2025-12-31): errors 40.1{NNBSP}% higher than the "
                            "historical-volatility forecast") for d in ev.details)
    # A flip on a weak result keeps the grade and is still mentioned.
    weak = [comp("hist", "worse", -12.0, ml=0.5, base=0.45), comp("ewma", "no clear difference", -3.0, ml=0.5,
                                                                    base=0.49, p=0.4)]
    ev = G.evidence_summary(weak, [dev("hist", 6.0)])
    assert ev.grade == "weak"
    assert "it did worse than the simple historical-volatility forecast, and that gap is clear of chance" in ev.sentence
    assert ev.sentence.endswith(" In the earlier development period the model did better than the "
                                "historical-volatility forecast.")
    assert len(G.direction_flips(weak, [dev("hist", 6.0), dev("ewma", -1.0)])) == 1  # ewma: same sign
    # Both baselines flipped the same way: "both simple forecasts".
    mixed = [comp("hist", "better", 26.1), comp("ewma", "no clear difference", 22.2, base=0.45, p=0.1)]
    ev = G.evidence_summary(mixed, [dev("hist", -3.0), dev("ewma", -2.0)])
    assert ev.sentence.endswith(" In the earlier development period the model did worse than both simple forecasts.")
    # Opposite development directions are both stated.
    ev = G.evidence_summary([comp("hist", "no clear difference", 3.0, p=0.3),
                             comp("ewma", "no clear difference", -1.0, ml=0.40, base=0.45, p=0.6)],
                            [dev("hist", -3.0), dev("ewma", 2.0)])
    assert ev.sentence.endswith(" In the earlier development period the model did worse than the "
                                "historical-volatility forecast and better than the EWMA forecast.")


def test_evidence_sentences_and_p_values() -> None:
    mixed = [comp("hist", "better", 26.1, p=0.04996), comp("ewma", "no clear difference", 22.2, base=0.45, p=0.1002)]
    ev = G.evidence_summary(mixed)
    assert ev.sentence == (
        f"On 500 forecasts it had not seen (final test, 2024-01-02 to 2025-12-31), the model's errors were "
        f"26.1{NNBSP}% lower than the historical-volatility forecast and 22.2{NNBSP}% lower than the EWMA forecast "
        "(only the first gap is clear of chance): the simple EWMA forecast was about as good.")
    assert ev.details[0] == ("Errors are measured with the forecast error score (QLIKE; lower is better) on the "
                             "same dates for every forecast.")
    # fmt_p shows the side of 0.05: 0.04996 is not printed as "0.050".
    assert f"Versus the historical-volatility forecast: errors 26.1{NNBSP}% lower, p = 0.04996, verdict: better." \
        in ev.details
    assert f"Versus the EWMA forecast: errors 22.2{NNBSP}% lower, p = 0.100, verdict: no clear difference." \
        in ev.details
    assert "Final test period (holdout): 500 forecasts from 2024-01-02 to 2025-12-31." in ev.details
    swapped = G.evidence_summary([comp("hist", "no clear difference", 5.0, p=0.2), comp("ewma", "better", 9.0, base=0.45)])
    assert "(only the second gap is clear of chance): the simple historical-volatility forecast was about as good." \
        in swapped.sentence
    neither = G.evidence_summary([comp("hist", "no clear difference", 5.0, p=0.2),
                                  comp("ewma", "no clear difference", 4.0, base=0.45, p=0.3)])
    assert neither.sentence.endswith("(no gap is clear of chance): both simple forecasts were about as good.")
    stronger = G.evidence_summary(BOTH_BETTER)
    assert stronger.sentence.endswith(", and both gaps are clear of chance. This is evidence, not proof.")
    at_least = G.evidence_summary([comp("hist", "no clear difference", 5.0, ml=0.40, base=0.42, p=0.3),
                                   comp("ewma", "no clear difference", -2.0, ml=0.40, base=0.39, p=0.6)])
    assert at_least.sentence.endswith(": the simple EWMA forecast was at least as accurate as the model.")
    unavailable = G.evidence_summary([])
    assert unavailable.label == "Not available" and unavailable.details == []
    assert unavailable.sentence == ("No forecasts in the final test period (holdout) could be scored, so this run has "
                                    "no out-of-sample evidence either way for this horizon.")


def test_incomplete_inputs_never_hide_or_upgrade_evidence() -> None:
    # (a) a "worse" verdict whose QLIKE values are not finite: weak, and the sentence says so.
    worse = [comp("hist", "worse", None, ml=float("nan")), comp("ewma", "no clear difference", None, ml=float("nan"),
                                                                   p=0.4)]
    ev = G.evidence_summary(worse)
    assert ev.grade == "weak" and ev.label == "Weak evidence"
    assert ev.sentence == ("On 500 forecasts it had not seen (final test, 2024-01-02 to 2025-12-31), the model did "
                           "worse than the simple historical-volatility forecast, and that gap is clear of chance.")
    assert "Versus the historical-volatility forecast: errors not comparable, p = 0.010, verdict: worse." in ev.details
    # (b) both verdicts "better" but one baseline QLIKE is missing: mixed, and the sentence says why.
    ev = G.evidence_summary([comp("hist", "better", 20.0), comp("ewma", "better", 10.0, base=None)])
    assert ev.grade == "mixed"
    assert ev.sentence.endswith("and both gaps are clear of chance, but not every error score could be computed, so "
                                "the evidence is mixed.")
    # Only one baseline scored (both verdicts are needed for "stronger"): mixed, and the sentence says why.
    for holdout in ([comp("hist", "better", 20.0)], [comp("hist", "better", 20.0), comp("ewma", "better", 10.0, n=0)]):
        ev = G.evidence_summary(holdout)
        assert ev.grade == "mixed" and "both gaps" not in ev.sentence
        assert ev.sentence.endswith(f"20.0{NNBSP}% lower than the historical-volatility forecast, and the gap is clear "
                                    "of chance, but there is no comparison with the simple EWMA forecast, so the "
                                    "evidence is mixed.")
    # Scored rows without a finite ML QLIKE: mixed (not "unavailable"), stated plainly.
    ev = G.evidence_summary([comp("hist", "better", 20.0, ml=float("nan")), comp("ewma", "better", 10.0,
                                                                               ml=float("nan"))])
    assert ev.grade == "mixed" and "could not be scored" in ev.sentence


def _grid_comp(baseline: str, n: int, verdict: str, ml: float, base: float | None) -> BaselineComparison:
    finite = base is not None and math.isfinite(base) and math.isfinite(ml)
    return comp(baseline, verdict, 100.0 * (base - ml) / base if finite else None, ml=ml, base=base, n=n)


def test_evidence_invariants_over_every_input_combination() -> None:
    """Every combination of scored / unscored rows, verdicts and finite / missing QLIKE values, with
    and without a development flip: a "worse" verdict is never hidden, "stronger" needs complete
    inputs, "unavailable" means no scored rows, and every sentence is short, plain and
    instruction-free."""
    import itertools

    options = list(itertools.product((0, 500), ("better", "no clear difference", "worse"), (0.40, float("nan")),
                                     (0.30, 0.50, float("nan"), None)))
    checked = 0
    for hist, ewma in itertools.product(options, options):
        holdout = [_grid_comp("hist", *hist), _grid_comp("ewma", *ewma)]
        for development in ([], [dev("hist", -5.0), dev("ewma", -5.0)]):
            grade, flips = G.grade_evidence(holdout, development)
            scored = [c for c in holdout if c.n > 0]
            assert (grade == "unavailable") == (not scored)
            if any(c.verdict == "worse" for c in scored):
                assert grade == "weak"
            if grade == "stronger":
                assert len(scored) == 2 and all(c.verdict == "better" for c in scored) and not flips
                assert all(math.isfinite(c.ml_qlike) and c.baseline_qlike is not None
                           and math.isfinite(c.baseline_qlike) and c.ml_qlike < c.baseline_qlike for c in scored)
            ev = G.evidence_summary(holdout, development)
            assert ev.grade == grade and G.find_trading_instructions(ev.sentence) == []
            assert len(ev.sentence.split()) <= 70 and ev.sentence.count(". ") <= 2, ev.sentence
            assert "QLIKE" not in ev.sentence and "p <" not in ev.sentence, ev.sentence
            if "both gaps" in ev.sentence:  # only said when both comparisons have a finite ML error score
                assert len([c for c in scored if math.isfinite(c.ml_qlike)]) == 2, ev.sentence
            if grade == "weak" and any(c.verdict == "worse" for c in scored):
                assert "did worse than" in ev.sentence
            checked += 1
    assert checked == 2 * len(options) ** 2


# ---------------------------------------------------------------------------------------
# Regime words
# ---------------------------------------------------------------------------------------
def test_regime_plain_text() -> None:
    assert G.regime_plain("Low-vol", "uptrend", "", "near highs") == (
        "Sessions in this state were calmer than usual, with an upward drift over the previous 60 trading days and "
        "prices close to their 1-year high.")
    assert G.regime_plain("High-vol", "strong downtrend", "choppy", "in drawdown") == (
        "Sessions in this state were much more volatile than usual, with a strong downward drift over the previous "
        "60 trading days, choppy back-and-forth price moves and prices well below their previous 1-year high.")
    assert G.regime_plain("Moderate-vol", "sideways") == (
        "Sessions in this state were about as volatile as usual, with no clear drift over the previous 60 trading "
        "days.")
    assert G.regime_plain("", "") == "No plain description is available for this state."


# ---------------------------------------------------------------------------------------
# Trading-instruction guard
# ---------------------------------------------------------------------------------------
def test_banned_phrases_are_whole_words() -> None:
    assert G.find_trading_instructions("You should BUY now, then sell.") == ["You should", "BUY", "sell"]
    assert G.find_trading_instructions("Set a stop-loss and a price target; exit early.") == [
        "stop-loss", "price target", "exit"]
    assert G.find_trading_instructions("buy-and-hold") == ["buy", "hold"]
    for fine in ("the final test period (holdout)", "a threshold", "household", "the volatility target",
                 "long-run median", "position size", "not a recommendation", "no clear drift"):
        assert G.find_trading_instructions(fine) == [], fine
    G.assert_no_trading_instructions("A typical move is about ±2.9 %, in either direction.")
    with pytest.raises(AssertionError):
        G.assert_no_trading_instructions("Go long SPY.")


# ---------------------------------------------------------------------------------------
# Real runs
# ---------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def synthetic_result():
    from src.pipeline import run_research

    config = load_default_config().with_updates(
        data={"mode": "synthetic", "ticker": "SPY", "end": "2026-09-29"}, horizon=5)
    return run_research(config, today=date(2026, 9, 29))


MARKET_FILES = ("SPY__2016-01-01__2026-09-30.parquet", "SPY__2016-01-01__2026-09-30.json")


@pytest.fixture(scope="module")
def market_result(tmp_path_factory: pytest.TempPathFactory):
    """A real SPY run from the local data cache (copied to a temporary cache; never downloads)."""
    from src.data.cache import ParquetCache
    from src.pipeline import run_research

    source = PROJECT_ROOT / "data_cache" / "yfinance"
    if not all((source / name).is_file() for name in MARKET_FILES):
        pytest.skip("the cached SPY market data (2016-01-01 to 2026-09-30) is not available")
    root = tmp_path_factory.mktemp("glance_cache")
    (root / "yfinance").mkdir()
    for name in MARKET_FILES:
        shutil.copy2(source / name, root / "yfinance" / name)
    # A cache entry written before the provider-metadata change has no "currency" key, which the
    # loader treats as a miss (one re-download). The copy records SPY's listing currency as Yahoo
    # Finance reports it ("USD"), which makes it a cache hit, so this fixture never downloads.
    meta_path = root / "yfinance" / MARKET_FILES[1]
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta.setdefault("currency", "USD")
    # A re-downloaded entry records Yahoo's instrument type ("ETF" for SPY); this fixture models a
    # provider that reports none (the key stays present, so the entry is still a cache hit).
    meta["instrument_type"] = None
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    config = load_default_config().with_updates(
        data={"mode": "market", "ticker": "SPY", "start": "2016-01-01", "end": "2026-09-30"}, horizon=20)
    result = run_research(config, cache=ParquetCache(root), today=date(2026, 9, 30))
    assert result.data_meta.from_cache
    return result


def expected_grade(result, h: int) -> str:
    """The brief's rule, written out independently of glance.grade_evidence."""
    scored = [c for c in baseline_comparisons(result, h, "holdout") if c.n > 0]
    if not scored:
        return "unavailable"
    if any(c.verdict == "worse" for c in scored):
        return "weak"
    hold = [c for c in scored if c.ml_qlike is not None and math.isfinite(c.ml_qlike)]
    finite = [c.baseline_qlike for c in hold if c.baseline_qlike is not None and math.isfinite(c.baseline_qlike)]
    ml = hold[0].ml_qlike if hold else None
    if ml is not None and finite and ml >= min(finite):
        return "weak"
    if (ml is not None and len(finite) == 2
            and {c.baseline: c.verdict for c in hold} == {"hist": "better", "ewma": "better"}):
        dev = {c.baseline: c for c in baseline_comparisons(result, h, "dev")}
        flipped = any(c.baseline in dev and c.improvement_pct and dev[c.baseline].improvement_pct
                      and (c.improvement_pct > 0) != (dev[c.baseline].improvement_pct > 0) for c in hold)
        return "mixed" if flipped else "stronger"
    return "mixed"


def check_against_pipeline(result, h: int) -> G.Glance:
    g = G.build_glance(result, h)
    latest = result.forecasts[h].latest
    rv = result.features["rv_20"].dropna().to_numpy()
    rv = rv[np.isfinite(rv)]
    # Outlook: pipeline values copied unchanged; derived values recomputed here.
    o = g.outlook
    assert (o.forecast_vol, o.lower, o.upper, o.coverage) == (latest.point, latest.lower, latest.upper, latest.coverage)
    assert o.trailing_vol_20 == float(rv[-1])
    assert o.trailing_vol_20 == pytest.approx(latest.hist_vol, rel=1e-9)  # the 20-session baseline at the last close
    assert o.forecast_percentile == 100.0 * np.mean(rv < latest.point)
    assert o.trailing_percentile == 100.0 * np.mean(rv < rv[-1])
    assert o.long_run_median_vol == float(np.median(rv))
    assert o.history_start == result.features["rv_20"].dropna().index[0].strftime("%Y-%m-%d")
    assert o.level == G.classify_vol_level(o.forecast_percentile) and o.label == G.VOL_LEVEL_LABELS[o.level]
    # Expected move.
    m = g.expected_move
    close = float(result.prices["raw_close"].iloc[-1])
    assert m.horizon == h and m.price_basis == close
    assert m.sigma_pct == pytest.approx(latest.point * math.sqrt(h / 252), rel=1e-12)
    assert m.low_pct == pytest.approx(latest.lower * math.sqrt(h / 252), rel=1e-12)
    assert m.high_pct == pytest.approx(latest.upper * math.sqrt(h / 252), rel=1e-12)
    assert m.price_move == pytest.approx(close * m.sigma_pct, rel=1e-12)
    assert "in either direction" in m.sentence and "not its direction" in m.caveat and "fat tails" in m.caveat
    # Sizing: the backtest's rule on the 20-session forecast (the one the backtest used).
    s, l20, bt = g.sizing, result.forecasts[20].latest, result.config.backtest
    assert (s.target_vol, s.max_weight) == (bt.target_vol, bt.max_weight)
    assert (s.forecast_vol, s.hist_vol, s.last_close) == (l20.point, l20.hist_vol, close)
    assert s.ml_weight == min(bt.target_vol / l20.point, bt.max_weight)
    assert s.hist_weight == min(bt.target_vol / l20.hist_vol, bt.max_weight)
    assert "not a recommendation" in s.caveat and "Sharpe ratio" in s.backtest_sentence
    # Regime.
    cur = result.regimes.current
    assert g.regime.state_id == cur["state_id"] and g.regime.probability == cur["probability"]
    assert g.regime.display == format_state(cur["state_id"], cur["label"])
    assert "not a forecast of direction" in g.regime.disclaimer
    # Evidence, caveats, labels.
    assert g.evidence.grade == expected_grade(result, h)
    assert 1 <= len(g.caveats) <= 4 and g.caveats[0].startswith("End-of-day data")
    assert "not live" in g.data_note and "not investment advice" in g.data_note
    assert g.ticker == result.ticker and g.horizon == h and g.last_session == result.last_session.strftime("%Y-%m-%d")
    # Never a trading instruction, anywhere; a number and its "%" never wrap apart.
    for text in G.glance_texts(g):
        G.assert_no_trading_instructions(text)
        assert " %" not in text, text
    assert G.find_trading_instructions(g.headline) == [] and "simple forecasts" in g.headline
    return g


def test_synthetic_run_matches_the_pipeline(synthetic_result) -> None:
    for h in (5, 20):
        g = check_against_pipeline(synthetic_result, h)
        assert g.is_synthetic and g.headline.startswith("SPY (synthetic demo data): volatility over the next")
        assert "Synthetic demo data: simulated prices, not real market data." in g.caveats
        assert "simulated price units" in g.expected_move.sentence and "$" not in g.expected_move.sentence
        assert g.data_note.startswith("Synthetic demo data")
    assert G.build_glance(synthetic_result).horizon == 5  # default: the run's horizon
    assert G.build_glance(synthetic_result, 5).to_dict() == G.build_glance(synthetic_result, 5).to_dict()
    with pytest.raises(KeyError):
        G.build_glance(synthetic_result, 7)


def test_market_run_matches_the_pipeline(market_result) -> None:
    g = check_against_pipeline(market_result, 20)
    assert not g.is_synthetic and g.headline.startswith("SPY: volatility over the next 20 trading days")
    assert "$" in g.expected_move.sentence
    assert not any("Synthetic" in c for c in g.caveats)
    # The provider is named for readers, not by its Python library.
    assert market_result.data_meta.provider == "yfinance"
    assert g.data_note.startswith(f"End-of-day data from Yahoo Finance: the last session is {g.last_session}.")
    assert "yfinance" not in g.data_note
    words = len(g.evidence.sentence.split())
    assert words <= 70, (words, g.evidence.sentence)
    # the fake provider reports no instrument type, so the caveat names "one security"
    assert market_result.data_meta.instrument_type is None
    assert g.caveats[-1] == "This looks at one security on its own, and a backtest is a simulation, not live trading."


def test_missing_hist_vol_gives_no_hist_weight(synthetic_result) -> None:
    changed = copy.copy(synthetic_result)
    wf = synthetic_result.forecasts[20]
    changed.forecasts = {**synthetic_result.forecasts,
                         20: dataclasses.replace(wf, latest=dataclasses.replace(wf.latest, hist_vol=float("nan")))}
    s = G.build_sizing(changed)
    assert s.hist_vol is None and s.hist_weight is None and s.ml_weight is not None
    assert "historical volatility" not in s.sentence and "of the account using the model's 20-day forecast" in s.sentence


def test_headline_example_wording(market_result) -> None:
    g = G.build_glance(market_result, 20)
    o, m = g.outlook, g.expected_move
    word = "not available" if g.evidence.grade == "unavailable" else g.evidence.grade
    assert g.headline == (
        f"SPY: volatility over the next 20 trading days is forecast at {o.forecast_vol * 100:.1f}{NNBSP}% a year, "
        f"{o.label.lower()} for SPY, which means a typical move of about ±{m.sigma_pct * 100:.1f}{NNBSP}%. "
        f"Evidence that the model beats simple forecasts: {word}.")
