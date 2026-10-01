"""Tests for the reporting layer: overview cards, status strip, warning groups, research notes,
measured findings / hypotheses and the Markdown report.

Results come from the REAL pipeline on deterministic synthetic data (``build_result`` is cached
for the whole test session and reused by tests/test_exports.py and tests/test_store.py).
Expected values are recomputed independently from the stored frames, and modified copies of a
result (ML deliberately worse / perfect on the holdout) check the negative and positive paths.
"""

from __future__ import annotations

import copy
import dataclasses
import functools
import re
from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.config import ResearchConfig
from src.evaluation.metrics import evaluate_forecasts
from src.pipeline import ResearchResult, run_research
from src.regimes.labeling import REGIME_DISCLAIMER
from src.reporting import markdown as mdh
from src.reporting.narrative import (
    QUESTIONS,
    hypotheses_and_future_work,
    measured_findings,
    ml_vs_baselines_verdict,
    research_notes,
    weak_periods,
)
from src.reporting.report import REPORT_SECTIONS, generate_markdown_report
from src.reporting.summary import (
    BADGES,
    SUB_SEPARATOR,
    SYNTHETIC_BANNER,
    WARNING_GROUP_KEYS,
    classify_warning,
    overview_cards,
    plain_text_summary,
    status_strip,
    warning_groups,
)

FIXED_TODAY = date(2026, 9, 29)
DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
CARD_KEYS = ["latest_close", "latest_return", "trailing_rv", "forecast_vol", "forecast_interval", "regime",
             "oos_performance"]


# ---------------------------------------------------------------------------------------
# Shared builders (imported by the other reporting test modules)
# ---------------------------------------------------------------------------------------
@functools.cache
def build_result(horizon: int = 20) -> ResearchResult:
    """Real pipeline run on synthetic data (cached per process; ~5 s per horizon)."""
    cfg = ResearchConfig().with_updates(data={"mode": "synthetic", "ticker": "SPY"}, horizon=horizon)
    return run_research(cfg, today=FIXED_TODAY)


def as_market(result: ResearchResult) -> ResearchResult:
    """Shallow copy flagged as market data (to test the non-synthetic labelling paths)."""
    out = copy.copy(result)
    out.data_meta = dataclasses.replace(result.data_meta, is_synthetic=False, provider="testprovider")
    out.run_id = result.run_id.replace("-SYN-", "-MKT-")
    out.manifest = {**result.manifest, "data_mode": "market", "run_id": out.run_id}
    return out


def with_holdout_ml(result: ResearchResult, transform) -> ResearchResult:
    """Copy whose holdout ML forecasts are replaced by ``transform(pred_frame)``; re-evaluated."""
    out = copy.copy(result)
    forecasts, evaluations = {}, {}
    for h, wf in result.forecasts.items():
        pred = wf.predictions.copy()
        hold = pred["segment"] == "holdout"
        pred.loc[hold, "pred_ml"] = transform(pred.loc[hold])
        new_wf = dataclasses.replace(wf, predictions=pred)
        forecasts[h] = new_wf
        evaluations[h] = evaluate_forecasts(new_wf, nominal=result.config.model.interval_coverage)
    out.forecasts = forecasts
    out.evaluations = evaluations
    return out


def worse_ml(result: ResearchResult) -> ResearchResult:
    """ML forecasts at 40% of the truth on the holdout: QLIKE heavily penalises under-prediction."""
    return with_holdout_ml(result, lambda p: 0.4 * p["y_true"].fillna(p["pred_ml"]))


def perfect_ml(result: ResearchResult) -> ResearchResult:
    """ML forecasts equal to the realised target on labelled holdout rows."""
    return with_holdout_ml(result, lambda p: p["y_true"].fillna(p["pred_ml"]))


@pytest.fixture(scope="session")
def result20() -> ResearchResult:
    return build_result(20)


@pytest.fixture(scope="session")
def result5() -> ResearchResult:
    """Selected horizon 5: the pipeline computes horizons 5 AND 20."""
    return build_result(5)


def _cards(result: ResearchResult) -> dict:
    return {c.key: c for c in overview_cards(result)}


def _holdout_best(result: ResearchResult, h: int) -> tuple[str, float, float]:
    """Independent: (best baseline, its holdout QLIKE, ML holdout QLIKE) from the predictions."""
    pred = result.forecasts[h].predictions
    rows = pred[(pred["segment"] == "holdout")].dropna(subset=["y_true", "pred_ml", "pred_hist", "pred_ewma"])
    y2 = rows["y_true"].to_numpy() ** 2

    def ql(col: str) -> float:
        r = y2 / rows[col].to_numpy() ** 2
        return float(np.mean(r - np.log(r) - 1))

    base = {"hist": ql("pred_hist"), "ewma": ql("pred_ewma")}
    best = min(base, key=base.get)
    return best, base[best], ql("pred_ml")


# ---------------------------------------------------------------------------------------
# Markdown / formatting helpers
# ---------------------------------------------------------------------------------------
def test_md_table_escapes_and_aligns() -> None:
    table = mdh.md_table(["Name", "Value", "Text"], [["a|b", "12.5%", "x"], ["c", "n/a", "line\nbreak"]])
    lines = table.split("\n")
    assert lines[0] == "| Name | Value | Text |"
    assert lines[1] == "| :--- | ---: | :--- |"          # numeric column right, text column left
    assert "a\\|b" in lines[2] and "line break" in lines[3]
    with pytest.raises(ValueError):
        mdh.md_table(["a", "b"], [["only one"]])


def test_number_formatting_conventions() -> None:
    assert mdh.fmt_vol(0.1234) == "12.3%"
    assert mdh.fmt_pct(-0.00744, 2, signed=True) == "-0.74%"
    assert mdh.fmt_pct_value(25.866) == "25.9%"
    assert mdh.fmt_loss(0.35323979) == "0.3532"
    assert mdh.fmt_p(0.05138) == "0.051" and mdh.fmt_p(0.0001) == "<0.001"
    assert mdh.fmt_vol(float("nan")) == mdh.NA and mdh.fmt_loss(None) == mdh.NA
    assert mdh.fmt_date(pd.Timestamp("2024-09-16")) == "2024-09-16" and mdh.fmt_date(pd.NaT) == mdh.NA
    assert mdh.describe_change(25.9) == "25.9% lower" and mdh.describe_change(-12.04) == "12.0% higher"


# ---------------------------------------------------------------------------------------
# Overview cards
# ---------------------------------------------------------------------------------------
def test_cards_present_in_order_with_valid_badges(result20: ResearchResult) -> None:
    cards = overview_cards(result20)
    assert [c.key for c in cards] == CARD_KEYS
    assert all(c.badge in BADGES for c in cards)
    assert all(c.value and c.sub and c.help for c in cards)
    badges = {c.key: c.badge for c in cards}
    # synthetic "observations" are simulated, never labelled OBSERVED
    assert badges["latest_close"] == badges["latest_return"] == badges["trailing_rv"] == "SIMULATED"
    assert badges["forecast_vol"] == badges["forecast_interval"] == "FORECAST"
    assert badges["regime"] == "MODEL PROBABILITY"
    assert badges["oos_performance"] == "OUT-OF-SAMPLE"
    market = {c.key: c.badge for c in overview_cards(as_market(result20))}
    assert market["latest_close"] == market["latest_return"] == market["trailing_rv"] == "OBSERVED"


def test_price_cards_recomputed_independently(result20: ResearchResult) -> None:
    cards = _cards(result20)
    prices = result20.prices
    last = prices.index[-1].strftime("%Y-%m-%d")

    close = float(prices["raw_close"].iloc[-1])
    assert cards["latest_close"].raw == pytest.approx(close, rel=0, abs=0)
    assert cards["latest_close"].value == f"{close:,.2f}"
    assert last in cards["latest_close"].sub and "not a live price" in cards["latest_close"].sub

    ret = float(prices["close"].iloc[-1] / prices["close"].iloc[-2] - 1.0)
    assert cards["latest_return"].raw == pytest.approx(ret, rel=1e-12)
    assert cards["latest_return"].value == f"{ret * 100:+.2f}%"
    assert last in cards["latest_return"].sub

    r = np.log(prices["close"].to_numpy()[-21:])
    rv = float(np.sqrt(252 / 20 * np.sum(np.diff(r) ** 2)))
    assert cards["trailing_rv"].raw == pytest.approx(rv, rel=1e-9)
    assert cards["trailing_rv"].value == f"{rv * 100:.1f}%"
    assert "252" in cards["trailing_rv"].sub and last in cards["trailing_rv"].sub


def test_forecast_and_interval_cards(result20: ResearchResult) -> None:
    cards = _cards(result20)
    lf = result20.forecast.latest
    assert cards["forecast_vol"].raw == lf.point
    assert cards["forecast_vol"].value == f"{lf.point * 100:.1f}%"
    assert "next 20 sessions" in cards["forecast_vol"].sub
    assert f"forecast at the close of {lf.date:%Y-%m-%d}" in cards["forecast_vol"].sub
    iv = cards["forecast_interval"]
    assert f"{lf.lower * 100:.1f}%" in iv.value and f"{lf.upper * 100:.1f}%" in iv.value
    assert "80%" in iv.label and "80% nominal" in iv.sub
    assert f"{lf.n_cal:,} rows" in iv.sub
    assert f"{lf.cal_start:%Y-%m-%d} to {lf.cal_end:%Y-%m-%d}" in iv.sub
    real = result20.evaluation.holdout_intervals.realized_coverage
    assert f"{real * 100:.1f}%" in iv.help and "not guaranteed" in iv.help
    assert iv.details["lower"] == lf.lower and iv.details["upper"] == lf.upper


def test_card_sub_parts_are_lines_and_copy_names_views(result20: ResearchResult) -> None:
    """Card.sub holds newline-separated parts (no middle-dot meta strings), help text names views
    rather than tabs, and the display strings are sentence case (the facts are unchanged)."""
    for result in (result20, as_market(result20)):
        for card in overview_cards(result):
            parts = card.sub.split(SUB_SEPARATOR)
            assert " · " not in card.sub and all(p and p == p.strip() for p in parts), card.sub
            assert not re.search(r"\btabs?\b", card.sub + card.help, re.IGNORECASE), card.key
            assert "SYNTHETIC DEMO DATA" not in card.sub + card.help, card.key
    cards = _cards(result20)
    last = result20.prices.index[-1].strftime("%Y-%m-%d")
    assert cards["latest_close"].sub.split(SUB_SEPARATOR) == [
        f"Simulated close of {last}", "Synthetic demo data, end-of-day, not a live price"]
    assert _cards(as_market(result20))["latest_close"].sub.split(SUB_SEPARATOR) == [
        f"Session of {last}", "End-of-day, not a live price"]
    assert "the Forecasts & evaluation view" in cards["forecast_vol"].help
    assert cards["forecast_vol"].help.endswith("Based on synthetic demo data.")
    lf = result20.forecast.latest
    assert cards["forecast_interval"].sub.split(SUB_SEPARATOR) == [
        "80% nominal", f"Calibrated on {lf.n_cal:,} rows, {lf.cal_start:%Y-%m-%d} to {lf.cal_end:%Y-%m-%d}"]
    regime_parts = cards["regime"].sub.split(SUB_SEPARATOR)
    assert len(regime_parts) == 2 and regime_parts[0].endswith("membership probability")
    oos_parts = cards["oos_performance"].sub.split(SUB_SEPARATOR)
    assert len(oos_parts) == 3 and oos_parts[0].startswith("Against the ") and oos_parts[2].startswith("n = ")


def test_regime_card(result20: ResearchResult) -> None:
    card = _cards(result20)["regime"]
    cur = result20.regimes.current
    sid = int(cur["state_id"])
    probs = pd.Series({k: float(v) for k, v in dict(cur["probabilities"]).items()})
    assert card.value.startswith(f"S{sid} · ")
    assert card.raw == pytest.approx(float(probs[f"S{sid}"]))
    assert f"{probs[f'S{sid}'] * 100:.1f}%" in card.sub
    assert "not a probability of profit or direction" in card.sub
    assert REGIME_DISCLAIMER in card.help
    assert card.badge == "MODEL PROBABILITY"


def test_oos_card_uses_better_baseline(result20: ResearchResult) -> None:
    card = _cards(result20)["oos_performance"]
    best, q_base, q_ml = _holdout_best(result20, 20)
    impr = 100 * (q_base - q_ml) / q_base
    assert card.details["baseline"] == best
    assert card.raw == pytest.approx(impr, rel=1e-9)
    cmp = result20.evaluation.holdout_comparison.loc[f"ml vs {best}"]
    assert f"Verdict: {cmp['verdict']} (DM p = {mdh.fmt_p(cmp['dm_pvalue_qlike'])})" in card.sub.split(SUB_SEPARATOR)
    head = result20.evaluation.headline
    assert f"n = {head['n_holdout']:,}" in card.sub
    assert f"{head['holdout_start']} to {head['holdout_end']}" in card.sub
    expected_tone = ("negative" if impr < 0 else "positive" if cmp["verdict"] == "better" else "neutral")
    assert card.tone == expected_tone


def test_oos_card_negative_when_ml_worse(result20: ResearchResult) -> None:
    bad = worse_ml(result20)
    card = _cards(bad)["oos_performance"]
    assert card.raw < 0
    assert card.tone == "negative"
    assert "higher" in card.value


def test_oos_card_negative_even_without_clear_verdict(result20: ResearchResult) -> None:
    """ML slightly worse than the better baseline but not significantly: still a negative tone."""
    best, _, _ = _holdout_best(result20, 20)
    col = f"pred_{best}"
    slightly = with_holdout_ml(result20, lambda p: 0.95 * p[col])
    cmp = slightly.evaluation.holdout_comparison.loc[f"ml vs {best}"]
    assert cmp["qlike_improvement_pct"] < 0 and cmp["verdict"] == "no clear difference"   # precondition
    card = _cards(slightly)["oos_performance"]
    assert card.tone == "negative" and "higher" in card.value
    assert "no clear difference" in card.sub


def test_oos_card_positive_only_with_clear_verdict(result20: ResearchResult) -> None:
    good = perfect_ml(result20)
    card = _cards(good)["oos_performance"]
    assert card.details["verdict"] == "better"
    assert card.tone == "positive" and "lower" in card.value


# ---------------------------------------------------------------------------------------
# Status strip and warnings
# ---------------------------------------------------------------------------------------
def test_status_strip(result20: ResearchResult) -> None:
    s = status_strip(result20)
    lf = result20.forecast.latest
    assert s["last_session"] == result20.prices.index[-1].strftime("%Y-%m-%d")
    assert s["data_mode"] == "SYNTHETIC DEMO DATA" and s["is_synthetic"] is True
    assert s["training_cutoff"] == lf.train_end.strftime("%Y-%m-%d")
    assert s["training_cutoff_label_date"] == lf.train_end_label_date.strftime("%Y-%m-%d")
    assert s["holdout_start"] == result20.evaluation.headline["holdout_start"]
    assert s["run_id"] == result20.run_id and s["config_hash"] == result20.config.config_hash()
    assert s["horizon"] == 20 and s["model"] == "gbm_qlike" and s["provider"] == "synthetic"
    assert lf.train_end.strftime("%Y-%m-%d") in s["latest_model_note"]
    assert status_strip(as_market(result20))["data_mode"] == "Market data"


def test_classify_warning_prefixes() -> None:
    assert classify_warning("Data quality (SPY): 3 gaps") == "Data quality"
    assert classify_warning("Calendar check: 2 sessions") == "Data quality"
    assert classify_warning("Benchmark QQQ could not be loaded (x).") == "Data quality"
    assert classify_warning("Forecasts (h=20): Calibration history is short ...") == "Forecast uncertainty & calibration"
    assert classify_warning("Forecasts (h=5): 3 refit(s) had fewer than 126 calibration rows") == \
        "Forecast uncertainty & calibration"
    assert classify_warning("Forecasts (h=5): Tuning produced no finite dev QLIKE") == "Model performance"
    assert classify_warning("Latest forecast (h=20): Recent forecast errors are worse") == \
        "Forecast uncertainty & calibration"
    assert classify_warning("Regimes: State identities may not be comparable") == "Regime model"
    assert classify_warning("Backtest: 3 session(s) lack a forecast") == "Backtest"
    assert classify_warning("Feature importance: only 4 blocks") == "Other"
    assert classify_warning("Something unexpected") == "Other"


def test_warning_groups_partition_all_warnings(result20: ResearchResult) -> None:
    from src.data.quality import QualityIssue, QualityReport

    r = copy.copy(result20)
    injected = [
        "Data quality (SPY): 2 gap(s) of 2 or more consecutive weekdays without data",
        "Calendar check: 3 session(s) on which QQQ traded but SPY has no data",
        "Forecasts (h=20): Calibration history is short at the 20-session horizon",
        "Latest forecast (h=20): Recent forecast errors are materially worse than in the calibration period",
        "Regimes: Descriptions are recomputed at every refit",
        "Backtest: 2 session(s) inside the backtest lack one of the forecasts",
        "Feature importance: Only 4 blocks of 20 sessions",
    ]
    r.warnings = injected + ["Regimes: Descriptions are recomputed at every refit"]   # duplicate on purpose
    r.quality = QualityReport("SPY", 10, 10, [QualityIssue("info", "unsorted_input", "Input was not sorted.")],
                              "2016-01-01", "2026-09-29")
    groups = warning_groups(r)
    assert tuple(groups) == WARNING_GROUP_KEYS
    flat = [w for items in groups.values() for w in items]
    assert len(flat) == len(set(flat))                      # nothing listed twice
    for w in injected:                                      # every pipeline warning exactly once
        assert flat.count(w) == 1
    assert injected[0] in groups["Data quality"] and injected[1] in groups["Data quality"]
    assert injected[2] in groups["Forecast uncertainty & calibration"]
    assert injected[3] in groups["Forecast uncertainty & calibration"]
    assert injected[4] in groups["Regime model"]
    assert injected[5] in groups["Backtest"]
    assert injected[6] in groups["Other"]
    assert "Data quality (SPY, info): Input was not sorted." in groups["Data quality"]
    assert not any("Regimes" in w for w in groups["Model performance"] + groups["Data quality"])
    # interval-coverage diagnostics land with forecast uncertainty, never with performance
    for h, ev in r.evaluations.items():
        for w in ev.dev_intervals.warnings + ev.holdout_intervals.warnings:
            assert any(w in g for g in groups["Forecast uncertainty & calibration"])


def test_performance_warnings_when_ml_worse(result20: ResearchResult) -> None:
    groups = warning_groups(worse_ml(result20))
    perf = groups["Model performance"]
    assert any("on the holdout" in w and "higher than the EWMA baseline" in w for w in perf)
    assert any("on the holdout" in w and "higher than the historical-volatility baseline" in w for w in perf)
    assert not any("Model performance" in w for w in groups["Forecast uncertainty & calibration"])


def test_plain_text_summary(result20: ResearchResult) -> None:
    text = plain_text_summary(result20)
    assert text.startswith("=" * 78 + "\n" + SYNTHETIC_BANNER)
    assert text.rstrip().endswith("=" * 78) and text.count(SYNTHETIC_BANNER) == 2
    assert f"VolatilityLab - research run {result20.run_id}" in text
    head = result20.evaluation.headline
    assert mdh.fmt_loss(head["holdout_qlike_ml"]) in text and head["verdict_vs_hist"] in text
    assert f"{result20.forecast.latest.point * 100:.1f}%" in text
    assert "SIMULATED" in text and "MODEL PROBABILITY" in text
    assert SYNTHETIC_BANNER not in plain_text_summary(as_market(result20))


# ---------------------------------------------------------------------------------------
# Research notes
# ---------------------------------------------------------------------------------------
def test_research_notes_questions_exact(result20: ResearchResult) -> None:
    notes = research_notes(result20)
    assert [q for q, _ in notes] == [
        "What is the research question?",
        "What exactly is being predicted?",
        "Why were these features and models selected?",
        "How was leakage prevented?",
        "Did ML beat simple baselines?",
        "In which periods did it struggle?",
        "How sensitive were results to costs?",
        "What are the limitations?",
    ]
    assert list(QUESTIONS) == [q for q, _ in notes]
    assert all(len(a.strip()) > 80 for _, a in notes)
    predicted = dict(notes)["What exactly is being predicted?"]
    assert "252" in predicted and "sqrt((252/h)" in predicted


def test_design_rationale_is_model_specific(result20: ResearchResult) -> None:
    design = dict(research_notes(result20))["Why were these features and models selected?"]
    assert "Gradient boosting (trees)" in design and "QLIKE" in design
    har = copy.copy(result20)
    har.config = result20.config.with_updates(model={"model": "har_ridge"})
    notes = dict(research_notes(har))
    assert "log-linear" in notes["Why were these features and models selected?"]
    assert "Gradient boosting (trees)" not in notes["Why were these features and models selected?"]
    assert "tree-based" not in notes["What is the research question?"]


def _expected_word(result: ResearchResult) -> str:
    verdicts = [result.evaluations[h].holdout_comparison.loc[f"ml vs {b}", "verdict"]
                for h in result.evaluations for b in ("hist", "ewma")]
    if all(v == "better" for v in verdicts):
        return "Yes"
    return "Partly" if any(v == "better" for v in verdicts) else "No"


def test_beat_answer_quotes_every_horizon(result5: ResearchResult) -> None:
    assert sorted(result5.evaluations) == [5, 20]
    answer = dict(research_notes(result5))["Did ML beat simple baselines?"]
    word = _expected_word(result5)
    assert ml_vs_baselines_verdict(result5) == word
    assert answer.startswith(word)
    for h, ev in result5.evaluations.items():
        assert f"h = {h} sessions" in answer
        for seg, losses, cmp in (("holdout", ev.holdout_losses, ev.holdout_comparison),
                                 ("dev", ev.dev_losses, ev.dev_comparison)):
            n = int(losses.loc["ml", "n"])
            assert f"n = {n:,}" in answer
            assert f"{losses.loc['ml', 'start']} to {losses.loc['ml', 'end']}" in answer
            assert mdh.fmt_loss(losses.loc["ml", "QLIKE"]) in answer
            for b in ("hist", "ewma"):
                assert mdh.fmt_loss(losses.loc[b, "QLIKE"]) in answer
                assert f"p = {mdh.fmt_p(cmp.loc[f'ml vs {b}', 'dm_pvalue_qlike'])}" in answer
                assert f"verdict: {cmp.loc[f'ml vs {b}', 'verdict']}" in answer
    assert "optimistic" in answer          # tuning was used


def test_beat_answer_no_when_worse_and_yes_when_perfect(result5: ResearchResult) -> None:
    bad = worse_ml(result5)
    answer_bad = dict(research_notes(bad))["Did ML beat simple baselines?"]
    assert answer_bad.startswith("No")
    assert "higher" in answer_bad
    good = perfect_ml(result5)
    assert dict(research_notes(good))["Did ML beat simple baselines?"].startswith("Yes, on the holdout")


def test_beat_answer_no_tuning_note(result20: ResearchResult) -> None:
    r = copy.copy(result20)
    r.forecasts = {h: dataclasses.replace(wf, tuning=None) for h, wf in result20.forecasts.items()}
    answer = dict(research_notes(r))["Did ML beat simple baselines?"]
    assert "No hyper-parameter search was run" in answer and "optimistic because" not in answer


def test_struggle_answer_lists_worse_periods(result20: ResearchResult) -> None:
    bad = worse_ml(result20)
    answer = dict(research_notes(bad))["In which periods did it struggle?"]
    py = bad.evaluations[20].per_year
    worse_years = [y for y, r in py.iterrows()
                   if r["qlike_ml"] > min(r["qlike_hist"], r["qlike_ewma"])]
    assert worse_years, "the degraded holdout must produce at least one worse year"
    for y in worse_years:
        r = py.loc[y]
        assert f"{y} (" in answer and mdh.fmt_loss(r["qlike_ml"]) in answer
    pf = bad.evaluations[20].per_fold
    assert "fold H (holdout" in answer and mdh.fmt_loss(pf.loc["H", "qlike_ml"]) in answer
    # independent check of weak_periods against the tables
    listed_years = {w.label for w in weak_periods(bad, 20) if w.kind == "year"}
    assert listed_years == {str(y) for y in worse_years}
    listed_folds = {w.label for w in weak_periods(bad, 20) if w.kind == "fold"}
    assert listed_folds == {f for f, r in pf.iterrows() if r["qlike_ml"] > min(r["qlike_hist"], r["qlike_ewma"])}


def test_cost_answer_matches_sensitivity_table(result20: ResearchResult) -> None:
    answer = dict(research_notes(result20))["How sensitive were results to costs?"]
    cs = result20.backtest.cost_sensitivity
    levels = sorted({float(b) for b in cs.index.get_level_values("cost_bps")})
    rankings = []
    for bps in levels:
        assert f"{bps:,.0f} bps per side" in answer
        sharpe = {s: float(cs.loc[(bps, s), "sharpe"]) for s in ("buy_hold", "vt_hist", "vt_ml")}
        for v in sharpe.values():
            assert f"{v:,.2f}" in answer
        rankings.append(tuple(sorted(sharpe, key=lambda s: -sharpe[s])))
    changed = len(set(rankings)) > 1
    assert ("ranking of the strategies changes" in answer) == changed
    assert ("ranking does not change" in answer) == (not changed)
    net = result20.backtest.metrics_net
    assert f"Sharpe gross {result20.backtest.metrics_gross.loc['vt_ml', 'sharpe']:,.2f} vs net " \
           f"{net.loc['vt_ml', 'sharpe']:,.2f}" in answer


def test_limitations_cover_required_topics(result20: ResearchResult) -> None:
    text = dict(research_notes(result20))["What are the limitations?"].lower()
    for needle in ("selection bias", "overlapping targets", "not point-in-time", "execution prices",
                   "live", "companion model", "coverage", "identity drift", "not causal", "synthetic demo data"):
        assert needle in text, needle
    n = result20.evaluation.headline["n_holdout"]
    assert f"{n:,} holdout forecasts contain only about {n // 20}" in text


def test_findings_are_measured_and_hypotheses_are_labelled(result5: ResearchResult) -> None:
    findings = measured_findings(result5)
    hyps = hypotheses_and_future_work(result5)
    assert findings and hyps
    for f in findings:
        assert DATE_RE.search(f), f
        assert re.search(r"\d+\.\d+|\d{2,}", f), f
        assert not f.startswith(("Hypothesis", "Future work"))
    for h in hyps:
        assert h.startswith(("Hypothesis: ", "Future work: ")), h
    assert any(h.startswith("Future work: ") for h in hyps)
    head = result5.evaluations[5].headline
    assert any(mdh.fmt_loss(head["holdout_qlike_ml"]) in f and head["holdout_start"] in f for f in findings)


# ---------------------------------------------------------------------------------------
# Markdown report
# ---------------------------------------------------------------------------------------
def _check_tables(md: str) -> None:
    """Every Markdown table has a separator row and a constant number of cells per row."""
    lines = md.split("\n")
    i = 0
    while i < len(lines):
        if lines[i].startswith("| "):
            block = []
            while i < len(lines) and lines[i].startswith("|"):
                block.append(lines[i])
                i += 1
            counts = {len(re.findall(r"(?<!\\)\|", row)) for row in block}
            assert len(counts) == 1, block[:3]
            assert re.fullmatch(r"\|( :?-{3,}:? \|)+", block[1]), block[1]
        i += 1


def test_report_sections_banner_and_numbers(result5: ResearchResult) -> None:
    md = generate_markdown_report(result5)
    lines = [ln for ln in md.split("\n") if ln.strip()]
    assert "SYNTHETIC DEMO DATA" in lines[0] and "SYNTHETIC DEMO DATA" in lines[-1]
    title = next(ln for ln in lines if ln.startswith("# "))
    assert title.startswith("# SYNTHETIC DEMO DATA — ")
    positions = []
    for i, name in enumerate(REPORT_SECTIONS, start=1):
        heading = f"## {i}. {name}"
        assert heading in md, heading
        positions.append(md.index(heading))
    assert positions == sorted(positions)
    for h, ev in result5.evaluations.items():
        assert f"### Horizon h = {h} sessions" in md
        assert mdh.fmt_loss(ev.holdout_losses.loc["ml", "QLIKE"]) in md
        assert mdh.fmt_loss(ev.dev_losses.loc["ewma", "QLIKE"]) in md
        assert f"{result5.forecasts[h].latest.point * 100:.1f}%" in md
    for needle in (result5.run_id, result5.data_meta.snapshot_hash, result5.config.config_hash(),
                   "sqrt((252 / h)", "--synthetic", "scikit-learn", "Cost sensitivity", REGIME_DISCLAIMER[:60]):
        assert needle in md, needle
    _check_tables(md)
    # measured findings and hypotheses are separate sections
    findings_part = md[md.index("## 11. Measured findings"):md.index("## 12. Hypotheses and future work")]
    hyp_part = md[md.index("## 12. Hypotheses and future work"):md.index("## 13. Limitations")]
    assert "Hypothesis:" not in findings_part and "Future work:" not in findings_part
    for h in hypotheses_and_future_work(result5):
        assert h in hyp_part
    for f in measured_findings(result5):
        assert f in findings_part


def test_report_for_market_run_has_no_synthetic_banner(result20: ResearchResult) -> None:
    md = generate_markdown_report(as_market(result20))
    first = md.split("\n", 1)[0]
    assert first.startswith("# VolatilityLab research report: SPY")
    assert SYNTHETIC_BANNER not in md
    assert "--synthetic" not in md
