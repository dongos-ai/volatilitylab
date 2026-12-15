"""Research notes built only from measured results of one run (no LLM, no invented numbers).

Three public functions feed the Research notes view and the Markdown report:

* :func:`research_notes` -- answers to the eight fixed questions of the spec (section 10), as
  ``(question, markdown answer)`` pairs. Design rationale is labelled as such; every
  statement about performance quotes the measured numbers, dates, sample sizes, p-values and
  verdicts of this run, for every computed horizon.
* :func:`measured_findings` -- one sentence per finding, each with numbers and dates.
* :func:`hypotheses_and_future_work` -- explicitly phrased as "Hypothesis: ..." or
  "Future work: ..."; they may point at observed patterns but never present them as established.

The answer to "Did ML beat simple baselines?" starts with a plain "Yes", "Partly" or "No":

* **Yes** -- on the holdout, at every computed horizon, the ML model's QLIKE was lower than
  both baselines *and* every approximate Diebold-Mariano verdict was "better";
* **Partly** -- at least one holdout comparison has the verdict "better", but not all;
* **No** -- no holdout comparison has the verdict "better" (including the case where the
  ML point estimates are lower but not statistically distinguishable from the baselines).

Analysis tiers: a **short-history** analysis answers the same questions from its own (smaller)
walk-forward, says that it has fewer test points and is less reliable, and states which
components the short history could not support. A **basic** analysis has no model: its answers
say plainly what was *not tested* and why ("Not tested: basic analysis ..."), describe the simple
estimates that were computed, and its measured findings quote only those estimates.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.config import BACKTEST_HORIZON, TRADING_DAYS
from src.reporting.markdown import (
    NA,
    as_float,
    bullet_list,
    describe_change,
    fmt_date,
    fmt_int,
    fmt_loss,
    fmt_num,
    fmt_p,
    fmt_pct,
    fmt_pct_value,
    fmt_range,
    fmt_vol,
)
from src.reporting.summary import (
    BASELINE_LABELS,
    SHORT_CAVEAT,
    BaselineComparison,
    baseline_comparisons,
    basic_reason,
    is_basic,
    is_short,
    limited_by_start_date,
    listing_currency,
    model_config,
    model_label,
    money,
    next_tier_hint,
    not_included_notes,
    short_history_caveat,
    span_text,
    tier_info_of,
    was_tuned,
)

if TYPE_CHECKING:  # pragma: no cover
    from src.pipeline import ResearchResult

logger = logging.getLogger(__name__)

QUESTIONS: tuple[str, ...] = (
    "What is the research question?",
    "What exactly is being predicted?",
    "Why were these features and models selected?",
    "How was leakage prevented?",
    "Did ML beat simple baselines?",
    "In which periods did it struggle?",
    "How sensitive were results to costs?",
    "What are the limitations?",
)
STRATEGY_NAMES: dict[str, str] = {
    "buy_hold": "buy-and-hold",
    "vt_hist": "volatility targeting with historical volatility",
    "vt_ml": "volatility targeting with the ML forecast",
}
STRATEGY_ORDER: tuple[str, ...] = ("buy_hold", "vt_hist", "vt_ml")
COVERAGE_SHORTFALL = 0.10   # fold coverage more than 10 pp below nominal is reported as a struggle
NOT_TESTED = "Not tested"
_MODEL_RATIONALE: dict[str, str] = {
    "har_qlike": "The asymmetric HAR model uses several volatility windows, the fraction of recent variance "
                 "from down days and the latest signed shock. Its log link keeps the forecast positive and "
                 "it minimises penalised QLIKE on training data. The industry study calls this model Own.",
    "gbm_qlike": "Gradient boosting (trees) can capture non-linear interactions between these inputs, and this "
                 "variant is trained with a gamma loss on realised variance, which is equivalent to the QLIKE loss "
                 "used to evaluate it. Trees need no feature scaling.",
    "gbm_logvol": "Gradient boosting (trees) can capture non-linear interactions between these inputs; this variant "
                  "is trained with squared error on log volatility, which approximates the conditional median and "
                  "tends to under-predict the mean, something QLIKE penalises (documented, not corrected).",
    "har_ridge": "The HAR-style ridge regression is a transparent log-linear model on realised-volatility inputs; "
                 "its imputer, standardisation and ridge penalty are fitted on each training window only. It "
                 "cannot capture non-linear interactions.",
}


# ---------------------------------------------------------------------------------------
# Measured building blocks
# ---------------------------------------------------------------------------------------
@dataclass(frozen=True)
class WeakPeriod:
    """A calendar year or validation fold in which the ML model's QLIKE exceeded the best baseline's."""

    horizon: int
    kind: str              # "year" | "fold"
    label: str             # "2020" | "D1" | "H"
    segment: str
    start: str | None
    end: str | None
    n: int
    ml_qlike: float
    baseline: str
    baseline_qlike: float
    worse_by_pct: float    # positive: ML QLIKE higher by this percentage of the baseline's

    def sentence(self) -> str:
        what = f"{self.label}" if self.kind == "year" else f"fold {self.label}"
        return (f"{what} ({self.segment}, {fmt_range(self.start, self.end)}, n = {fmt_int(self.n)}): ML QLIKE "
                f"{fmt_loss(self.ml_qlike)} vs {BASELINE_LABELS.get(self.baseline, self.baseline)} "
                f"{fmt_loss(self.baseline_qlike)} ({fmt_pct_value(self.worse_by_pct)} higher)")


def weak_periods(result: "ResearchResult", horizon: int) -> list[WeakPeriod]:
    """Years (per-year table) and folds (per-fold table) where ML QLIKE > the better baseline's.

    For years the better baseline is the table's ``best_baseline`` (chosen ex post per year);
    for folds it is the baseline with the lower QLIKE in that fold.
    """
    ev = result.evaluations[horizon]
    out: list[WeakPeriod] = []
    per_year = ev.per_year
    for year, row in per_year.iterrows():
        base = str(row.get("best_baseline", ""))
        ml = as_float(row.get("qlike_ml"))
        bq = as_float(row.get(f"qlike_{base}")) if base else None
        if ml is None or bq is None or bq <= 0 or ml <= bq:
            continue
        out.append(WeakPeriod(horizon, "year", str(year), str(row.get("segment", "")), row.get("start"),
                              row.get("end"), int(row.get("n", 0) or 0), ml, base, bq, 100.0 * (ml - bq) / bq))
    for fold, row in ev.per_fold.iterrows():
        ml = as_float(row.get("qlike_ml"))
        cands = [(b, as_float(row.get(f"qlike_{b}"))) for b in ("hist", "ewma")]
        cands = [(b, q) for b, q in cands if q is not None and q > 0]
        if ml is None or not cands:
            continue
        base, bq = min(cands, key=lambda t: t[1])
        if ml <= bq:
            continue
        out.append(WeakPeriod(horizon, "fold", str(fold), str(row.get("segment", "")), row.get("start"),
                              row.get("end"), int(row.get("n", 0) or 0), ml, base, bq, 100.0 * (ml - bq) / bq))
    return out


def coverage_shortfalls(result: "ResearchResult", horizon: int) -> list[str]:
    """Folds whose realised interval coverage fell more than 10 pp below nominal."""
    ev = result.evaluations[horizon]
    out = []
    for diag in (ev.dev_intervals, ev.holdout_intervals):
        by_fold = diag.by_fold
        if by_fold is None or by_fold.empty:
            continue
        for fold, row in by_fold.iterrows():
            real, nom = as_float(row.get("realized_coverage")), as_float(row.get("nominal"))
            if real is None or nom is None or real >= nom - COVERAGE_SHORTFALL:
                continue
            out.append(f"fold {fold} ({row.get('segment', '')}, {fmt_range(row.get('start'), row.get('end'))}, "
                       f"n = {fmt_int(row.get('n'))}): realised interval coverage {fmt_pct(real)} vs nominal "
                       f"{fmt_pct(nom, 0)}")
    return out


def _cost_levels(result: "ResearchResult") -> list[float]:
    cs = result.backtest.cost_sensitivity
    if cs is None or cs.empty:
        return []
    return sorted({float(v) for v in cs.index.get_level_values("cost_bps")})


def _cs_value(result: "ResearchResult", bps: float, strategy: str, column: str) -> float | None:
    cs = result.backtest.cost_sensitivity
    try:
        return as_float(cs.loc[(bps, strategy), column])
    except KeyError:
        return None


def sharpe_ranking(result: "ResearchResult", bps: float, column: str = "sharpe") -> list[str]:
    """Strategies ordered by ``column`` (descending) at total per-side cost ``bps``; NaN last."""
    vals = [(s, _cs_value(result, bps, s, column)) for s in STRATEGY_ORDER]
    avail = [(s, v) for s, v in vals if v is not None]
    missing = [s for s, v in vals if v is None]
    return [s for s, _ in sorted(avail, key=lambda t: -t[1])] + missing


def _net_metric(result: "ResearchResult", section: str, strategy: str, metric: str) -> float | None:
    bt = result.backtest
    frame = {"net": bt.metrics_net, "gross": bt.metrics_gross, "holdout": bt.metrics_holdout}.get(section)
    if frame is None or strategy not in frame.index or metric not in frame.columns:
        return None
    return as_float(frame.loc[strategy, metric])


def _display(result: "ResearchResult", section: str, strategy: str, metric: str) -> str:
    disp = (result.backtest.metrics_display or {}).get(section)
    if disp is not None and strategy in disp.index and metric in disp.columns:
        return str(disp.loc[strategy, metric])
    return NA


def money_metric(result: "ResearchResult", section: str, strategy: str, metric: str, short: bool = False) -> str:
    """A money-valued backtest metric (e.g. total costs) in the listing currency.

    The backtest's money values are in units of its initial capital, i.e. the listing currency.
    Its display strings use "$", which is right only for USD listings; every other listing (and
    synthetic data) is formatted here with the provider's currency code instead.
    """
    if listing_currency(result) == "USD":
        return _display(result, section, strategy, metric)
    value = _net_metric(result, section, strategy, metric)
    return _display(result, section, strategy, metric) if value is None else money(result, value, short=short)


def _default_cost_bps(result: "ResearchResult") -> float:
    cfg = result.config.backtest
    return float(cfg.commission_bps) + float(cfg.slippage_bps)


def _answer_word(result: "ResearchResult") -> tuple[str, str]:
    """("Yes" | "Partly" | "No", opening sentence) from the holdout comparisons of every horizon;
    ("Not tested", ...) for a basic analysis, which has no model."""
    if is_basic(result):
        return NOT_TESTED, f"{NOT_TESTED}: basic analysis — {_lower_first(basic_reason(result))}."
    comps = [c for h in sorted(result.evaluations) for c in baseline_comparisons(result, h, "holdout")]
    evaluable = [c for c in comps if c.n > 0 and c.improvement_pct is not None]
    if not evaluable:
        return "No", ("No — the holdout has no evaluable forecasts, so there is no out-of-sample evidence that "
                      "the ML model beat the baselines.")
    better = [c for c in evaluable if c.verdict == "better"]
    worse_sig = [c for c in evaluable if c.verdict == "worse"]
    point_better = [c for c in evaluable if c.ml_better]
    point_worse = [c for c in evaluable if c.ml_worse]

    def names(cs: list[BaselineComparison]) -> str:
        by_base: dict[str, list[str]] = {}
        for c in cs:
            by_base.setdefault(c.baseline_label, []).append(str(c.horizon))
        return " and ".join(f"the {b} baseline (h = {' and '.join(hs)})" for b, hs in by_base.items())

    if len(better) == len(evaluable) and len(evaluable) == len(comps):
        return "Yes", ("Yes, on the holdout: at every computed horizon the ML model's mean QLIKE was lower than both "
                       "baselines and every difference was statistically clear (approximate Diebold-Mariano p < 0.05) "
                       "— but see the development-period results and caveats below.")
    if better:
        rest = [c for c in evaluable if c not in better]
        return "Partly", (f"Partly — on the holdout the ML model was clearly better than {names(better)}, but not "
                          f"clearly better than {names(rest)}.")
    if worse_sig:
        return "No", (f"No — on the holdout the ML model was clearly worse than {names(worse_sig)}, and no "
                      "difference in its favour was statistically clear.")
    if point_better and not point_worse:
        return "No", ("No — not with statistical clarity. On the holdout the ML model's mean QLIKE was lower than "
                      "both baselines at every computed horizon, but none of these differences was statistically clear "
                      "(every approximate Diebold-Mariano p ≥ 0.05).")
    if point_better:
        return "No", (f"No — on the holdout the ML model's mean QLIKE was lower than {names(point_better)} but "
                      f"higher than {names(point_worse)}, and no difference was statistically clear.")
    return "No", ("No — on the holdout the ML model's mean QLIKE was not lower than either baseline at any "
                  "computed horizon.")


def ml_vs_baselines_verdict(result: "ResearchResult") -> str:
    """The plain answer word: "Yes", "Partly" or "No" (see module docstring); "Not tested" for a
    basic analysis."""
    return _answer_word(result)[0]


def _lower_first(text: str) -> str:
    return text[:1].lower() + text[1:] if text else text


# ---------------------------------------------------------------------------------------
# Answers
# ---------------------------------------------------------------------------------------
def _horizon_list(result: "ResearchResult") -> str:
    hs = sorted(result.evaluations)
    return " and ".join(str(h) for h in hs) + " sessions"


def _answer_question(result: "ResearchResult") -> str:
    h = int(result.config.horizon)
    data = ("SYNTHETIC DEMO DATA (simulated prices labelled "
            f"'{result.ticker}', not a real security)" if result.is_synthetic
            else f"daily {result.data_meta.provider} data for {result.ticker}")
    text = (
        f"Can a machine-learning forecasting model ({model_label(result)}) forecast the realised volatility of "
        f"{result.ticker} over the next {h} sessions more accurately, out of sample, than two simple baselines "
        f"— trailing {result.config.model.hist_vol_window}-session historical volatility and an EWMA "
        f"(λ = {result.config.model.ewma_lambda}) estimate? This run uses {data} from "
        f"{fmt_range(result.data_meta.first_date, result.data_meta.last_date)}. Horizons computed: "
        f"{_horizon_list(result)} (the volatility-targeting backtest always uses the 20-session forecast).\n\n"
        "Secondary questions: how reliable are the forecast intervals, which market regime does a Gaussian "
        "mixture assign to recent sessions, which inputs the model relies on, and whether using the forecasts "
        "to size a long-only position changes risk in a simulated backtest. This is an educational research "
        "tool, not investment advice or a trading system."
    )
    if is_short(result):
        text += f"\n\n**{SHORT_CAVEAT}.** {short_history_caveat(result)}"
    return text


def _long_lookback_features() -> list[str]:
    """ML inputs with a lookback over 60 sessions (left out of a short-history analysis)."""
    from src.config import SHORT_PROFILE_MAX_LOOKBACK
    from src.features.engineering import FEATURE_SPECS

    return [n for n, s in FEATURE_SPECS.items() if int(s.lookback) > SHORT_PROFILE_MAX_LOOKBACK]


def _answer_target(result: "ResearchResult") -> str:
    from src.models.ml import MODEL_DESCRIPTIONS

    latest = result.forecast.latest
    h = int(result.config.horizon)
    lines = [
        f"At the close of each session *t* the model forecasts the annualised realised volatility of "
        f"{result.ticker} over the next *h* sessions:",
        "",
        "`sigma_(t,h) = sqrt((252/h) * sum_{i=1..h} r_(t+i)^2)`,  with  `r_t = ln(P_t / P_(t-1))` on split- and "
        "dividend-adjusted closes.",
        "",
        bullet_list([
            f"A forward-looking root-mean-square of daily log returns (no mean subtracted), annualised with the "
            f"{TRADING_DAYS}-session convention. Stored as decimals (0.20 = 20%) and displayed as percentages.",
            f"Horizons computed in this run: {_horizon_list(result)}; the selected horizon is {h} sessions.",
            "Every input feature uses information up to the close of *t* only; the target uses sessions t+1..t+h. "
            "The last *h* sessions therefore have no observed target: they receive forecasts (inference only) and "
            "are never used for training or evaluation.",
            f"Point forecast ({model_label(result)}): " + MODEL_DESCRIPTIONS.get(result.config.model.model, "").strip(),
            f"Each forecast has a prediction interval with {fmt_pct(latest.coverage, 0)} nominal coverage, calibrated "
            "on past forecast errors (see the Forecasts view); nominal coverage is a target, not a guarantee.",
            f"Latest forecast (made at the close of {fmt_date(latest.date)}): {fmt_vol(latest.point)} for the next "
            f"{h} sessions, interval {fmt_vol(latest.lower)} to {fmt_vol(latest.upper)}. This is a forecast, not an "
            "observation.",
        ]),
    ]
    return "\n".join(lines)


def _answer_design(result: "ResearchResult") -> str:
    from src.features.engineering import FEATURE_SPECS

    wf = result.forecast
    cols = [str(c) for c in wf.feature_names]
    groups: dict[str, list[str]] = {}
    for c in cols:
        spec = FEATURE_SPECS.get(c)
        groups.setdefault(spec.group if spec else "other", []).append(c)
    group_text = "; ".join(f"{g} ({len(v)}: {', '.join(v)})" for g, v in groups.items())
    bench = ("Benchmark features were used (benchmark "
             f"{result.config.data.benchmark})." if result.benchmark_features_used
             else "Benchmark features were not used in this run (disabled, unavailable, or the benchmark is the "
                  "ticker itself).")
    tuning = wf.tuning
    if tuning is not None and len(tuning) > 1:
        sel = tuning.loc[tuning["selected"]].iloc[0] if tuning["selected"].any() else tuning.iloc[0]
        tune_text = (f"A small grid of {len(tuning)} parameter candidates was compared by mean QLIKE on the "
                     f"development rows only (n = {fmt_int(sel.get('dev_n'))}); the selected candidate had dev QLIKE "
                     f"{fmt_loss(sel.get('dev_qlike'))}. Selected parameters: `{wf.params}`.")
    else:
        tune_text = f"No hyper-parameter search was run; the default parameters `{wf.params}` were used."
    if is_short(result):
        left_out = [n for n in _long_lookback_features() if n not in cols]
        tune_text += (" Short-history analysis: only inputs that need at most 60 sessions of history were used"
                      + (f" ({', '.join(left_out)} were left out)" if left_out else "")
                      + ", and hyper-parameters were not tuned because there are too few development rows to "
                        "tune honestly.")
    rationale = [
        "Volatility clusters, so trailing realised volatility over several windows (5-60 sessions) and an EWMA "
        "estimate are the natural core inputs; ratios of short to long windows capture changes in the level.",
        "Volatility tends to react more to falls than to rises, so downside volatility, recent drawdowns, lagged "
        "returns and momentum are included.",
        "Range-based measures (daily high-low range, Parkinson volatility, overnight gaps) use intraday "
        "information that close-to-close returns miss.",
        "Trend (distance from moving averages, moving-average slopes, efficiency ratio) and volume activity "
        "(volume ratios and z-scores) describe the market state around the forecast date.",
        "The historical-volatility and EWMA baselines are simple, widely used and hard to beat, so they are the "
        "yardstick the ML model has to clear.",
        _MODEL_RATIONALE.get(result.config.model.model,
                             f"The ML model ({model_label(result)}) is compared with the baselines on identical rows."),
    ]
    return "\n".join([
        f"Features used by the model ({len(cols)}): {group_text}. {bench}",
        "",
        "Why (design rationale, not a measured result):",
        bullet_list(rationale),
        "",
        tune_text,
        "",
        "Whether these choices actually help is answered by the out-of-sample evaluation, not by this rationale.",
    ])


def _answer_leakage(result: "ResearchResult") -> str:
    cfg = model_config(result)
    items = [
        "**Causal features.** Every feature on row *t* uses data up to the close of *t* only: trailing windows, "
        "no centred windows, no back-filling, no normalisation with full-sample statistics.",
        "**Observable labels only.** The target of row *p* becomes known at the close of *p + h*; a model refitted "
        "at session *T* trains only on rows *p ≤ T − h*.",
    ]
    for h in sorted(result.forecasts):
        wf = result.forecasts[h]
        segs = (result.manifest.get("forecasts", {}).get(str(h), {}) or {}).get("segments", {})
        dev = segs.get("dev", {})
        hold = segs.get("holdout", {})
        gap = segs.get("gap", {})
        seg_text = ""
        if dev or hold:
            seg_text = (f" Development rows {fmt_range(dev.get('start'), dev.get('end'))} (n = {fmt_int(dev.get('n'))}), "
                        f"a purge gap of {fmt_int(gap.get('n', h))} rows, and the holdout "
                        f"{fmt_range(hold.get('start'), hold.get('end'))} (n = {fmt_int(hold.get('n'))}); the last {h} "
                        "rows have no observed label yet and are never scored.")
        items.append(
            f"**Walk-forward, h = {h}.** {len(wf.refits)} refits every {cfg.refit_every} sessions on an "
            f"{'expanding' if cfg.max_train_size is None else f'rolling ({cfg.max_train_size}-row)'} window; the first "
            f"out-of-sample forecast is dated {fmt_date(wf.oos_start)}.{seg_text}"
        )
    items += [
        f"**Purging.** Interval calibration uses the last {result.forecast.calibration_size} observable labels before "
        "each refit; the companion model that produces the calibration errors trains only on rows whose target "
        "windows end before the calibration segment starts, so no training target overlaps a calibration target.",
        ("**Point model.** Each point forecast comes from a model trained on every label observable at the refit "
         "date; the interval uses the companion model's calibration errors." if cfg.point_model_training == "all_observable"
         else "**Point model.** Strict split layout: the point model is the calibration model and never sees the "
              "calibration segment."),
        (f"**Tuning on development data only.** Candidates were compared on development rows with a coarser "
         f"{cfg.tuning_refit_every}-session refit schedule; the purge gap keeps every label used for tuning "
         "observable before the holdout starts. The holdout was not used to choose anything."
         if cfg.tune else "**No tuning.** Default parameters were used; the holdout was not used to choose anything."),
        "**Identical timestamps.** The ML model and both baselines are scored on exactly the same rows.",
        "**Latest forecast kept separate.** The forecast for the last session comes from a separate fit and is never "
        "part of the historical evaluation or the backtest.",
        ("**Backtest timing.** Only historical out-of-sample 20-session forecasts are used; a weight decided at the "
         "close of *t* is executed at the open of *t + 1*, and no return is earned before the fill."
         if result.backtest is not None else
         "**Backtest.** Not run in this analysis (too few out-of-sample forecasts), so it cannot leak anything."),
        (f"**Regimes.** Historical regime assignments are causal walk-forward posteriors (first out-of-sample session "
         f"{fmt_date(result.regimes.oos_start)}); the optional full-sample fit is labelled RETROSPECTIVE."
         if result.regimes is not None else
         "**Regimes.** Not included in this analysis (the history is too short for the regime model)."),
        ("**Feature importance** is an audit on the final holdout with the already-fitted walk-forward models; it "
         "is not used to select features or tune the model." if result.importance is not None else
         "**Feature importance** was not computed in this analysis, so it played no part in any choice."),
    ]
    return bullet_list(items)


def _comparison_lines(result: "ResearchResult", h: int, segment: str) -> list[str]:
    comps = baseline_comparisons(result, h, segment)
    if not comps:
        return []
    c0 = comps[0]
    if segment == "holdout":
        head = (f"Holdout ({fmt_range(c0.start, c0.end)}, n = {fmt_int(c0.n)} forecasts, about "
                f"{max(c0.n // max(h, 1), 1)} non-overlapping {h}-session windows)")
    else:
        opt = (", optimistic because the hyper-parameters were selected on these rows" if was_tuned(result, h)
               else ", no hyper-parameter search was run")
        head = f"Development period ({fmt_range(c0.start, c0.end)}, n = {fmt_int(c0.n)}{opt})"
    parts = [f"{describe_change(c.improvement_pct)} than the {c.baseline_label} baseline ({fmt_loss(c.ml_qlike)} vs "
             f"{fmt_loss(c.baseline_qlike)}; p = {fmt_p(c.pvalue)}; verdict: {c.verdict})" for c in comps]
    return [f"{head}: ML mean QLIKE was " + "; and ".join(parts) + "."]


def _answer_beat(result: "ResearchResult") -> str:
    word, opening = _answer_word(result)
    lines = [opening, ""]
    if is_short(result):
        lines += [f"**{SHORT_CAVEAT}.** This is a short-history analysis, so the final test period (holdout) is short "
                  "and this answer is less reliable than in a full analysis.", ""]
    for h in sorted(result.evaluations):
        tags = (["selected horizon"] if h == result.config.horizon else []) + (
            ["drives the backtest"] if h == BACKTEST_HORIZON else [])
        tag = f" ({'; '.join(tags)})" if tags else ""
        lines.append(f"**h = {h} sessions{tag}**")
        items = _comparison_lines(result, h, "holdout") + _comparison_lines(result, h, "dev")
        hold = {c.baseline: c for c in baseline_comparisons(result, h, "holdout")}
        dev = {c.baseline: c for c in baseline_comparisons(result, h, "dev")}
        flips = [b for b in hold if b in dev and hold[b].improvement_pct is not None
                 and dev[b].improvement_pct is not None
                 and (hold[b].improvement_pct > 0) != (dev[b].improvement_pct > 0)]
        if flips:
            items.append("The direction of the comparison differs between the development period and the holdout "
                         f"(against {', '.join(BASELINE_LABELS[b] for b in flips)}), so the holdout result should not "
                         "be read as a stable property of the model.")
        lines.append(bullet_list(items))
        lines.append("")
    if any(was_tuned(result, h) for h in result.evaluations):
        lines.append("Development-period results are optimistic: the hyper-parameters were selected by their QLIKE "
                     "on those rows. The holdout is the primary out-of-sample test.")
    else:
        lines.append("No hyper-parameter search was run, so the development rows were not used for model selection; "
                     "the holdout remains the designated final test.")
    lines.append("")
    lines.append("QLIKE is a variance-based loss (lower is better). Verdicts use an approximate Diebold-Mariano test "
                 "that allows for overlapping targets; 'no clear difference' means the data cannot distinguish the "
                 "models, not that they are equally good.")
    return "\n".join(lines).strip()


def _answer_struggle(result: "ResearchResult") -> str:
    lines: list[str] = []
    for h in sorted(result.evaluations):
        weak = weak_periods(result, h)
        years = [w for w in weak if w.kind == "year"]
        folds = [w for w in weak if w.kind == "fold"]
        n_years = len(result.evaluations[h].per_year)
        n_folds = len(result.evaluations[h].per_fold)
        lines.append(f"**h = {h} sessions**")
        items = []
        if years:
            items.append(f"Calendar years where the ML model's QLIKE was worse than the better baseline that year "
                         f"({len(years)} of {n_years}): " + "; ".join(w.sentence() for w in years) + ".")
        elif n_years:
            items.append(f"In none of the {n_years} calendar years was the ML model's QLIKE worse than the better "
                         "baseline of that year.")
        if folds:
            items.append(f"Validation folds where it was worse than the better baseline ({len(folds)} of {n_folds}): "
                         + "; ".join(w.sentence() for w in folds) + ".")
        elif n_folds:
            items.append(f"In none of the {n_folds} folds was its QLIKE worse than the better baseline of that fold.")
        cov = coverage_shortfalls(result, h)
        if cov:
            items.append("Interval coverage fell more than 10 percentage points below nominal in " + "; ".join(cov) + ".")
        lines.append(bullet_list(items) if items else "- No per-year or per-fold results are available.")
        lines.append("")
    lines.append("Choosing the better baseline separately for each year or fold is a deliberately demanding "
                 "comparison, and short periods contain few independent observations, so single years are noisy. "
                 "Years marked 'mixed' straddle the start of the holdout.")
    return "\n".join(lines).strip()


def _answer_costs(result: "ResearchResult") -> str:
    bt = result.backtest
    if bt is None:
        reason = next((w for w in result.warnings if w.lower().startswith("backtest not available")), "")
        return (f"{NOT_TESTED}: this short-history analysis has no backtest because there are too few "
                "out-of-sample forecasts to simulate the volatility-targeting rules, so there are no cost results."
                + (f" ({reason})" if reason else ""))
    levels = _cost_levels(result)
    lines: list[str] = []
    default = _default_cost_bps(result)
    lines.append(f"Simulated backtest {fmt_range(bt.start, bt.end)} with an illustrative default cost of "
                 f"{fmt_num(default, 1)} bps per side (commission {fmt_num(result.config.backtest.commission_bps, 1)} + "
                 f"slippage {fmt_num(result.config.backtest.slippage_bps, 1)} bps). These costs are assumptions, not "
                 "measured costs.")
    lines.append("")
    if levels:
        rows = []
        for bps in levels:
            sh = ", ".join(f"{STRATEGY_NAMES[s]} {fmt_num(_cs_value(result, bps, s, 'sharpe'))}" for s in STRATEGY_ORDER)
            cg = ", ".join(f"{fmt_pct(_cs_value(result, bps, s, 'cagr'))}" for s in STRATEGY_ORDER)
            rows.append(f"{fmt_num(bps, 0)} bps per side — Sharpe: {sh}; CAGR (same order): {cg}.")
        lines.append(bullet_list(rows))
        lines.append("")
        rankings = {bps: sharpe_ranking(result, bps) for bps in levels}
        first, last = levels[0], levels[-1]
        changed = len({tuple(r) for r in rankings.values()}) > 1
        order = lambda r: " > ".join(STRATEGY_NAMES[s] for s in r)  # noqa: E731
        if changed:
            lines.append(f"The Sharpe-ratio ranking of the strategies changes across the tested cost levels: at "
                         f"{fmt_num(first, 0)} bps it is {order(rankings[first])}; at {fmt_num(last, 0)} bps it is "
                         f"{order(rankings[last])}.")
        else:
            lines.append(f"The Sharpe-ratio ranking does not change across the tested cost levels "
                         f"({fmt_num(first, 0)} to {fmt_num(last, 0)} bps): {order(rankings[first])}.")
        drop = []
        for s in STRATEGY_ORDER:
            a, b = _cs_value(result, first, s, "sharpe"), _cs_value(result, last, s, "sharpe")
            if a is not None and b is not None:
                drop.append(f"{STRATEGY_NAMES[s]} {fmt_num(a)} → {fmt_num(b)}")
        if drop:
            lines.append(f"Sharpe from {fmt_num(first, 0)} to {fmt_num(last, 0)} bps: " + "; ".join(drop) + ".")
        lines.append("")
    gross_net = []
    for s in STRATEGY_ORDER:
        gross_net.append(
            f"{STRATEGY_NAMES[s]}: Sharpe gross {fmt_num(_net_metric(result, 'gross', s, 'sharpe'))} vs net "
            f"{fmt_num(_net_metric(result, 'net', s, 'sharpe'))}; CAGR gross {fmt_pct(_net_metric(result, 'gross', s, 'cagr'))} "
            f"vs net {fmt_pct(_net_metric(result, 'net', s, 'cagr'))}; {fmt_int(_net_metric(result, 'net', s, 'n_trades'))} "
            f"trades (including the final exit), annual turnover {fmt_num(_net_metric(result, 'net', s, 'turnover_annual'))}x, "
            f"total costs {money_metric(result, 'net', s, 'total_costs')}.")
    lines.append("Gross (zero-cost) versus net results at the default cost:")
    lines.append(bullet_list(gross_net))
    return "\n".join(lines).strip()


def _limitations(result: "ResearchResult") -> list[str]:
    out: list[str] = []
    if is_short(result):
        out.append(f"**Short history ({SHORT_CAVEAT.lower()}).** {short_history_caveat(result)} Inputs that need "
                   "more than 60 sessions of history were left out, and each fold and the final test period contain "
                   "fewer forecasts than in a full analysis.")
    subject = (f"one simulated series labelled '{result.ticker}'" if result.is_synthetic
               else f"a single security ({result.ticker})")
    out.append(f"**Single-stock selection bias.** All results concern {subject}. A ticker picked because it is "
               "interesting, or after trying several, gives an optimistic picture (selection bias and multiple "
               "testing); nothing here shows that the approach generalises to other securities or periods.")
    parts = []
    for h in sorted(result.evaluations):
        n = int(result.evaluations[h].headline.get("n_holdout", 0) or 0)
        parts.append(f"at h = {h} the {fmt_int(n)} holdout forecasts contain only about {max(n // max(h, 1), 1)} "
                     f"non-overlapping {h}-session outcomes")
    out.append("**Overlapping targets.** Consecutive targets share h − 1 daily returns, so observations are far "
               "from independent: " + "; ".join(parts) + ". p-values are approximate and statistical power is limited.")
    if result.is_synthetic:
        out.append("**Synthetic data.** This run uses SYNTHETIC DEMO DATA generated by a simulator. The results "
                   "demonstrate the research pipeline only and say nothing about any real market or security.")
        out.append("**Free historical data are not point-in-time.** In market-data mode the free provider data can be "
                   "corrected or revised without notice, and the split/dividend back-adjustment is anchored to the "
                   "latest session, so the whole history changes when a new dividend or split occurs.")
    else:
        out.append(f"**Free historical data are not point-in-time.** Data from {result.data_meta.provider} can be "
                   "corrected or revised without notice, and the split/dividend back-adjustment is anchored to the "
                   "latest session, so the whole history changes when a new dividend or split occurs. The data "
                   "snapshot hash in the manifest identifies the exact data used.")
    out.append("**Adjusted prices are not execution prices.** Features, targets and backtest fills use split- and "
               "dividend-adjusted prices as a total-return approximation; nobody could have traded at those exact "
               "historical prices.")
    if result.backtest is not None:
        out.append(f"**Backtest versus live trading.** The simulation assumes fills at the next session's open with an "
                   f"illustrative {fmt_num(_default_cost_bps(result), 1)} bps per side, no market impact, no partial "
                   "fills, no taxes and no data or execution delays beyond one session. Live results would differ, "
                   "and past simulated performance does not predict future results.")
    cov = []
    for h in sorted(result.evaluations):
        hi = result.evaluations[h].holdout_intervals
        cov.append(f"h = {h}: realised holdout coverage {fmt_pct(hi.realized_coverage)} vs nominal "
                   f"{fmt_pct(hi.nominal, 0)} over {fmt_int(hi.n)} forecasts")
    interval_method = ("the interval quantiles come from a companion model trained before a held-back calibration "
                       "segment, whose errors only approximate those of the point model trained on all observable "
                       "labels" if model_config(result).point_model_training == "all_observable"
                       else "the interval is calibrated on a single held-back calibration segment")
    out.append(f"**Interval approximation.** {interval_method[0].upper() + interval_method[1:]}; time dependence and "
               "market shifts can make coverage differ from nominal (" + "; ".join(cov) + "). Coverage is not "
               "guaranteed.")
    if result.regimes is not None:
        refits = result.regimes.refits
        n_flag = int(refits["relabel_warning"].sum()) if refits is not None and "relabel_warning" in refits else 0
        out.append(f"**Regime identity drift.** Gaussian-mixture state ids are carried across refits by matching, but "
                   f"a state's meaning can change: {n_flag} of {len(refits) if refits is not None else 0} regime fits "
                   "flagged a large move in a matched state's mean. Membership probabilities are within-model and "
                   "often extreme; they are not probabilities of profit or direction.")
    if result.importance is not None:
        out.append("**Importance is predictive, not causal.** Permutation importance shows how much the fitted models "
                   "rely on an input during the holdout; correlated inputs share importance, and it explains no single "
                   "forecast.")
    for note in not_included_notes(result):
        out.append(f"**Not included.** {note}")
    if any(was_tuned(result, h) for h in result.evaluations):
        out.append("**Optimistic development results.** Hyper-parameters were selected on the development rows, so "
                   "their scores there are biased in the model's favour.")
    return out


def _answer_limitations(result: "ResearchResult") -> str:
    return bullet_list(_limitations(result))


# ---------------------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------------------
def research_notes(result: "ResearchResult") -> list[tuple[str, str]]:
    """``[(question, markdown answer), ...]`` for the eight questions in :data:`QUESTIONS`, in order.

    A basic analysis answers the same eight questions honestly: what was computed, and for the
    model questions "Not tested: basic analysis ..." with the reason.
    """
    if is_basic(result):
        builders = (
            _basic_question, _basic_target, _basic_design, _basic_leakage,
            _basic_beat, _basic_struggle, _basic_costs, _basic_limitations,
        )
    else:
        builders = (
            _answer_question, _answer_target, _answer_design, _answer_leakage,
            _answer_beat, _answer_struggle, _answer_costs, _answer_limitations,
        )
    return [(q, fn(result)) for q, fn in zip(QUESTIONS, builders)]


# ---------------------------------------------------------------------------------------
# Basic analysis (no model): honest answers
# ---------------------------------------------------------------------------------------
def _pm(x: float | None) -> str:
    v = as_float(x)
    return NA if v is None else f"±{abs(v) * 100:.1f}%"


def _basic_question(result: "ResearchResult") -> str:
    b = result.basic
    data = ("SYNTHETIC DEMO DATA (simulated prices labelled "
            f"'{result.ticker}', not a real security)" if result.is_synthetic
            else f"daily {result.data_meta.provider} data for {result.ticker}")
    return (
        f"The research protocol asks whether a machine-learning model ({model_label(result)}) can forecast the "
        f"realised volatility of {result.ticker} over the next {int(b.horizon)} sessions more accurately, out of "
        "sample, than simple historical-volatility and EWMA baselines. That question is not tested here: "
        f"{_lower_first(basic_reason(result))}.\n\n"
        f"This basic analysis uses {data} from {fmt_range(b.first_session, b.last_session)} and describes the "
        "size of recent moves instead: trailing realised volatility, two simple estimates (EWMA and historical "
        "volatility), the typical move they imply and how volatile the security has been compared with its own "
        "short history. It has no model forecast, forecast range, out-of-sample test, market regimes, feature "
        "importance or backtest. This is an educational research tool, not investment advice or a trading system."
    )


def _basic_target(result: "ResearchResult") -> str:
    b = result.basic
    h = int(b.horizon)
    return "\n".join([
        f"Nothing is forecast by a tested model in this basic analysis. The numbers are simple estimates of the "
        f"annualised volatility of daily log returns (`r_t = ln(P_t / P_(t-1))` on split- and dividend-adjusted "
        f"closes, annualised with {TRADING_DAYS} sessions), all computed at the close of {fmt_date(b.last_session)}:",
        "",
        bullet_list([
            "Trailing realised volatility over 5, 10, 20 and 60 sessions: " + ", ".join(
                f"{w} sessions {fmt_vol(v)}" for w, v in sorted(b.realized_vol.items())) + " (n/a where the history "
            "is shorter than the window).",
            f"EWMA estimate (RiskMetrics, λ = {b.ewma_lambda:g}, started from the first {b.ewma_init_window} "
            f"sessions): {fmt_vol(b.ewma_vol)}; {b.hist_vol_window}-session historical volatility: "
            f"{fmt_vol(b.hist_vol)}. These are simple estimates, not forecasts from a tested model.",
            f"Typical move over the next {h} sessions: EWMA × √({h}/{TRADING_DAYS}) = about {_pm(b.typical_move_pct)}"
            + (f" (about ±{money(result, abs(b.typical_move_price))} at the last close of "
               f"{money(result, b.last_close)})" if as_float(b.typical_move_price) is not None else "")
            + ": one standard deviation, the size of a move and not its direction.",
            "They describe the size of recent moves; none of them says anything about the direction of prices.",
        ]),
    ])


def _basic_design(result: "ResearchResult") -> str:
    return "\n".join([
        f"No machine-learning model was fitted, so no features or models were selected. "
        f"{basic_reason(result)}: with fewer sessions the model could not be trained, calibrated and then tested "
        "on data it had not seen, so any model result would be untested.",
        "",
        "Why these simple estimates (design rationale, not a measured result):",
        bullet_list([
            "Volatility clusters, so recent realised volatility over several windows is informative about the "
            "current level of risk.",
            "The EWMA and historical-volatility estimates are the same simple baselines the full protocol uses as "
            "its yardstick; they need only a few weeks of data and no fitting.",
            "Comparing the latest level with the security's own history gives context, but with a short history "
            "'usual' means usual for that short period only.",
        ]),
    ])


def _basic_leakage(result: "ResearchResult") -> str:
    return bullet_list([
        "**Causal estimates.** Every value on session *t* uses data up to the close of *t* only: trailing windows "
        "and the EWMA recursion never look ahead, nothing is back-filled and nothing is filled in.",
        "**No model, no training data.** No model was trained or evaluated, so there is no training, calibration "
        "or test split that could leak information.",
        "**Latest values only.** The typical move and the comparison with the security's own history use the "
        "values at the last close.",
    ])


def _basic_beat(result: "ResearchResult") -> str:
    _, opening = _answer_word(result)
    hint = next_tier_hint(result)
    return (f"{opening} There is no model forecast to compare with the simple baselines, so this run has no "
            "evidence either way." + (f" {hint}" if hint else ""))


def _basic_struggle(result: "ResearchResult") -> str:
    return (f"{NOT_TESTED}: a basic analysis has no model and no out-of-sample evaluation, so there are no periods "
            "in which a model could have done better or worse.")


def _basic_costs(result: "ResearchResult") -> str:
    return (f"{NOT_TESTED}: a basic analysis has no backtest, so there are no cost results. The backtest needs "
            "out-of-sample forecasts from a tested model.")


def _basic_limitations(result: "ResearchResult") -> list[str] | str:
    b = result.basic
    subject = (f"one simulated series labelled '{result.ticker}'" if result.is_synthetic
               else f"a single security ({result.ticker})")
    out = [
        f"**No tested model.** {basic_reason(result)}. The simple estimates were not tested out of sample here.",
        f"**Short history.** {b.vol_history_note}",
        "**Typical move is one standard deviation.** It assumes the EWMA estimate describes the next "
        f"{int(b.horizon)} sessions; real returns have fat tails, so larger moves happen more often than a normal "
        "curve suggests, and volatility can change quickly.",
        f"**Single security.** All results concern {subject}; nothing here generalises to other securities.",
        "**End-of-day data.** The latest values use the last close in the data, not live prices.",
    ]
    if result.is_synthetic:
        out.append("**Synthetic data.** This run uses SYNTHETIC DEMO DATA generated by a simulator; it says nothing "
                   "about any real market or security.")
    else:
        out.append(f"**Free historical data are not point-in-time.** Data from {result.data_meta.provider} can be "
                   "corrected or revised without notice, and the split/dividend back-adjustment changes the whole "
                   "history when a new dividend or split occurs.")
    return bullet_list(out)


def _basic_findings(result: "ResearchResult", prefix: str) -> list[str]:
    b = result.basic
    last = fmt_date(b.last_session)
    out = [
        f"{prefix}Basic analysis of {fmt_int(b.n_sessions)} sessions ({fmt_range(b.first_session, b.last_session)}): "
        f"{_lower_first(basic_reason(result))}, so no model was tested.",
        f"{prefix}Trailing realised volatility at the close of {last} (annualised): " + ", ".join(
            f"{w} sessions {fmt_vol(v)}" for w, v in sorted(b.realized_vol.items())) + ".",
        f"{prefix}Simple estimates at the close of {last} (not forecasts from a tested model): EWMA "
        f"(λ = {b.ewma_lambda:g}) {fmt_vol(b.ewma_vol)}, {b.hist_vol_window}-session historical volatility "
        f"{fmt_vol(b.hist_vol)}.",
    ]
    if as_float(b.typical_move_pct) is not None:
        price = as_float(b.typical_move_price)
        out.append(f"{prefix}The EWMA estimate at the close of {last} implies a typical move of about "
                   f"{_pm(b.typical_move_pct)} over the next {int(b.horizon)} sessions"
                   + (f" (about ±{money(result, abs(price))} at the last close of {money(result, b.last_close)})"
                      if price is not None else "")
                   + ": one standard deviation, in either direction.")
    if b.ewma_percentile is not None and len(b.vol_history):
        import math

        out.append(f"{prefix}Compared with {fmt_int(len(b.vol_history))} readings of 20-session realised volatility "
                   f"from {fmt_range(b.vol_history_start, b.vol_history.index[-1])} (a short history), the EWMA "
                   f"estimate was above {math.floor(b.ewma_percentile)}% of them and the latest 20-session reading "
                   f"above {math.floor(b.rv20_percentile or 0.0)}%; their median was {fmt_vol(b.median_vol)}.")
    return out


def measured_findings(result: "ResearchResult") -> list[str]:
    """Measured results of this run, one sentence each, with numbers and dates."""
    out: list[str] = []
    prefix = "[SYNTHETIC DEMO DATA] " if result.is_synthetic else ""
    if is_basic(result):
        return _basic_findings(result, prefix)
    if is_short(result):
        info = tier_info_of(result)
        h0 = int(result.config.horizon)
        n_hold = int((result.evaluations[h0].headline or {}).get("n_holdout", 0) or 0) if h0 in result.evaluations else 0
        out.append(f"{prefix}Short-history analysis of {fmt_int(info.get('sessions'))} sessions "
                   f"({fmt_range(result.prices.index[0], result.prices.index[-1])}, about "
                   f"{span_text(info.get('sessions'))}): at h = {h0} the model was tested on {fmt_int(n_hold)} holdout "
                   "forecasts, fewer than a full analysis uses, so the findings below are less reliable.")
    for h in sorted(result.evaluations):
        for seg in ("holdout", "dev"):
            comps = baseline_comparisons(result, h, seg)
            if not comps or comps[0].n == 0:
                continue
            c0 = comps[0]
            label = "holdout" if seg == "holdout" else (
                "development period (optimistic: used for tuning)" if was_tuned(result, h) else "development period")
            out.append(f"{prefix}h = {h}, {label} {fmt_range(c0.start, c0.end)} (n = {fmt_int(c0.n)}): the ML model's "
                       "mean QLIKE was " + "; ".join(
                           f"{describe_change(c.improvement_pct)} than the {c.baseline_label} baseline "
                           f"({fmt_loss(c.ml_qlike)} vs {fmt_loss(c.baseline_qlike)}, approximate DM p = {fmt_p(c.pvalue)}, "
                           f"verdict: {c.verdict})" for c in comps) + ".")
        hi = result.evaluations[h].holdout_intervals
        if hi.n:
            out.append(f"{prefix}h = {h}: the {fmt_pct(hi.nominal, 0)} prediction intervals covered {fmt_pct(hi.realized_coverage)} "
                       f"of {fmt_int(hi.n)} holdout outcomes ({fmt_range(hi.start, hi.end)}); average width "
                       f"{fmt_vol(hi.avg_width)} of annualised volatility.")
        weak_years = [w for w in weak_periods(result, h) if w.kind == "year"]
        per_year = result.evaluations[h].per_year
        n_years = len(per_year)
        if n_years:
            span = fmt_range(per_year["start"].min(), per_year["end"].max())
            if weak_years:
                worst = max(weak_years, key=lambda w: w.worse_by_pct)
                out.append(f"{prefix}h = {h}: over {span} the ML model's QLIKE was worse than the better baseline in "
                           f"{len(weak_years)} of {n_years} calendar years ({', '.join(w.label for w in weak_years)}); "
                           f"the largest gap was in {worst.label} ({fmt_range(worst.start, worst.end)}: "
                           f"{fmt_loss(worst.ml_qlike)} vs {fmt_loss(worst.baseline_qlike)}, "
                           f"{fmt_pct_value(worst.worse_by_pct)} higher).")
            else:
                out.append(f"{prefix}h = {h}: over {span} the ML model's QLIKE was not worse than the better baseline "
                           f"in any of the {n_years} calendar years evaluated.")
    bt = result.backtest
    if bt is not None:
        out += _backtest_findings(result, prefix)
    imp = result.importance
    if imp is not None and imp.table is not None and not imp.table.empty:
        top = imp.table.sort_values("rank").head(3)
        parts = [f"{r['feature']} (+{fmt_loss(r['mean_increase'])} QLIKE, {fmt_pct_value(r['rel_increase_pct'])})"
                 for _, r in top.iterrows()]
        out.append(f"{prefix}Block permutation importance on the {imp.segment} ({fmt_range(imp.start, imp.end)}, "
                   f"n = {fmt_int(imp.n_eval)}): the largest QLIKE increases came from " + ", ".join(parts) + ".")
    refits = result.regimes.refits if result.regimes is not None else None
    if refits is not None and len(refits) and "relabel_warning" in refits and "refit_date" in refits:
        out.append(f"{prefix}{int(refits['relabel_warning'].sum())} of {len(refits)} regime-model fits "
                   f"({fmt_range(refits['refit_date'].min(), refits['refit_date'].max())}) flagged a large move in a "
                   "matched state's mean (possible change of a state's meaning).")
    return out


def _backtest_findings(result: "ResearchResult", prefix: str) -> list[str]:
    """Measured findings of the simulated backtest (full and short-history analyses)."""
    out: list[str] = []
    bt = result.backtest
    if not bt.metrics_net.empty:
        parts = [f"{STRATEGY_NAMES[s]} Sharpe {fmt_num(_net_metric(result, 'net', s, 'sharpe'))}, CAGR "
                 f"{fmt_pct(_net_metric(result, 'net', s, 'cagr'))}, max drawdown "
                 f"{fmt_pct(_net_metric(result, 'net', s, 'max_drawdown'))}, average exposure "
                 f"{fmt_pct(_net_metric(result, 'net', s, 'avg_exposure'))}" for s in STRATEGY_ORDER
                 if s in bt.metrics_net.index]
        out.append(f"{prefix}Simulated backtest {fmt_range(bt.start, bt.end)}, net of illustrative costs: " + "; ".join(parts) + ".")
        t_ml, t_hist = _net_metric(result, "net", "vt_ml", "n_trades"), _net_metric(result, "net", "vt_hist", "n_trades")
        if t_ml is not None and t_hist is not None:
            out.append(f"{prefix}The ML-forecast volatility-targeting rule made {fmt_int(t_ml)} trades versus {fmt_int(t_hist)} "
                       f"for the historical-volatility rule over {fmt_range(bt.start, bt.end)}, with total costs of "
                       f"{money_metric(result, 'net', 'vt_ml', 'total_costs')} versus "
                       f"{money_metric(result, 'net', 'vt_hist', 'total_costs')}.")
    if bt.metrics_holdout is not None and not bt.metrics_holdout.empty:
        parts = [f"{STRATEGY_NAMES[s]} Sharpe {fmt_num(_net_metric(result, 'holdout', s, 'sharpe'))}"
                 for s in STRATEGY_ORDER if s in bt.metrics_holdout.index]
        out.append(f"{prefix}Over the holdout sub-period of the backtest (from {fmt_date(bt.holdout_start)} to "
                   f"{fmt_date(bt.end)}): " + "; ".join(parts) + ".")
    rs = bt.risk_sizing
    if rs is not None and not rs.empty:
        parts = [f"{STRATEGY_NAMES[s]} {fmt_pct(as_float(rs.loc[s, 'realized_vol']))}" for s in STRATEGY_ORDER
                 if s in rs.index and "realized_vol" in rs.columns]
        if parts:
            out.append(f"{prefix}Realised volatility of the simulated daily net returns over {fmt_range(bt.start, bt.end)} "
                       f"versus the {fmt_pct(result.config.backtest.target_vol, 0)} target: " + "; ".join(parts) + ".")
    levels = _cost_levels(result)
    if len(levels) > 1:
        changed = len({tuple(sharpe_ranking(result, b)) for b in levels}) > 1
        out.append(f"{prefix}Across per-side costs of {fmt_num(levels[0], 0)} to {fmt_num(levels[-1], 0)} bps "
                   f"({fmt_range(bt.start, bt.end)}) the Sharpe ranking of the three strategies "
                   f"{'changed' if changed else 'did not change'}: at {fmt_num(levels[0], 0)} bps "
                   + ", ".join(f"{STRATEGY_NAMES[s]} {fmt_num(_cs_value(result, levels[0], s, 'sharpe'))}"
                               for s in STRATEGY_ORDER)
                   + f"; at {fmt_num(levels[-1], 0)} bps "
                   + ", ".join(f"{STRATEGY_NAMES[s]} {fmt_num(_cs_value(result, levels[-1], s, 'sharpe'))}"
                               for s in STRATEGY_ORDER) + ".")
    return out


def hypotheses_and_future_work(result: "ResearchResult") -> list[str]:
    """Untested explanations ("Hypothesis: ...") and proposals ("Future work: ...")."""
    out: list[str] = []
    if is_basic(result):
        return _basic_future_work(result)
    for h in sorted(result.evaluations):
        hold = {c.baseline: c for c in baseline_comparisons(result, h, "holdout")}
        dev = {c.baseline: c for c in baseline_comparisons(result, h, "dev")}
        flips = [b for b in hold if b in dev and hold[b].improvement_pct is not None
                 and dev[b].improvement_pct is not None
                 and (hold[b].improvement_pct > 0) != (dev[b].improvement_pct > 0)]
        if flips:
            b = flips[0]
            out.append(f"Hypothesis: the sign change between the development period ({describe_change(dev[b].improvement_pct)} "
                       f"QLIKE than {BASELINE_LABELS[b]}) and the holdout ({describe_change(hold[b].improvement_pct)}) at "
                       f"h = {h} may reflect regime dependence of the model's advantage rather than a stable edge; this "
                       "run does not test that. A test would compare errors conditional on the causal regime or on "
                       "recent volatility changes.")
        weak_years = [w for w in weak_periods(result, h) if w.kind == "year"]
        if weak_years:
            worst = max(weak_years, key=lambda w: w.worse_by_pct)
            out.append(f"Hypothesis: the ML model may adapt more slowly than the baselines after abrupt changes in "
                       f"volatility (its largest shortfall at h = {h} was in {worst.label}); this is a conjecture to be "
                       "checked with errors conditioned on volatility shocks, not an established finding.")
    t_ml = _net_metric(result, "net", "vt_ml", "n_trades") if result.backtest is not None else None
    t_hist = _net_metric(result, "net", "vt_hist", "n_trades") if result.backtest is not None else None
    if t_ml is not None and t_hist is not None and t_ml > t_hist:
        out.append(f"Hypothesis: the ML rule's higher trade count ({fmt_int(t_ml)} vs {fmt_int(t_hist)}) comes from "
                   "forecasts that vary more from day to day; smoothing the forecast or widening the rebalance band "
                   "might reduce costs without losing risk control. Untested.")
    for h in sorted(result.evaluations):
        hi = result.evaluations[h].holdout_intervals
        real, nom = as_float(hi.realized_coverage), as_float(hi.nominal)
        if real is not None and nom is not None and real < nom:
            out.append(f"Future work: realised holdout coverage at h = {h} was {fmt_pct(real)} against a nominal "
                       f"{fmt_pct(nom, 0)}; adaptive conformal methods that update the interval width online could "
                       "be evaluated.")
            break
    if result.is_synthetic:
        out.append("Future work: rerun the identical protocol on market data; results on SYNTHETIC DEMO DATA only "
                   "demonstrate that the pipeline works.")
    hint = next_tier_hint(result) if is_short(result) else None
    if hint:
        when = "with an earlier start date" if limited_by_start_date(result) else "when the history allows it"
        out.append(f"Future work: rerun as a full analysis {when}. {hint}")
    out += [
        "Future work: evaluate the same pre-registered protocol on a broad, fixed universe of tickers to reduce "
        "single-stock selection bias and to increase the number of independent observations.",
        "Future work: add a GARCH(1,1) or HAR-RV benchmark estimated with the same walk-forward protocol.",
        "Future work: use point-in-time price data with an explicit corporate-action history.",
        "Future work: study whether regime-conditional or blended forecasts (ML and EWMA) improve the holdout loss, "
        "with any such choice fixed on development data before looking at a new holdout.",
    ]
    return out


def _basic_future_work(result: "ResearchResult") -> list[str]:
    """Proposals for a basic analysis (there is no model, so there is nothing to hypothesise about)."""
    hint = next_tier_hint(result)
    when = ("with an earlier start date, so that the history is long enough" if hint and limited_by_start_date(result)
            else "once the history is long enough")
    out = [f"Future work: rerun {when} for a model to be trained and tested honestly. "
           f"{hint or basic_reason(result) + '.'}"]
    if result.is_synthetic:
        out.append("Future work: rerun on market data; results on SYNTHETIC DEMO DATA only demonstrate that the "
                   "pipeline works.")
    out.append("Future work: check how well the simple EWMA and historical-volatility estimates described this "
               "security's later volatility, once enough later sessions exist to score them out of sample.")
    return out


__all__ = [
    "NOT_TESTED",
    "QUESTIONS",
    "WeakPeriod",
    "coverage_shortfalls",
    "hypotheses_and_future_work",
    "measured_findings",
    "ml_vs_baselines_verdict",
    "money_metric",
    "research_notes",
    "sharpe_ranking",
    "weak_periods",
]
