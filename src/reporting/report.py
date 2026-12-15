"""Markdown research report generated from the measured results of one run.

``generate_markdown_report(result)`` returns a self-contained Markdown document. Every number
comes from the :class:`~src.pipeline.ResearchResult` (or its manifest); nothing is invented.
Measured findings and hypotheses / future work are separate sections. Synthetic runs carry a
"SYNTHETIC DEMO DATA" banner at the very top and bottom and in the title.

Formatting conventions (see ``src.reporting.markdown``): volatility in % (1 dp), forecast
losses with 4 decimals, relative improvements in % (1 dp), p-values with 3 decimals; the
backtest tables use the pre-formatted strings of ``StrategyComparison.metrics_display``, except
money, which is written in the listing currency ("$" only for USD).

Analysis tiers: every report states its tier right under the title (a quoted block with the
plain explanation). A short-history report has the same sections as a full one plus the
"less reliable: fewer test points" caveat, and says which components the short history could not
support. A basic analysis has no model, so its report has its own sections
(:data:`BASIC_REPORT_SECTIONS`): the simple estimates that were computed and, in "Not included,
and why", the model sections that are absent and the reason.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import pandas as pd

from src.config import BACKTEST_HORIZON, TRADING_DAYS
from src.reporting.markdown import (
    NA,
    as_float,
    bullet_list,
    fmt_date,
    fmt_int,
    fmt_loss,
    fmt_num,
    fmt_p,
    fmt_pct,
    fmt_pct_value,
    fmt_pp,
    fmt_range,
    fmt_vol,
    md_table,
)
from src.reporting.narrative import (
    QUESTIONS,
    STRATEGY_ORDER,
    hypotheses_and_future_work,
    measured_findings,
    money_metric,
    research_notes,
)
from src.reporting.summary import (
    BASELINE_LABELS,
    SHORT_CAVEAT,
    SYNTHETIC_BANNER,
    basic_reason,
    currency_text,
    data_mode_label,
    is_basic,
    is_short,
    listing_currency,
    model_config,
    model_label,
    money,
    next_tier_hint,
    not_included_notes,
    tier_info_of,
    tier_label_of,
    warning_groups,
    was_tuned,
)

if TYPE_CHECKING:  # pragma: no cover
    from src.pipeline import ResearchResult

logger = logging.getLogger(__name__)

REPORT_SECTIONS: tuple[str, ...] = (
    "Run metadata",
    "Research question",
    "Target definition",
    "Data and adjustment conventions",
    "Methodology and leakage prevention",
    "Forecast results",
    "Market regimes",
    "Feature importance",
    "Backtest",
    "Warnings",
    "Measured findings",
    "Hypotheses and future work",
    "Limitations",
    "Reproducibility",
)
#: Sections of a basic-analysis report (no model, so no forecast, regime, importance or backtest sections).
BASIC_REPORT_SECTIONS: tuple[str, ...] = (
    "Run metadata",
    "What this basic analysis is",
    "Data and adjustment conventions",
    "Recent volatility and simple estimates",
    "Typical move",
    "Compared with its own short history",
    "Not included, and why",
    "Warnings",
    "Measured findings",
    "Hypotheses and future work",
    "Limitations",
    "Reproducibility",
)
MODEL_ROWS: tuple[str, ...] = ("ml", "hist", "ewma")
#: Backtest metrics that are amounts of money (written in the listing currency).
MONEY_METRICS: frozenset[str] = frozenset({"total_costs"})
BACKTEST_METRICS: tuple[str, ...] = (
    "cumulative_return", "cagr", "ann_vol", "sharpe", "sortino", "max_drawdown", "calmar", "avg_exposure",
    "turnover_annual", "total_costs", "total_costs_pct", "n_trades", "var_95", "es_95", "n_days",
)


def _banner() -> str:
    return f"> **{SYNTHETIC_BANNER}.** Nothing in this report describes a real security or real market prices."


def _model_names(result: "ResearchResult") -> dict[str, str]:
    m = model_config(result)
    return {"ml": f"ML ({result.config.model.model})", "hist": f"Historical vol ({m.hist_vol_window}d)",
            "ewma": f"EWMA (λ={m.ewma_lambda})"}


# ---------------------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------------------
def _section_metadata(result: "ResearchResult") -> str:
    meta = result.data_meta
    man = result.manifest or {}
    code = man.get("code_version", {}) or {}
    code_text = (f"git {code['git_commit']}{' (uncommitted changes)' if code.get('git_dirty') else ''}"
                 if code.get("git_commit") else f"source SHA-256 {code.get('source_sha256', NA)}")
    rows = [
        ("Run ID", result.run_id),
        ("Created (UTC)", result.created_at),
        ("Data mode", data_mode_label(result)),
        ("Analysis tier", tier_label_of(result)),
        ("Ticker", result.ticker),
        *_listing_rows(result),
        ("Data coverage", f"{fmt_range(meta.first_date, meta.last_date)} ({fmt_int(meta.n_rows)} sessions)"),
        ("Requested range", fmt_range(meta.requested_start, meta.requested_end)),
        ("Provider", f"{meta.provider} ({meta.provider_version})"),
        ("Retrieved at (UTC)", f"{meta.retrieved_at}{' (loaded from local cache)' if meta.from_cache else ''}"),
        ("Data snapshot SHA-256", meta.snapshot_hash),
        ("Configuration hash", man.get("config_hash") or result.config.config_hash()),
        ("Code version", code_text),
        ("Model", f"{model_label(result)} (`{result.config.model.model}`)" if not is_basic(result)
         else "None: basic analysis (no model could be tested with this history)"),
        ("Selected horizon", f"{result.config.horizon} sessions (computed: {', '.join(str(h) for h in sorted(result.forecasts))})"
         if not is_basic(result) else f"{result.config.horizon} sessions (typical move only)"),
        ("Benchmark features", "used" if result.benchmark_features_used else "not used"),
        ("Last session", f"{fmt_date(result.last_session)} (end-of-day data, not live prices)"),
    ]
    return md_table(["Item", "Value"], rows, align=["l", "l"])


def _listing_rows(result: "ResearchResult") -> list[tuple[str, str]]:
    """Listing currency (always) and the exchange / instrument type when the provider reported them."""
    meta = result.data_meta
    rows = [("Price units" if result.is_synthetic else "Listing currency", currency_text(result))]
    if not result.is_synthetic:
        if getattr(meta, "exchange", None):
            rows.append(("Exchange", str(meta.exchange)))
        if getattr(meta, "instrument_type", None):
            rows.append(("Instrument type", str(meta.instrument_type)))
    return rows


def _tier_block(result: "ResearchResult") -> str:
    """The quoted tier statement shown right under the title of every report."""
    info = tier_info_of(result)
    explanation = str(info.get("explanation") or "").strip()
    if is_short(result):
        head = f"**Analysis tier: {tier_label_of(result)} ({SHORT_CAVEAT.lower()}).**"
    elif is_basic(result):
        head = f"**Analysis tier: {tier_label_of(result)} (no machine-learning model).**"
    else:
        head = f"**Analysis tier: {tier_label_of(result)}.**"
    hint = next_tier_hint(result)
    return "> " + " ".join(p for p in (head, explanation, hint or "") if p)


def _short_profile_text(result: "ResearchResult") -> str:
    """The short-history profile the models used (from ``result.effective_config``)."""
    from src.config import SHORT_PROFILE_MAX_LOOKBACK
    from src.features.engineering import FEATURE_SPECS

    eff = getattr(result, "effective_config", None) or result.config
    m, user = eff.model, result.config.model
    left_out = [n for n, sp in FEATURE_SPECS.items() if int(sp.lookback) > SHORT_PROFILE_MAX_LOOKBACK]
    return (f"**Short-history profile ({SHORT_CAVEAT.lower()}).** Derived from the configuration because the history "
            f"is too short for the full protocol: minimum training {m.min_train_size} rows (configured "
            f"{user.min_train_size}), calibration {m.calibration_size} rows (minimum {m.min_calibration_size}), "
            f"final holdout at least {m.min_holdout_size} rows, {m.n_dev_folds} development folds, no "
            f"hyper-parameter tuning, a {eff.features.warmup}-session feature warm-up and only inputs with a lookback "
            f"of at most {SHORT_PROFILE_MAX_LOOKBACK} sessions ({', '.join(left_out)} left out). The recorded "
            "configuration hash is that of the configuration as entered; the manifest also records this profile.")


def _section_target(result: "ResearchResult") -> str:
    h = result.config.horizon
    return "\n".join([
        "The forecast target on row *t* is the annualised realised volatility over the next *h* sessions:",
        "",
        "```",
        "sigma_(t,h) = sqrt((252 / h) * sum_{i=1..h} r_(t+i)^2)",
        "r_t         = ln(P_t / P_(t-1))      (P = split- and dividend-adjusted close)",
        "```",
        "",
        bullet_list([
            f"Annualisation uses the {TRADING_DAYS}-session convention; values are decimals internally "
            "(0.20 = 20%) and are shown as percentages in this report.",
            f"The forecast is made with information up to the close of *t*; the selected horizon is h = {h} "
            f"sessions (computed: {', '.join(str(x) for x in sorted(result.forecasts))}).",
            "The last *h* rows have no target yet: they are used for inference only, never for training or "
            "evaluation.",
            "Forecast losses: MAE and RMSE in decimal volatility units (0.0100 = 1 volatility point) and QLIKE on "
            "the variance scale, `QLIKE = s2/f2 - ln(s2/f2) - 1` with `s2 = y^2`, `f2 = forecast^2` (0 for a perfect "
            "forecast; under-prediction is penalised more than over-prediction).",
        ]),
    ])


def _quality_table(report: Any) -> str:
    if report is None or not report.issues:
        return "No data-quality issues were flagged."
    rows = [(i.severity, i.code, fmt_int(i.count), i.message) for i in report.issues]
    return md_table(["Severity", "Code", "Count", "Message"], rows, align=["l", "l", "r", "l"])


def _section_data(result: "ResearchResult") -> str:
    meta = result.data_meta
    uses = ("The volatility estimates use split- and dividend-adjusted closes" if is_basic(result) else
            "Features, targets and backtests all use the same adjusted open/high/low/close prices")
    parts = [
        f"**Adjustment convention.** {meta.adjustment}",
        "",
        f"{uses}; the 'latest close' shown in the app is the provider's reported close (`raw_close`), used for "
        "display only. End-of-day data are never described as live prices.",
    ]
    if not result.is_synthetic:
        parts += ["", "Free historical data are not point-in-time certified: the provider may revise history, and "
                      "the back-adjustment changes the whole history whenever a new split or dividend occurs."]
    if meta.notes:
        parts += ["", "**Data notes**", bullet_list(meta.notes)]
    parts += ["", f"**Data-quality checks ({result.ticker}).** Rows: {fmt_int(result.quality.n_raw)} raw, "
                  f"{fmt_int(result.quality.n_clean)} after cleaning. Nothing was filled or interpolated.", "",
              _quality_table(result.quality)]
    if result.benchmark_meta is not None:
        bm = result.benchmark_meta
        parts += ["", f"**Benchmark {bm.ticker}.** {fmt_range(bm.first_date, bm.last_date)} "
                      f"({fmt_int(bm.n_rows)} sessions), snapshot SHA-256 `{bm.snapshot_hash}`. Benchmark data are aligned "
                      "to the stock's dates without filling.", "", _quality_table(result.benchmark_quality)]
    other = [n for n in result.notes if n not in meta.notes]
    if other:
        parts += ["", "**Run notes**", bullet_list(other)]
    return "\n".join(parts)


def _section_methodology(result: "ResearchResult") -> str:
    from src.models.ml import MODEL_DESCRIPTIONS

    cfg = model_config(result)
    rows = []
    for h in sorted(result.forecasts):
        wf = result.forecasts[h]
        segs = ((result.manifest or {}).get("forecasts", {}).get(str(h), {}) or {}).get("segments", {})
        seg = lambda k: segs.get(k, {})  # noqa: E731
        rows.append((
            str(h), fmt_date(wf.oos_start), fmt_int(len(wf.refits)), fmt_int(wf.calibration_size),
            f"{fmt_range(seg('dev').get('start'), seg('dev').get('end'))} (n={fmt_int(seg('dev').get('n'))})",
            fmt_int(seg("gap").get("n")),
            f"{fmt_range(seg('holdout').get('start'), seg('holdout').get('end'))} (n={fmt_int(seg('holdout').get('n'))})",
            fmt_int(seg("unlabeled").get("n")),
        ))
    seg_table = md_table(["h", "First OOS forecast", "Refits", "Calibration rows", "Development rows", "Gap rows",
                          "Holdout rows", "Unlabelled rows"], rows)
    tuning_parts: list[str] = []
    for h in sorted(result.forecasts):
        wf = result.forecasts[h]
        if wf.tuning is not None and len(wf.tuning) > 1:
            trows = [(fmt_int(r["candidate"]), str(r["params"]), fmt_loss(r["dev_qlike"]), fmt_int(r["dev_n"]),
                      "yes" if bool(r["selected"]) else "") for _, r in wf.tuning.iterrows()]
            tuning_parts += [f"Tuning candidates, h = {h} (mean QLIKE on development rows only):", "",
                             md_table(["Candidate", "Parameters", "Dev QLIKE", "Dev n", "Selected"], trows,
                                      align=["r", "l", "r", "r", "c"]), ""]
        else:
            tuning_parts += [f"h = {h}: no hyper-parameter search; parameters `{wf.params}`.", ""]
    point = ("**Point and companion models.** At each refit the point forecast comes from a model trained on every "
             "label observable at that date; a companion model of the same specification, trained only on rows "
             "before a held-back calibration segment, predicts that segment, and the empirical quantiles of its log "
             "errors define the interval `[f * exp(q_lo), f * exp(q_hi)]` around the point forecast *f* "
             "(lower bound never negative)." if cfg.point_model_training == "all_observable"
             else "**Strict split layout.** The point model is trained only on rows before the calibration segment "
                  "and the empirical quantiles of its own log errors on that segment define the interval.")
    return "\n".join([
        bullet_list([
            "**Features.** All features are trailing statistics that use data up to the close of *t* only (no "
            "centred windows, no back-filling, no normalisation with full-sample statistics). Learned "
            "preprocessing sits inside scikit-learn pipelines fitted on each training window.",
            f"**Walk-forward.** The model is refitted every {cfg.refit_every} sessions on an "
            f"{'expanding window' if cfg.max_train_size is None else f'rolling window of {cfg.max_train_size} rows'} "
            f"(minimum {cfg.min_train_size} training rows). A refit at session *T* uses only rows whose target "
            "was observable at *T* (rows p ≤ T − h). Predictions for the following sessions are stored "
            "as historical out-of-sample forecasts.",
            "**Purging.** Training targets of the calibration (companion) model end before the calibration segment "
            "begins, so no training target window overlaps a calibration target window.",
            f"**Segments.** Labelled out-of-sample rows are split into development rows ({cfg.n_dev_folds} folds), "
            f"a purge gap of *h* rows and a final holdout (at least {cfg.holdout_fraction:.0%} of the rows, minimum "
            f"{cfg.min_holdout_size}). The holdout is never used for any choice.",
            (f"**Tuning.** {'On' if cfg.tune else 'Off'}: candidates are compared by mean QLIKE on development rows "
             f"only, using a coarser {cfg.tuning_refit_every}-session refit schedule. Development results of the "
             "selected configuration are therefore optimistic." if cfg.tune else
             "**Tuning.** Off: the default parameters were used."),
            point,
            f"**Intervals.** Nominal coverage {fmt_pct(cfg.interval_coverage, 0)}; the recent-error check compares "
            f"the last {cfg.recent_error_window} labelled out-of-sample errors with the calibration errors.",
            "**Latest forecast.** Made by a separate fit at the last session; it is never part of the historical "
            "evaluation or the backtest.",
            "**Baselines.** Historical volatility (trailing "
            f"{cfg.hist_vol_window}-session RMS of log returns) and EWMA (λ = {cfg.ewma_lambda}) are scored on "
            "exactly the same timestamps as the ML model.",
        ]),
        "",
        f"**Model: {model_label(result)}.** " + MODEL_DESCRIPTIONS.get(cfg.model, "").strip(),
        "",
        *([_short_profile_text(result), ""] if is_short(result) else []),
        seg_table,
        "",
        *tuning_parts,
    ]).strip()


def _loss_table(result: "ResearchResult", losses: pd.DataFrame) -> str:
    names = _model_names(result)
    rows = []
    for m in MODEL_ROWS:
        if m not in losses.index:
            continue
        r = losses.loc[m]
        rows.append((names[m], fmt_loss(r["MAE"]), fmt_loss(r["RMSE"]), fmt_loss(r["QLIKE"]), fmt_int(r["n"]),
                     fmt_range(r["start"], r["end"])))
    return md_table(["Model", "MAE", "RMSE", "QLIKE", "n", "Dates"], rows)


def _comparison_table(result: "ResearchResult", h: int) -> str:
    ev = result.evaluations[h]
    rows = []
    for seg, frame in (("holdout", ev.holdout_comparison), ("dev", ev.dev_comparison)):
        for idx, r in frame.iterrows():
            base = str(idx).replace("ml vs ", "")
            rows.append((seg, f"ML vs {BASELINE_LABELS.get(base, base)}", fmt_pct_value(r["qlike_improvement_pct"], signed=True),
                         fmt_pct_value(r["mae_improvement_pct"], signed=True), fmt_pct_value(r["rmse_improvement_pct"], signed=True),
                         fmt_num(r["dm_stat_qlike"]), fmt_p(r["dm_pvalue_qlike"]), fmt_int(r["n"]), str(r["verdict"])))
    return md_table(["Segment", "Comparison", "QLIKE impr.", "MAE impr.", "RMSE impr.", "DM stat", "DM p", "n",
                     "Verdict"], rows)


def _per_fold_table(ev: Any) -> str:
    pf = ev.per_fold
    if pf is None or pf.empty:
        return "No per-fold results."
    rows = []
    for fold, r in pf.iterrows():
        rows.append((str(fold), str(r["segment"]), fmt_range(r["start"], r["end"]), fmt_int(r["n"]),
                     fmt_loss(r["qlike_ml"]), fmt_loss(r["qlike_hist"]), fmt_loss(r["qlike_ewma"]),
                     fmt_pct_value(r["ml_vs_hist_pct"], signed=True), fmt_pct_value(r["ml_vs_ewma_pct"], signed=True)))
    return md_table(["Fold", "Segment", "Dates", "n", "QLIKE ML", "QLIKE hist", "QLIKE EWMA", "ML vs hist",
                     "ML vs EWMA"], rows)


def _per_year_table(ev: Any) -> str:
    py = ev.per_year
    if py is None or py.empty:
        return "No per-year results."
    rows = []
    for year, r in py.iterrows():
        rows.append((str(year), str(r["segment"]), fmt_range(r["start"], r["end"]), fmt_int(r["n"]),
                     fmt_loss(r["qlike_ml"]), fmt_loss(r["qlike_hist"]), fmt_loss(r["qlike_ewma"]),
                     BASELINE_LABELS.get(str(r["best_baseline"]), str(r["best_baseline"])),
                     fmt_pct_value(r["ml_vs_best_baseline_pct"], signed=True)))
    return md_table(["Year", "Segment", "Dates", "n", "QLIKE ML", "QLIKE hist", "QLIKE EWMA", "Best baseline",
                     "ML vs best"], rows)


def _interval_section(ev: Any) -> str:
    rows = []
    for diag in (ev.dev_intervals, ev.holdout_intervals):
        seg = getattr(diag, "segment", None) or ("dev" if diag is ev.dev_intervals else "holdout")
        gap = (as_float(diag.realized_coverage) - as_float(diag.nominal)
               if as_float(diag.realized_coverage) is not None and as_float(diag.nominal) is not None else None)
        rows.append((seg, fmt_pct(diag.nominal, 0), fmt_pct(diag.realized_coverage), fmt_pp(gap), fmt_int(diag.n),
                     fmt_vol(diag.avg_width), fmt_range(diag.start, diag.end)))
    parts = [md_table(["Segment", "Nominal", "Realised", "Realised − nominal", "n", "Avg width", "Dates"], rows)]
    fold_rows = []
    for diag in (ev.dev_intervals, ev.holdout_intervals):
        if diag.by_fold is None or diag.by_fold.empty:
            continue
        for fold, r in diag.by_fold.iterrows():
            fold_rows.append((str(fold), str(r.get("segment", "")), fmt_pct(r.get("realized_coverage")),
                              fmt_int(r.get("n")), fmt_vol(r.get("avg_width")), fmt_range(r.get("start"), r.get("end"))))
    if fold_rows:
        parts += ["", md_table(["Fold", "Segment", "Realised coverage", "n", "Avg width", "Dates"], fold_rows)]
    warns = list(ev.dev_intervals.warnings) + list(ev.holdout_intervals.warnings)
    if warns:
        parts += ["", bullet_list(warns)]
    parts += ["", "Consecutive targets overlap and volatility clusters, so interval hits are strongly autocorrelated; "
                  "realised coverage is an estimate with sampling error and nominal coverage is not guaranteed."]
    return "\n".join(parts)


def _latest_block(result: "ResearchResult", h: int) -> str:
    lf = result.forecasts[h].latest
    items = [
        f"Point forecast: **{fmt_vol(lf.point)}** annualised volatility over the next {h} sessions, made at the close "
        f"of {fmt_date(lf.date)}.",
        f"{fmt_pct(lf.coverage, 0)} interval: {fmt_vol(lf.lower)} to {fmt_vol(lf.upper)} (calibrated on "
        f"{fmt_int(lf.n_cal)} rows, {fmt_range(lf.cal_start, lf.cal_end)}; companion model trained through "
        f"{fmt_date(lf.cal_model_train_end)}).",
        f"Baselines at the same close: historical volatility {fmt_vol(lf.hist_vol)}, EWMA {fmt_vol(lf.ewma_vol)}.",
        f"Training cutoff: rows {fmt_range(lf.train_start, lf.train_end)} ({fmt_int(lf.n_train)} rows); the last "
        f"training label became observable at the close of {fmt_date(lf.train_end_label_date)}.",
    ]
    ratio = as_float(getattr(lf, "recent_error_ratio", None))
    if ratio is not None:
        items.append(f"Recent-error ratio (recent out-of-sample errors / calibration errors): {fmt_num(ratio)}.")
    items += [f"Warning: {w}" for w in lf.warnings]
    return bullet_list(items)


def _gjr_section(result: "ResearchResult", horizon: int) -> str:
    comparison = result.gjr_holdout.get(horizon)
    if comparison is None:
        return ""
    title = "**Additional holdout comparison with GJR-GARCH**"
    if comparison.reason:
        return f"{title}\n\nUnavailable. {comparison.reason}"
    s = comparison.summary
    interval = (f"Pointwise 95% basic interval [{s['lo']:+.5f}, {s['hi']:+.5f}] from "
                f"{s['draws']:,} circular resamples in blocks of {s['block']} sessions."
                if s["lo"] is not None else "Fewer than four 63-session blocks. No interval reported.")
    return (f"{title}\n\nOn the same {s['n']:,} dates, mean QLIKE was {s['ml_qlike']:.5f} for the selected model "
            f"and {s['gjr_qlike']:.5f} for GJR-GARCH. GJR minus model was {s['delta']:+.5f}. "
            f"Positive values favour the selected model. {interval}\n\n"
            f"GJR used {s['refits']} matched refits with {s['min_returns']:,} to {s['max_returns']:,} daily "
            "returns and daily updates. This descriptive check has no role in selection or risk sizing.")


def _section_results(result: "ResearchResult") -> str:
    parts: list[str] = []
    for h in sorted(result.evaluations):
        ev = result.evaluations[h]
        tag = " — selected horizon" if h == result.config.horizon else ""
        tag += f" (used by the backtest)" if h == BACKTEST_HORIZON else ""
        dev_note = ("Development rows were used to select the hyper-parameters, so these results are optimistic."
                    if was_tuned(result, h) else "No hyper-parameter search was run in this run.")
        parts += [
            f"### Horizon h = {h} sessions{tag}",
            "",
            "**Latest forecast (FORECAST, not an observation)**",
            "",
            _latest_block(result, h),
            "",
            "**Holdout losses (OUT-OF-SAMPLE, primary test)**",
            "",
            _loss_table(result, ev.holdout_losses),
            "",
            _gjr_section(result, h),
            "",
            f"**Development-period losses (out-of-sample, optimistic)** — {dev_note}",
            "",
            _loss_table(result, ev.dev_losses),
            "",
            "**ML versus baselines** (improvement = 100 × (baseline loss − ML loss) / baseline loss; positive "
            "= ML better; verdict 'better'/'worse' only if the approximate Diebold-Mariano p < 0.05)",
            "",
            _comparison_table(result, h),
            "",
            str(ev.headline.get("summary", "")),
            "",
            "**Results by validation fold** (D1..Dk development folds, H holdout)",
            "",
            _per_fold_table(ev),
            "",
            "**Results by calendar year** (best baseline chosen per year, a demanding comparison)",
            "",
            _per_year_table(ev),
            "",
            "**Prediction-interval coverage**",
            "",
            _interval_section(ev),
            "",
        ]
    from src.evaluation.metrics import DM_APPROXIMATION_NOTE

    parts.append(DM_APPROXIMATION_NOTE)
    return "\n".join(parts).strip()


def _section_regimes(result: "ResearchResult") -> str:
    from src.regimes.labeling import REGIME_DISCLAIMER, RETROSPECTIVE_LABEL, format_state

    rg = result.regimes
    if rg is None:
        reason = " ".join(n for n in not_included_notes(result) if "regime" in n.lower())
        return (f"Not included in this {tier_label_of(result).lower()}. "
                + (reason or "The regime model was not fitted.") + f"\n\n> {REGIME_DISCLAIMER}")
    cur = rg.current or {}
    parts: list[str] = []
    if cur.get("state_id") is not None:
        probs = dict(cur.get("probabilities") or {})
        parts += [
            f"**Current state (MODEL PROBABILITY):** {format_state(cur['state_id'], cur.get('label'))} for the session "
            f"of {fmt_date(cur.get('date'))}, membership probability {fmt_pct(cur.get('probability'))} "
            f"(fit on {fmt_range(cur.get('fit_train_start'), cur.get('fit_train_end'))}).",
            "",
            md_table(["State", "Membership probability"],
                     [(str(k), fmt_pct(v)) for k, v in probs.items()]),
            "",
        ]
        if cur.get("method"):
            parts += [str(cur["method"]), ""]
    parts += [f"> {REGIME_DISCLAIMER}", ""]
    prof = rg.profiles
    if prof is not None and not prof.empty:
        cols = [("ann_vol", "Ann. vol", fmt_vol), ("mom_20", "mom_20", fmt_pct), ("mom_60", "mom_60", fmt_pct),
                ("efficiency_60", "Efficiency 60", lambda v: fmt_num(v, 2)), ("drawdown_252", "Drawdown 252", fmt_pct),
                ("weight", "Training share", fmt_pct), ("n_train_rows", "Training rows", fmt_int)]
        cols = [c for c in cols if c[0] in prof.columns]
        rows = []
        for sid, r in prof.iterrows():
            rows.append([format_state(sid, r.get("label")) if "label" in prof.columns else f"S{sid}"]
                        + [fn(r.get(c)) for c, _, fn in cols])
        parts += ["**State profiles** (training-period averages of the latest fit; descriptions are statistical "
                  "groupings, not economic facts)", "",
                  md_table(["State"] + [label for _, label, _ in cols], rows), ""]
    if rg.transitions is not None and not rg.transitions.empty:
        tr = rg.transitions
        rows = [[f"S{i}"] + [fmt_pct(tr.loc[i, j]) for j in tr.columns] for i in tr.index]
        parts += ["**Transition probabilities** between consecutive causal assignments (row = from, column = to):", "",
                  md_table(["From → to"] + [f"S{j}" for j in tr.columns], rows), ""]
    else:
        parts += [f"Transition statistics are not shown: fewer than {result.config.regime.min_transition_obs} causal "
                  "observations are available.", ""]
    if rg.avg_duration:
        parts += ["Average run length of causal assignments: " + ", ".join(
            f"S{k} {fmt_num(v, 1)} sessions" for k, v in dict(rg.avg_duration).items()) + ".", ""]
    refits = rg.refits
    if refits is not None and len(refits):
        n_flag = int(refits["relabel_warning"].sum()) if "relabel_warning" in refits else 0
        parts += [f"Causal walk-forward assignments start on {fmt_date(rg.oos_start)}; {len(refits)} fits, of which "
                  f"{n_flag} flagged a large move of a matched state's mean (state meaning may have changed).", ""]
    if rg.retrospective is not None:
        parts += ["A full-sample (retrospective) fit also exists for this run; wherever it is shown it carries the "
                  f"label: *{RETROSPECTIVE_LABEL}*", ""]
    return "\n".join(parts).strip()


def _section_importance(result: "ResearchResult") -> str:
    from src.features.engineering import FEATURE_SPECS

    imp = result.importance
    if imp is None:
        reason = [w for w in result.warnings if w.lower().startswith("feature importance")]
        return "Feature importance is not available for this run." + (f" {reason[0]}" if reason else "")
    parts = [f"Block permutation importance on the **{imp.segment}** ({fmt_range(imp.start, imp.end)}, "
             f"n = {fmt_int(imp.n_eval)} forecasts, h = {result.config.horizon}); metric: increase in mean {imp.metric} "
             f"when a feature is shuffled in blocks of {imp.block_length} sessions ({imp.n_repeats} repeats; "
             f"{getattr(imp, 'n_models', 0)} walk-forward models). Larger = the models relied on it more.", ""]
    table = imp.table.sort_values("rank").head(10) if imp.table is not None else pd.DataFrame()
    if not table.empty:
        rows = []
        for _, r in table.iterrows():
            spec = FEATURE_SPECS.get(str(r["feature"]))
            rows.append((fmt_int(r["rank"]), str(r["feature"]), str(r["group"]), fmt_loss(r["mean_increase"]),
                         fmt_loss(r["std_increase"]), fmt_pct_value(r["rel_increase_pct"]),
                         spec.description if spec else ""))
        parts += [md_table(["Rank", "Feature", "Group", "Mean QLIKE increase", "Std", "Relative", "Definition"], rows,
                           align=["r", "l", "l", "r", "r", "r", "l"]), ""]
    gt = imp.group_table
    if gt is not None and not gt.empty:
        rows = [(fmt_int(r["rank"]), str(r["group"]), fmt_int(r["n_features"]), fmt_loss(r["mean_increase"]),
                 fmt_pct_value(r["rel_increase_pct"])) for _, r in gt.sort_values("rank").iterrows()]
        parts += ["Feature groups permuted jointly:", "",
                  md_table(["Rank", "Group", "Features", "Mean QLIKE increase", "Relative"], rows), ""]
    caveats = list(getattr(imp, "caveats", []) or [])
    if caveats:
        parts += ["**Caveats**", bullet_list(caveats), ""]
    if imp.warnings:
        parts += [bullet_list(imp.warnings), ""]
    return "\n".join(parts).strip()


def _metrics_table(result: "ResearchResult", section: str) -> str | None:
    from src.backtesting.risk import METRIC_LABELS

    disp = (result.backtest.metrics_display or {}).get(section)
    if disp is None or disp.empty:
        return None
    strategies = [s for s in STRATEGY_ORDER if s in disp.index]
    rows = []
    for m in BACKTEST_METRICS:
        if m in disp.columns:
            rows.append([METRIC_LABELS.get(m, m)] + [
                money_metric(result, section, s, m, short=True) if m in MONEY_METRICS else str(disp.loc[s, m])
                for s in strategies])
    return md_table(["Metric"] + [result.backtest.labels.get(s, s) for s in strategies], rows)


def _money_units(result: "ResearchResult") -> str:
    """Where the backtest's money values (capital, costs) come from: the listing currency."""
    if result.is_synthetic:
        return "Money values (capital, costs) are in simulated price units."
    if listing_currency(result) is None:
        return "Money values (capital, costs) are in the listing currency, which the provider did not report."
    return f"Money values (capital, costs) are in the listing currency: {currency_text(result)}."


def _section_backtest(result: "ResearchResult") -> str:
    bt = result.backtest
    if bt is None:
        reason = next((w for w in result.warnings if w.lower().startswith("backtest not available")), "")
        return (f"Not available in this {tier_label_of(result).lower()}: there are too few out-of-sample "
                "forecasts to simulate the volatility-targeting rules." + (f" {reason}" if reason else ""))
    a = bt.assumptions or {}
    parts = [
        f"All figures in this section are **SIMULATED** on historical out-of-sample {BACKTEST_HORIZON}-session "
        f"forecasts, {fmt_range(bt.start, bt.end)} ({fmt_int(a.get('n_sessions'))} sessions). They are not trading "
        "results or recommendations.",
        "",
        "**Assumptions**",
        bullet_list([
            f"Weight rule: {a.get('weight_rule', NA)} Target volatility {fmt_pct(a.get('target_vol'), 0)}, maximum weight "
            f"{fmt_num(a.get('max_weight'), 2)}.",
            f"Leverage and shorting: {a.get('leverage_and_shorting', NA)}",
            f"Transaction costs: commission {fmt_num(a.get('commission_bps'), 1)} bps + slippage "
            f"{fmt_num(a.get('slippage_bps'), 1)} bps = {fmt_num(a.get('cost_per_side_bps'), 1)} bps per side. "
            f"{a.get('costs_note', '')}",
            a.get("cash_rate_note", ""),
            f"Rebalance band: {fmt_num(a.get('rebalance_band'), 2)}; initial capital {fmt_num(a.get('initial_capital'), 0)}.",
            _money_units(result),
            a.get("execution_convention", ""),
            a.get("exit_cost_convention", ""),
            a.get("price_adjustment", ""),
            a.get("signal_dates", ""),
            a.get("metric_conventions", ""),
        ]),
        "",
    ]
    for section, title in (("net", "Full period, net of costs"), ("gross", "Full period, gross (zero costs)"),
                           ("holdout", "Holdout sub-period, net of costs")):
        table = _metrics_table(result, section)
        if table is None:
            if section == "holdout":
                parts += [f"**{title}:** not available.", ""]
            continue
        parts += [f"**{title}**", "", table, ""]
        if section == "holdout" and a.get("holdout_convention"):
            parts += [str(a["holdout_convention"]), ""]
    cs = bt.cost_sensitivity
    if cs is not None and not cs.empty:
        levels = sorted({float(v) for v in cs.index.get_level_values("cost_bps")})
        rows = []
        for bps in levels:
            row = [fmt_num(bps, 0)]
            for s in STRATEGY_ORDER:
                try:
                    rec = cs.loc[(bps, s)]
                    row.append(f"{fmt_num(rec['sharpe'])} / {fmt_pct(rec['cagr'])}")
                except KeyError:
                    row.append(NA)
            rows.append(row)
        parts += ["**Cost sensitivity** (Sharpe / CAGR at each total per-side cost)", "",
                  md_table(["Cost (bps per side)"] + [bt.labels.get(s, s) for s in STRATEGY_ORDER], rows), "",
                  str(a.get("cost_sensitivity_note", "")), ""]
    rs = bt.risk_sizing
    if rs is not None and not rs.empty:
        rows = []
        for s in STRATEGY_ORDER:
            if s not in rs.index:
                continue
            r = rs.loc[s]
            rows.append((bt.labels.get(s, s), fmt_pct(r.get("avg_exposure")), fmt_pct(r.get("realized_vol")),
                         fmt_pct(r.get("target_vol"), 0) if bool(r.get("targets_vol")) else "none",
                         fmt_pct(r.get("pct_windows_above_target"))))
        parts += ["**Risk sizing**", "", md_table(["Strategy", "Avg exposure", "Realised vol", "Target",
                                                  "63-session windows above target"], rows), ""]
    ann = bt.annual_returns
    if ann is not None and not ann.empty:
        rows = [[str(y)] + [fmt_pct(ann.loc[y, s]) for s in STRATEGY_ORDER if s in ann.columns] for y in ann.index]
        parts += ["**Calendar-year net returns**", "",
                  md_table(["Year"] + [bt.labels.get(s, s) for s in STRATEGY_ORDER if s in ann.columns], rows), "",
                  str(a.get("annual_returns_note", "")), ""]
    parts += [f"**Interpretation.** {a.get('interpretation', '')}"]
    if bt.warnings:
        parts += ["", bullet_list(bt.warnings)]
    return "\n".join(p for p in parts if p is not None).strip()


def _section_warnings(result: "ResearchResult") -> str:
    groups = warning_groups(result)
    parts = []
    for name, items in groups.items():
        if items:
            parts += [f"**{name}**", bullet_list(items), ""]
    return "\n".join(parts).strip() or "No warnings were raised."


def _section_reproducibility(result: "ResearchResult") -> str:
    man = result.manifest or {}
    env = man.get("environment", {}) or {}
    rows = [(k, str(v)) for k, v in env.items()]
    cfg = result.config
    meta = result.data_meta
    cmd = ["python scripts/run_research.py", f"--ticker {result.ticker}"]
    bench = cfg.data.benchmark
    cmd.append(f"--benchmark {bench if bench and cfg.features.include_benchmark_features else 'none'}")
    cmd += [f"--start {cfg.data.start}", f"--end {meta.requested_end}", f"--horizon {cfg.horizon}",
            f"--model {cfg.model.model}"]
    if result.is_synthetic:
        cmd += ["--synthetic", f"--seed {cfg.data.synthetic_seed}"]
    if not cfg.model.tune:
        cmd.append("--no-tune")
    seeds = man.get("random_seeds", {}) or {}
    return "\n".join([
        "**Tested dependency versions (this run)**",
        "",
        md_table(["Package", "Version"], rows, align=["l", "l"]) if rows else "Not recorded.",
        "",
        "Random seeds: " + (", ".join(f"{k} {v}" for k, v in seeds.items()) or NA) + ".",
        "",
        "**Rerun from the command line**",
        "",
        "```",
        " ".join(cmd),
        "```",
        "",
        "or reproduce the exact configuration (including every non-default setting) from the exported "
        "configuration file: `python scripts/run_research.py --config <config JSON from the export bundle>`.",
        "",
        bullet_list([
            f"Configuration hash of this run: `{man.get('config_hash') or cfg.config_hash()}` (passing an explicit "
            "`--end` date changes the hash when the original configuration had no end date, but not the data).",
            f"Data snapshot SHA-256: `{meta.snapshot_hash}`. Market data are read from the local Parquet cache for "
            "the same ticker and date range unless `--refresh` is given; re-downloaded data may differ because the "
            "provider revises history, which the snapshot hash would reveal.",
            ("Model fits are deterministic given the configuration, the data and the seeds." if not is_basic(result)
             else "The simple estimates are deterministic given the configuration and the data (no model is fitted)."),
        ]),
    ])


# ---------------------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------------------
def generate_markdown_report(result: "ResearchResult") -> str:
    """Full Markdown research report for ``result`` (see module docstring)."""
    if is_basic(result):
        return _basic_report(result)
    notes = dict(research_notes(result))
    tag = ", short-history analysis" if is_short(result) else ""
    title = f"VolatilityLab research report: {result.ticker} ({result.config.horizon}-session horizon{tag})"
    if result.is_synthetic:
        title = f"SYNTHETIC DEMO DATA — {title}"
    out: list[str] = []
    if result.is_synthetic:
        out += [_banner(), ""]
    out += [f"# {title}", "",
            "_Educational research output generated automatically from the measured results of one run. Not "
            "investment advice and not a trading recommendation. Observed data, forecasts, out-of-sample "
            "evaluations, model probabilities and simulated backtests are labelled as such._", "",
            _tier_block(result), ""]
    sections = [
        ("Run metadata", _section_metadata(result)),
        ("Research question", notes[QUESTIONS[0]]),
        ("Target definition", _section_target(result)),
        ("Data and adjustment conventions", _section_data(result)),
        ("Methodology and leakage prevention", _section_methodology(result) + "\n\n**How leakage was prevented**\n\n"
         + notes[QUESTIONS[3]]),
        ("Forecast results", "**Did ML beat simple baselines?** " + notes[QUESTIONS[4]] + "\n\n"
         + _section_results(result) + "\n\n**In which periods did it struggle?**\n\n" + notes[QUESTIONS[5]]),
        ("Market regimes", _section_regimes(result)),
        ("Feature importance", _section_importance(result)),
        ("Backtest", _section_backtest(result) + "\n\n**How sensitive were results to costs?**\n\n" + notes[QUESTIONS[6]]),
        ("Warnings", _section_warnings(result)),
        ("Measured findings", "Measured on this run's data (not predictions of future performance):\n\n"
         + bullet_list(measured_findings(result))),
        ("Hypotheses and future work", "The items below are **not** established findings; they are untested "
         "explanations or proposals.\n\n" + bullet_list(hypotheses_and_future_work(result))),
        ("Limitations", notes[QUESTIONS[7]]),
        ("Reproducibility", _section_reproducibility(result)),
    ]
    for i, (name, body) in enumerate(sections, start=1):
        out += [f"## {i}. {name}", "", body.strip(), ""]
    if result.is_synthetic:
        out += ["---", "", _banner(), ""]
    return "\n".join(out).rstrip() + "\n"


# ---------------------------------------------------------------------------------------
# Basic analysis (no model)
# ---------------------------------------------------------------------------------------
def _pm(x: object) -> str:
    v = as_float(x)
    return NA if v is None else f"±{abs(v) * 100:.1f}%"


def _basic_estimates_section(result: "ResearchResult", notes: dict[str, str]) -> str:
    b = result.basic
    last = fmt_date(b.last_session)
    prev = fmt_date(result.prices.index[-2]) if len(result.prices) >= 2 else NA
    kind = "SIMULATED" if result.is_synthetic else "OBSERVED"
    rows = [
        ("Latest close (reported)", money(result, b.last_close, short=True), kind,
         f"Close of {last}; end-of-day, not a live price; {currency_text(result)}"),
        ("Latest daily return", fmt_pct(b.latest_return, 2, signed=True), kind,
         f"{last} vs {prev}, split- and dividend-adjusted closes"),
    ]
    for w, v in sorted(b.realized_vol.items()):
        rows.append((f"Realised volatility, last {w} sessions", fmt_vol(v), kind,
                     "Annualised; n/a if the history is shorter than the window" if v is None else "Annualised"))
    rows += [
        (f"Historical volatility ({b.hist_vol_window} sessions)", fmt_vol(b.hist_vol), "SIMPLE ESTIMATE",
         "Trailing RMS of daily log returns; not a tested forecast"),
        (f"EWMA (λ = {b.ewma_lambda:g})", fmt_vol(b.ewma_vol), "SIMPLE ESTIMATE",
         f"Started from the first {b.ewma_init_window} sessions; not a tested forecast"),
    ]
    return "\n".join([
        notes[QUESTIONS[1]],
        "",
        md_table(["Measure", "Value", "Kind", "Notes"], rows, align=["l", "r", "l", "l"]),
        "",
        bullet_list(b.notes),
        "",
        "**How the estimates avoid look-ahead**",
        "",
        notes[QUESTIONS[3]],
    ])


def _basic_move_section(result: "ResearchResult") -> str:
    b = result.basic
    rows = []
    for h, pct in sorted(b.typical_moves.items()):
        price = None if as_float(pct) is None else b.last_close * float(pct)
        tag = " (selected)" if int(h) == int(b.horizon) else ""
        rows.append((f"{h} sessions{tag}", _pm(pct), "n/a" if price is None else f"±{money(result, abs(price), short=True)}"))
    return "\n".join([
        f"Typical move = EWMA estimate × √(h / 252): one standard deviation of the return over the next *h* "
        f"sessions, in either direction. Price amounts use the last reported close ({money(result, b.last_close)}; "
        f"{currency_text(result)}).",
        "",
        md_table(["Horizon", "Typical move", "In price terms"], rows, align=["l", "r", "r"]),
        "",
        "This is the size of a move, not its direction, and it comes from a simple estimate rather than a tested "
        "forecast, so there is no forecast range. Real returns have fat tails: larger moves happen more often than "
        "a normal curve suggests.",
    ])


def _basic_history_section(result: "ResearchResult") -> str:
    import math

    from src.reporting.glance import classify_vol_level, vol_level_label

    b = result.basic
    n = int(len(b.vol_history))
    if n == 0:
        return b.vol_history_note
    level = classify_vol_level(b.ewma_percentile)
    rows = [
        ("20-session volatility readings", fmt_int(n), fmt_range(b.vol_history_start, b.vol_history.index[-1])),
        ("Median reading", fmt_vol(b.median_vol), "The typical level in this short history"),
        ("EWMA estimate: share of readings below it",
         NA if b.ewma_percentile is None else f"{math.floor(b.ewma_percentile)}%", vol_level_label(level)),
        ("Latest 20-session reading: share below it",
         NA if b.rv20_percentile is None else f"{math.floor(b.rv20_percentile)}%",
         vol_level_label(classify_vol_level(b.rv20_percentile))),
    ]
    return "\n".join([
        b.vol_history_note,
        "",
        md_table(["Measure", "Value", "Notes"], rows, align=["l", "r", "l"]),
        "",
        "Shares are 100 × the fraction of readings strictly below the value (rounded down). Below 25% reads as lower "
        "than usual, 25% to 75% as about normal, 75% to 90% as higher and 90% or more as much higher than usual. "
        "This places the level within the security's own short history; it says nothing about the direction of "
        "prices.",
    ])


def _basic_not_included(result: "ResearchResult", notes: dict[str, str]) -> str:
    why = basic_reason(result)
    items = [
        f"**Model forecast and forecast range.** {why}, so no model was trained and no forecast range could be "
        "calibrated.",
        f"**Did ML beat simple baselines?** {notes[QUESTIONS[4]]}",
        f"**In which periods did it struggle?** {notes[QUESTIONS[5]]}",
        "**Market regimes and feature importance.** Both describe a fitted model (the regime mixture model also needs "
        "a longer history), so they are not part of a basic analysis.",
        f"**How sensitive were results to costs?** {notes[QUESTIONS[6]]}",
    ]
    return bullet_list(items)


def _basic_report(result: "ResearchResult") -> str:
    notes = dict(research_notes(result))
    title = f"VolatilityLab research report: {result.ticker} (basic analysis, {result.config.horizon}-session horizon)"
    if result.is_synthetic:
        title = f"SYNTHETIC DEMO DATA — {title}"
    out: list[str] = []
    if result.is_synthetic:
        out += [_banner(), ""]
    out += [f"# {title}", "",
            "_Educational research output generated automatically from the measured values of one run. Not "
            "investment advice and not a trading recommendation. This basic analysis contains no machine-learning "
            "model: its numbers are observed values and simple estimates, labelled as such._", "",
            _tier_block(result), ""]
    sections = [
        ("Run metadata", _section_metadata(result)),
        ("What this basic analysis is", notes[QUESTIONS[0]] + "\n\n**Why these simple estimates**\n\n"
         + notes[QUESTIONS[2]]),
        ("Data and adjustment conventions", _section_data(result)),
        ("Recent volatility and simple estimates", _basic_estimates_section(result, notes)),
        ("Typical move", _basic_move_section(result)),
        ("Compared with its own short history", _basic_history_section(result)),
        ("Not included, and why", _basic_not_included(result, notes)),
        ("Warnings", _section_warnings(result)),
        ("Measured findings", "Measured on this run's data (not predictions of future values):\n\n"
         + bullet_list(measured_findings(result))),
        ("Hypotheses and future work", "The items below are **not** established findings; they are proposals.\n\n"
         + bullet_list(hypotheses_and_future_work(result))),
        ("Limitations", notes[QUESTIONS[7]]),
        ("Reproducibility", _section_reproducibility(result)),
    ]
    assert tuple(name for name, _ in sections) == BASIC_REPORT_SECTIONS
    for i, (name, body) in enumerate(sections, start=1):
        out += [f"## {i}. {name}", "", body.strip(), ""]
    if result.is_synthetic:
        out += ["---", "", _banner(), ""]
    return "\n".join(out).rstrip() + "\n"


__all__ = ["BASIC_REPORT_SECTIONS", "REPORT_SECTIONS", "generate_markdown_report"]
