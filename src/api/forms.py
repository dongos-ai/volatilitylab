"""The research form: defaults, options, limits, help texts and validation (pure functions).

Ported from the research form of the former interface, with the same semantics:

* Tickers are only trimmed and upper-cased (:func:`src.data.validation.normalize_ticker`); a
  symbol is never rewritten or substituted. A dotted symbol in market mode gets a *hint* with
  Yahoo Finance's spelling, never an automatic change.
* Dates follow :func:`src.data.validation.validate_date_range` (same messages).
* Percent inputs are converted exactly like the former form (same rounding), so the
  configuration hash matches the YAML/CLI configuration with the same values.
* Numeric inputs are checked against :data:`LIMITS` (the ranges the former form enforced).

Nothing here touches the network or runs the pipeline.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from datetime import date
from typing import Any

from src.api import __version__
from src.api.glossary import GLOSSARY, plain_help
from src.api.models import (
    AppInfo,
    FormInputs,
    Meta,
    MetaOptions,
    ModelOption,
    NumericLimit,
    Option,
    TickerOption,
    TickerValidation,
)
from src.config import SUPPORTED_HORIZONS, ResearchConfig, load_default_config
from src.data.errors import InvalidDateRangeError, InvalidTickerError
from src.data.universe import BENCHMARK_CHOICES, TICKER_UNIVERSE, company_name, format_choice
from src.data.validation import MIN_START_DATE, normalize_ticker, provider_symbol_hint, validate_date_range
from src.models.ml import MODEL_DESCRIPTIONS, MODEL_LABELS

logger = logging.getLogger(__name__)

#: The product name people see (Meta.app.name, page titles, reports). Internal identifiers keep the
#: "aqrt" prefix (AQRT_* settings, the aqrt_dark template, package names) so caches stay valid.
APP_NAME = "VolatilityLab"
NO_BENCHMARK = "None"
NO_BENCHMARK_LABEL = "None (no benchmark features)"
MODE_LABELS: dict[str, str] = {
    "market": "Market data via Yahoo Finance (yfinance)",
    "synthetic": "Synthetic demo data (offline)",
}
POINT_MODEL_LABELS: dict[str, str] = {
    "all_observable": "All observable labels (default)",
    "before_calibration": "Strict split (before calibration)",
}
REFIT_CHOICES: tuple[int, ...] = (5, 10, 21, 42, 63)
WINDOW_CHOICES: tuple[str, ...] = ("All", "5y", "2y", "1y")

DISCLAIMER_RESEARCH = "Research and education only. Not investment advice."
DISCLAIMER_EOD = "End-of-day data: the last available session is a daily close, not a live price."
DISCLAIMER_SYNTHETIC = ("Synthetic demo data are simulated prices, not real market data. Every view and chart of a "
                        "synthetic run says so, and every export file is labelled “SYNTHETIC DEMO DATA”.")

#: Human-readable names of the form fields (used in error messages).
FIELD_LABELS: dict[str, str] = {
    "mode": "Data source",
    "ticker": "Ticker",
    "benchmark": "Benchmark",
    "start": "Start date",
    "end": "End date",
    "horizon": "Forecast horizon",
    "model": "Forecasting model",
    "target_vol_pct": "Backtest volatility target (%)",
    "commission_bps": "Commission (bps)",
    "slippage_bps": "Slippage (bps)",
    "rebalance_band_pct": "Rebalance band (%)",
    "cash_rate_pct": "Cash rate (% per year)",
    "min_train_size": "Minimum training size (sessions)",
    "calibration_size": "Calibration size (sessions)",
    "refit_every": "Refit frequency (sessions)",
    "holdout_fraction": "Holdout fraction",
    "n_states": "Number of regime states",
    "tune": "Tune hyper-parameters on the development period",
    "point_model_training": "Point-model training design",
    "synthetic_seed": "Synthetic data seed",
}


def limits(base: ResearchConfig | None = None) -> dict[str, NumericLimit]:
    """Ranges of the numeric inputs (identical to the former form)."""
    base = base or load_default_config()
    return {
        "target_vol_pct": NumericLimit(min=5, max=30, step=1),
        "commission_bps": NumericLimit(min=0.0, max=100.0, step=0.5),
        "slippage_bps": NumericLimit(min=0.0, max=100.0, step=0.5),
        "rebalance_band_pct": NumericLimit(min=0, max=20, step=1),
        "cash_rate_pct": NumericLimit(min=0.0, max=10.0, step=0.25),
        "min_train_size": NumericLimit(min=252, max=2520, step=21),
        "calibration_size": NumericLimit(min=int(base.model.min_calibration_size), max=756, step=21),
        "holdout_fraction": NumericLimit(min=0.15, max=0.50, step=0.05),
        "n_states": NumericLimit(min=2, max=8, step=1),
        "synthetic_seed": NumericLimit(min=0, max=1_000_000, step=1),
    }


def field_help() -> dict[str, str]:
    """Help text for every form field (keyed by :class:`FormInputs` field name), plus the three
    actions (``action_*``) and the display settings (``display_*``). Plain text, no Markdown."""
    return {
        "mode": ("Market data are daily end-of-day bars from Yahoo Finance (free data, not point-in-time "
                 "certified). Synthetic demo data are simulated prices for offline demos; every view then says "
                 "so and every export file is labelled “SYNTHETIC DEMO DATA”. The app never switches sources on "
                 "its own."),
        "ticker": ("Search by company name or symbol, or type any stock or ETF symbol in Yahoo Finance spelling, on "
                   "any exchange (e.g. AAPL, BRK-B, VOD.L for London, RELIANCE.NS for India, 7203.T for Tokyo). The "
                   "symbol is only trimmed and upper-cased, never replaced by another one. The list is a "
                   "convenience, not a recommendation."),
        "benchmark": ("Used only for the optional benchmark features (trailing benchmark return and correlation). "
                      "If it cannot be loaded, the run continues without them and says so."),
        "start": ("First calendar date requested (at least one year before the end date). The full analysis needs "
                  "about 5 years of daily history (1,300 sessions); a shorter history gets a clearly labelled "
                  "short-history analysis (from about 2.2 years) or a basic analysis without a model (from about "
                  "3 months)."),
        "end": plain_help("End-of-day data", lead=(
            "Last calendar date requested. Data are end-of-day, so the last available session may be earlier "
            "than this date (weekends, holidays, or a session that has not closed yet).")),
        "horizon": ("Number of future sessions whose realised volatility is forecast. The backtest always uses the "
                    "20-session forecast, so 20 is also computed when 5 is selected."),
        "model": "The forecast model is tested against historical volatility and EWMA. A separate holdout check compares it with GJR-GARCH.",
        "target_vol_pct": plain_help("Volatility targeting"),
        "commission_bps": plain_help("Basis points", lead=(
            "Illustrative cost per side, not a broker's fee schedule. Transaction costs are illustrative "
            "assumptions, not measured costs.")),
        "slippage_bps": ("Illustrative execution cost per side, charged on traded notional. Transaction costs are "
                         "illustrative assumptions, not measured costs."),
        "rebalance_band_pct": "No trade unless the target weight differs from the current weight by more than this.",
        "cash_rate_pct": "Return earned on uninvested cash; also the risk-free rate in the Sharpe ratio.",
        "min_train_size": plain_help("Walk-forward", lead="Labelled rows required before the first refit."),
        "calibration_size": plain_help("Prediction interval",
                                       lead="Rows of past forecast errors used to size the interval."),
        "refit_every": "The walk-forward refits the model every this many sessions.",
        "holdout_fraction": plain_help("Holdout"),
        "n_states": plain_help("Gaussian mixture model"),
        "tune": plain_help("Development period", lead=(
            "Compares a small parameter grid on development rows only; the holdout is never used.")),
        "point_model_training": (
            "All observable labels: each point forecast uses every label known at the refit date; the interval "
            "comes from a companion model trained before a held-back calibration segment. Strict split: the point "
            "model itself never sees the calibration segment (staler forecasts)."),
        "synthetic_seed": "Only used with synthetic demo data.",
        "action_run": ("Run the protocol, or show the stored result if this exact configuration already ran. "
                       "Nothing recomputes until you press one of the three actions."),
        "action_refresh": "Download the prices again (bypassing the local cache), then run.",
        "action_retrain": "Recompute every model, reusing cached data.",
        "display_log": "Applies to the observed price chart and the simulated equity chart.",
        "display_baselines": "Historical-volatility and EWMA baseline forecasts on the forecast charts.",
        "display_retrospective": (
            "Adds a full-sample (in-sample, look-ahead) regime chart, labelled Retrospective. The default charts "
            "use causal out-of-sample assignments."),
        "display_window": (
            "Trims price, forecast and regime charts to the most recent years. Backtest charts always show the "
            "full simulated period, and tables are never trimmed. Display settings only change the charts; they "
            "never rerun the research."),
    }


def _default_start(base: ResearchConfig, today: date) -> date:
    return date.fromisoformat(base.data.start) if base.data.start else date(today.year - 10, today.month, 1)


def default_inputs(base: ResearchConfig | None = None, default_mode: str = "market",
                   today: date | None = None) -> FormInputs:
    """The form's initial values (as the former form showed them before any edit)."""
    base = base or load_default_config()
    today = today or date.today()
    inputs = config_to_inputs(base, today=today)
    symbols = [s for s, _ in TICKER_UNIVERSE]
    ticker = base.data.ticker if base.data.ticker in symbols else (symbols[0] if symbols else base.data.ticker)
    mode = default_mode if default_mode in MODE_LABELS else "market"
    refit = int(base.model.refit_every) if int(base.model.refit_every) in REFIT_CHOICES else REFIT_CHOICES[2]
    return inputs.model_copy(update={
        "mode": mode, "ticker": ticker, "start": _default_start(base, today).isoformat(),
        "end": today.isoformat(), "refit_every": refit,
    })


def config_to_inputs(config: ResearchConfig, today: date | None = None) -> FormInputs:
    """Form values that reproduce ``config`` (percentages as entered in the form)."""
    today = today or date.today()
    d, m, bt, rg = config.data, config.model, config.backtest, config.regime
    return FormInputs(
        mode=d.mode,
        ticker=d.ticker,
        benchmark=d.benchmark or None,
        start=(d.start or _default_start(config, today).isoformat()),
        end=(d.end or today.isoformat()),
        horizon=int(config.horizon),
        model=m.model,
        target_vol_pct=round(float(bt.target_vol) * 100.0, 6),
        commission_bps=float(bt.commission_bps),
        slippage_bps=float(bt.slippage_bps),
        rebalance_band_pct=round(float(bt.rebalance_band) * 100.0, 6),
        cash_rate_pct=round(float(bt.cash_rate_annual) * 100.0, 6),
        min_train_size=int(m.min_train_size),
        calibration_size=int(m.calibration_size),
        refit_every=int(m.refit_every),
        holdout_fraction=float(m.holdout_fraction),
        n_states=int(rg.n_states),
        tune=bool(m.tune),
        point_model_training=m.point_model_training,
        synthetic_seed=int(d.synthetic_seed),
    )


def _fmt_limit(x: float) -> str:
    """``1000000.0 -> "1000000"``, ``0.15 -> "0.15"`` (never scientific notation)."""
    return str(int(x)) if float(x).is_integer() else repr(float(x))


def _range_errors(inputs: FormInputs, bounds: Mapping[str, NumericLimit]) -> list[str]:
    errors: list[str] = []
    for name, lim in bounds.items():
        value = getattr(inputs, name)
        if not (lim.min <= float(value) <= lim.max):
            errors.append(f"{FIELD_LABELS[name]} must be between {_fmt_limit(lim.min)} and {_fmt_limit(lim.max)}; "
                          f"got {_fmt_limit(float(value))}.")
    if int(inputs.refit_every) not in REFIT_CHOICES:
        errors.append(f"{FIELD_LABELS['refit_every']} must be one of {', '.join(map(str, REFIT_CHOICES))}; "
                      f"got {inputs.refit_every}.")
    return errors


def build_config(base: ResearchConfig, inputs: FormInputs, today: date | None = None) -> ResearchConfig:
    """Validated research configuration from the form values (same conversions as the former
    the former form). Raises :class:`InvalidTickerError`, :class:`InvalidDateRangeError`
    or ``ValueError`` with user-facing messages."""
    ticker = normalize_ticker(inputs.ticker if inputs.ticker is not None else "")
    benchmark = None if inputs.benchmark in (None, "", NO_BENCHMARK) else normalize_ticker(inputs.benchmark)
    start_d, end_d, _ = validate_date_range(inputs.start, inputs.end, today=today)
    if inputs.mode not in MODE_LABELS:
        raise ValueError(f"unknown data mode {inputs.mode!r}")
    if inputs.horizon not in SUPPORTED_HORIZONS:
        raise ValueError(f"horizon must be one of {SUPPORTED_HORIZONS}")
    return base.with_updates(
        data={
            "ticker": ticker,
            "benchmark": benchmark,
            "start": start_d.isoformat(),
            "end": end_d.isoformat(),
            "mode": inputs.mode,
            "synthetic_seed": int(inputs.synthetic_seed),
        },
        model={
            "model": str(inputs.model),
            "min_train_size": int(inputs.min_train_size),
            "calibration_size": int(inputs.calibration_size),
            "refit_every": int(inputs.refit_every),
            "holdout_fraction": round(float(inputs.holdout_fraction), 4),
            "tune": bool(inputs.tune),
            "point_model_training": str(inputs.point_model_training),
        },
        regime={"n_states": int(inputs.n_states)},
        backtest={
            "target_vol": round(float(inputs.target_vol_pct) / 100.0, 6),
            "commission_bps": float(inputs.commission_bps),
            "slippage_bps": float(inputs.slippage_bps),
            "rebalance_band": round(float(inputs.rebalance_band_pct) / 100.0, 6),
            "cash_rate_annual": round(float(inputs.cash_rate_pct) / 100.0, 6),
        },
        horizon=int(inputs.horizon),
    )


def inputs_to_config(inputs: FormInputs, base: ResearchConfig | None = None, today: date | None = None
                     ) -> tuple[ResearchConfig | None, list[str], list[str]]:
    """``(config, errors, hints)``: the validated configuration, or ``None`` with user-facing errors.

    Every problem found is reported at once: ticker, benchmark and date errors (messages of
    :mod:`src.data.validation`) and out-of-range numbers. Hints (e.g. Yahoo Finance's spelling of
    a share class) never change the input.
    """
    base = base or load_default_config()
    errors: list[str] = []
    hints: list[str] = []
    ticker: str | None = None
    try:
        ticker = normalize_ticker(inputs.ticker if inputs.ticker is not None else "")
    except InvalidTickerError as exc:
        errors.append(str(exc))
    if inputs.benchmark not in (None, "", NO_BENCHMARK):
        try:
            normalize_ticker(inputs.benchmark)
        except InvalidTickerError as exc:
            errors.append(f"Benchmark: {exc}")
    try:
        validate_date_range(inputs.start, inputs.end, today=today)
    except InvalidDateRangeError as exc:
        errors.append(str(exc))
    errors += _range_errors(inputs, limits(base))
    if ticker is not None and inputs.mode == "market":
        hint = provider_symbol_hint(ticker)
        if hint:
            hints.append(hint)
    if errors:
        return None, errors, hints
    try:
        config = build_config(base, inputs, today=today)
    except (InvalidTickerError, InvalidDateRangeError) as exc:
        return None, [str(exc)], hints
    except ValueError as exc:
        return None, [f"Invalid settings: {exc}"], hints
    return config, [], hints


def validate_ticker(symbol: str | None) -> TickerValidation:
    """Offline check of a ticker symbol (format only; no provider is contacted)."""
    try:
        normalized = normalize_ticker(symbol if symbol is not None else "")
    except InvalidTickerError as exc:
        return TickerValidation(ok=False, symbol=None, error=str(exc), known_name=None)
    return TickerValidation(ok=True, symbol=normalized, error=None, known_name=company_name(normalized))


def disclaimers(default_mode: str) -> list[str]:
    out = [DISCLAIMER_RESEARCH, DISCLAIMER_EOD]
    if default_mode == "synthetic":
        out.append(DISCLAIMER_SYNTHETIC)
    return out


def meta_payload(default_mode: str, frontend_built: bool, today: date | None = None,
                 base: ResearchConfig | None = None) -> Meta:
    """``GET /api/meta``: defaults, options, limits, help texts and the glossary."""
    base = base or load_default_config()
    today = today or date.today()
    mode = default_mode if default_mode in MODE_LABELS else "market"
    help_texts = field_help()
    return Meta(
        app=AppInfo(name=APP_NAME, version=__version__),
        disclaimers=disclaimers(mode),
        default_mode=mode,
        defaults=default_inputs(base, mode, today),
        today=today.isoformat(),
        min_start_date=MIN_START_DATE.isoformat(),
        options=MetaOptions(
            modes=[Option(value=k, label=v, help=help_texts["mode"]) for k, v in MODE_LABELS.items()],
            tickers=[TickerOption(symbol=s, name=n, label=format_choice(s)) for s, n in TICKER_UNIVERSE],
            benchmarks=[Option(value=s, label=format_choice(s)) for s in BENCHMARK_CHOICES]
            + [Option(value="", label=NO_BENCHMARK_LABEL)],
            horizons=[Option(value=h, label=f"{h} sessions") for h in SUPPORTED_HORIZONS],
            models=[ModelOption(value=k, label=v, description_md=MODEL_DESCRIPTIONS.get(k, v))
                    for k, v in MODEL_LABELS.items()],
            refit_choices=list(REFIT_CHOICES),
            point_model=[Option(value=k, label=v) for k, v in POINT_MODEL_LABELS.items()],
            windows=list(WINDOW_CHOICES),
        ),
        limits=limits(base),
        field_help=help_texts,
        glossary=dict(GLOSSARY),
        frontend_built=bool(frontend_built),
    )


def field_errors_from_validation(exc: Any) -> list[str]:
    """User-facing messages for a pydantic ``ValidationError`` of the request body."""
    out: list[str] = []
    for err in exc.errors():
        loc = [str(p) for p in err.get("loc", ()) if p not in ("body",)]
        if loc and loc[0] == "inputs":
            loc = loc[1:]
        name = loc[-1] if loc else ""
        label = FIELD_LABELS.get(name, name.replace("_", " ").capitalize() if name else "Request")
        if err.get("type") == "missing":
            out.append(f"{label}: this field is required.")
        else:
            out.append(f"{label}: {err.get('msg', 'invalid value')}.")
    return out


__all__ = [
    "DISCLAIMER_EOD",
    "DISCLAIMER_RESEARCH",
    "DISCLAIMER_SYNTHETIC",
    "FIELD_LABELS",
    "MODE_LABELS",
    "NO_BENCHMARK",
    "POINT_MODEL_LABELS",
    "REFIT_CHOICES",
    "WINDOW_CHOICES",
    "build_config",
    "config_to_inputs",
    "default_inputs",
    "disclaimers",
    "field_errors_from_validation",
    "field_help",
    "inputs_to_config",
    "limits",
    "meta_payload",
    "validate_ticker",
]
