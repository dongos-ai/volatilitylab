"""Plain-language definitions of the technical terms used in the terminal.

Moved unchanged from the former interface. The API serves the whole
dictionary in ``GET /api/meta`` (``glossary``) and in the Notes view, and uses the definitions in
field help and metric definitions. Definitions describe how each term is used *in this
application* (for example the 252-session annualisation and the variance-scale QLIKE), so they
stay consistent with the methodology, the exports and the Markdown report.

Lookups are case-insensitive: ``define("qlike") == define("QLIKE")``.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

GLOSSARY: dict[str, str] = {
    "Realised volatility": (
        "How much a price actually moved over a window of past or future sessions: the square root of "
        "the average squared daily log return, annualised. Here the forecast target is the realised "
        "volatility of the next h sessions, which is only known h sessions after the forecast date."
    ),
    "Annualisation": (
        "Converting a daily volatility to a yearly scale so that windows of different lengths are "
        "comparable. This app multiplies average squared daily returns by 252 (the usual number of US "
        "trading sessions per year) before taking the square root."
    ),
    "QLIKE": (
        "A loss for volatility forecasts computed on the variance scale: mean of y²/p² − ln(y²/p²) − 1, "
        "where y is realised and p is forecast volatility. It is 0 for a perfect forecast, lower is "
        "better, and under-predicting risk costs more than over-predicting it. It is the main metric used "
        "to compare models here."
    ),
    "MAE": (
        "Mean absolute error: the average size of the forecast miss, |realised − forecast|, in annualised "
        "volatility units (0.02 = 2 volatility points). Lower is better."
    ),
    "RMSE": (
        "Root mean squared error: like MAE but squares each miss before averaging, so large misses count "
        "more. Same units as volatility; lower is better."
    ),
    "EWMA": (
        "Exponentially weighted moving average volatility: a simple baseline that weights recent squared "
        "returns more heavily (λ = 0.94 by default, a half-life of about 11 sessions). The ML model has to "
        "beat it to be useful."
    ),
    "Walk-forward": (
        "An evaluation that moves through time: the model is refitted on a schedule using only data "
        "available at each refit date and then forecasts the next block of sessions. Every historical "
        "forecast is therefore out-of-sample; there is no random train/test split."
    ),
    "Purging": (
        "Dropping training rows whose forward target windows would overlap the rows being evaluated or "
        "used for calibration. A target over the next h sessions is only known h sessions later, so rows "
        "near a split are removed to stop future information leaking into the fit."
    ),
    "Development period": (
        "The earlier out-of-sample period, split into folds D1…Dk, on which a small hyper-parameter grid "
        "is compared. Because choices were made on it, its results are optimistic."
    ),
    "Holdout": (
        "The chronologically last out-of-sample period, set aside after all model choices were fixed. It "
        "is the primary test of whether the ML model beats the baselines."
    ),
    "Prediction interval": (
        "A range that should contain the realised volatility with a stated nominal probability (80% here). "
        "It is built from past forecast errors on a calibration segment that precedes the forecast; its "
        "lower bound is never negative."
    ),
    "Coverage": (
        "The share of past forecasts whose realised value fell inside the prediction interval. Realised "
        "coverage can differ from the nominal level because outcomes overlap in time and markets change."
    ),
    "Diebold-Mariano test": (
        "A statistical test of whether two forecasts have different average losses. This app uses a version "
        "that allows for overlapping multi-session targets; a verdict of 'better' or 'worse' needs p < 0.05, "
        "otherwise the result is 'no clear difference'. It is approximate evidence, not proof."
    ),
    "Gaussian mixture model": (
        "A statistical model that describes the data as a blend of several bell-shaped clusters. Here each "
        "cluster of trailing volatility, momentum, trend and drawdown features is called a regime state "
        "(S1, S2, …). The clusters are statistical groupings, not economic facts."
    ),
    "Posterior probability": (
        "The mixture model's relative weight for each of its clusters given a session's features. The "
        "values always sum to 100% and are often close to 0% or 100%; they are not probabilities of "
        "profit, of price direction, or that a state will persist."
    ),
    "Drawdown": (
        "The percentage fall from the highest value reached so far. Maximum drawdown is the largest such "
        "fall over the period."
    ),
    "Sharpe ratio": (
        "Average excess daily return divided by its standard deviation, annualised with √252. The risk-free "
        "rate used is the backtest's cash rate. Higher means more return per unit of volatility."
    ),
    "Sortino ratio": (
        "Like the Sharpe ratio but only penalises downside volatility (days below a 0% minimum acceptable "
        "return)."
    ),
    "Calmar ratio": (
        "Annualised growth rate (CAGR) divided by the size of the maximum drawdown."
    ),
    "VaR": (
        "Value at risk (historical, one day, 95%): the daily loss that was exceeded on only 5% of the "
        "simulated days."
    ),
    "Expected shortfall": (
        "The average daily loss on the worst 5% of simulated days, i.e. how bad the days beyond the VaR "
        "were on average."
    ),
    "Turnover": (
        "How much of the portfolio was traded, as traded notional divided by portfolio value, summed and "
        "annualised. More turnover means more transaction costs."
    ),
    "Basis points": (
        "Hundredths of a percent: 1 bp = 0.01%. Transaction costs here are illustrative basis points of the "
        "traded amount, charged on every trade, in either direction."
    ),
    "Block permutation importance": (
        "A way to ask how much the fitted model relies on an input: that input is shuffled in blocks of "
        "consecutive sessions within the holdout and the increase in forecast loss is measured. It is "
        "predictive, not causal, and correlated inputs share credit."
    ),
    "Volatility targeting": (
        "A risk-sizing rule: weight in the stock = target volatility ÷ forecast volatility (capped at 100%, "
        "no leverage, no shorting); the rest is in cash. It controls risk; it does not predict direction."
    ),
    "Adjusted prices": (
        "Historical prices rescaled for splits and dividends so that returns are comparable over time. They "
        "approximate total returns but are not prices anyone could actually have traded at."
    ),
    "End-of-day data": (
        "Daily open, high, low, close and volume recorded after each session closes. VolatilityLab never "
        "shows live prices; the last available session can be earlier than the chosen end date."
    ),
    "Analysis tier": (
        "How deep the analysis could go with the price history available. A full analysis (about 5 years or "
        "more) runs the whole research protocol. A short-history analysis (from about 2.2 years) tests the same "
        "model with smaller windows, so it has fewer test points and is less reliable. A basic analysis (from "
        "about 3 months) has no machine-learning model, because none could be tested honestly; it shows recent "
        "volatility and simple estimates only. The tier is always shown next to the results."
    ),
    "Simple estimate": (
        "A volatility estimate from a fixed formula rather than a trained model: EWMA (recent squared returns "
        "weighted more heavily) or historical volatility (the last 20 sessions). A basic analysis shows these "
        "instead of a model forecast. They describe the size of recent moves, not their direction, and they "
        "were not tested against anything in that analysis."
    ),
    "Listing currency": (
        "The currency the exchange quotes the prices in, as the data provider reports it (for example USD, EUR "
        "or JPY). London prices are often in pence (GBp): 1/100 of a pound, so 122.70p is £1.227. Synthetic demo "
        "data have no currency (simulated price units)."
    ),
}

_LOOKUP: dict[str, str] = {k.lower(): k for k in GLOSSARY}
# Common alternative spellings used in the UI code.
_ALIASES: dict[str, str] = {
    "realized volatility": "Realised volatility",
    "annualization": "Annualisation",
    "dm": "Diebold-Mariano test",
    "diebold-mariano": "Diebold-Mariano test",
    "gmm": "Gaussian mixture model",
    "sharpe": "Sharpe ratio",
    "sortino": "Sortino ratio",
    "calmar": "Calmar ratio",
    "es": "Expected shortfall",
    "bps": "Basis points",
    "permutation importance": "Block permutation importance",
    "interval": "Prediction interval",
    "dev": "Development period",
    "tier": "Analysis tier",
    "short-history analysis": "Analysis tier",
    "basic analysis": "Analysis tier",
    "simple estimates": "Simple estimate",
    "currency": "Listing currency",
}


def canonical_term(term: str) -> str:
    """Return the glossary key for ``term`` (case-insensitive; a few aliases accepted).

    Raises ``KeyError`` for unknown terms so that a typo in the UI code fails loudly in tests.
    """
    key = term.strip().lower()
    if key in _LOOKUP:
        return _LOOKUP[key]
    if key in _ALIASES:
        return _ALIASES[key]
    raise KeyError(f"'{term}' is not in the glossary")


def define(term: str) -> str:
    """Plain-language definition of ``term``."""
    return GLOSSARY[canonical_term(term)]


def help_text(*terms: str, lead: str | None = None) -> str:
    """Markdown tooltip text: an optional ``lead`` sentence followed by ``**Term** — definition``
    for each term, separated by blank lines."""
    parts: list[str] = [lead] if lead else []
    for term in terms:
        name = canonical_term(term)
        parts.append(f"**{name}**: {GLOSSARY[name]}")
    return "\n\n".join(parts)


def plain_help(*terms: str, lead: str | None = None) -> str:
    """Plain-text help (no Markdown): an optional ``lead`` sentence followed by ``Term: definition``
    for each term, separated by blank lines."""
    parts: list[str] = [lead] if lead else []
    for term in terms:
        name = canonical_term(term)
        parts.append(f"{name}: {GLOSSARY[name]}")
    return "\n\n".join(parts)


__all__ = ["GLOSSARY", "canonical_term", "define", "help_text", "plain_help"]
