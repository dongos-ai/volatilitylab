# Model card: ML volatility forecaster

Research and education only. Not investment advice. End-of-day data, not live prices.

## Model details

| Item | Value |
|---|---|
| Task | Forecast the annualised realised volatility of one US stock or ETF over the next 5 or 20 trading sessions, from information available at the close of the forecast day. |
| Target | `sigma_(t,h) = sqrt((252/h) * sum_{i=1..h} r_(t+i)^2)`, `r_t` = daily log return of the split- and dividend-adjusted close; decimal units. |
| Default model | `gbm_qlike`: scikit-learn `HistGradientBoostingRegressor(loss="gamma")` on realised variance; the forecast is the square root of the predicted conditional mean variance. |
| Alternatives | `gbm_logvol` fits log volatility with boosting. `har_ridge` fits it with ridge regression. `har_qlike` fits conditional mean variance with a log link and two asymmetric features. |
| Baselines | Trailing 20-session volatility and EWMA with decay 0.94. A separate GJR-GARCH audit uses the final test dates. |
| Inputs | Boosting uses 30 features, or 27 without a benchmark. The two HAR models use four and six respectively. See [features](features.md). |
| Uncertainty | 80 % interval from order statistics of calibration-period log residuals (split-conformal in form, no coverage guarantee). |
| Training | Purged expanding-window walk-forward, refit every 21 sessions; hyper-parameters chosen from three candidates by development-period QLIKE only. |
| Randomness | Seed 42 for the models; results are deterministic and independent of the number of parallel workers. |
| Software | Python 3.14.4, scikit-learn 1.9.1, pandas 3.0.6, NumPy 2.5.3 (see `requirements.txt`). |
| Code | `src/models/ml.py`, `src/models/walkforward.py`, `src/models/intervals.py`; protocol in [methodology.md](methodology.md). |

## How to interpret the additional evidence

The [intraday experiment](../research/intraday/README.md) fits spot-market variance from minute bars.
Its six models, seven predictive quantiles and hourly target definitions stand apart from the
daily ticker predictions. The research route displays fixed results. It never trains a model
for a user-supplied symbol. Its pilot checks publication timing on one date.

The [industry study](../research/industry/README.md) fixes nine daily-return estimators on
ten US portfolios. Its Own specification shares the `har_qlike` estimator with this app.
The industry study uses a fixed penalty and 2,520 rolling labels. The ticker app can tune on
development data and expand its training history. An industry's ranking does not predict
the ranking for an individual security.

The [scale follow-up](../research/calibration/README.md) reduced HAR ridge five-day variance loss
on its earlier test while making absolute volatility error larger. GJR-GARCH retained lower
variance loss. No scale correction is enabled in the ticker forecasts. No displayed industry
score is used to select a ticker model.

Each eligible ticker holdout now has a [separate GJR-GARCH comparison](methodology.md#matched-gjr-garch-comparison).
It may be unavailable if the returns are flat, too short or cannot support a valid fit on
every holdout date. The original forecast, interval and two baseline verdicts stay visible.

## Intended use

* Studying, for one security at a time, whether a small, regularised ML model forecasts
  short-horizon realised volatility better than simple baselines when evaluated honestly
  (chronological, purged, identical timestamps, a holdout not used for any choice).
* Teaching and demonstrating leakage-safe time-series evaluation, forecast interval
  calibration, causal regime detection and cost-aware backtesting.
* Producing a reproducible research record (manifest, exports, Markdown report) of one run.

## Out-of-scope uses

* Trading, order execution or portfolio management of real money. VolatilityLab has no brokerage
  connection and places no orders.
* Personalised investment, tax or financial advice, or recommendations to buy or sell anything.
* Treating a forecast, an interval or a regime probability as a probability of profit or of
  price direction.
* Intraday, real-time or live use: the data are daily end-of-day bars, the last session is a
  completed close, and forecasts are only refreshed when the user runs the research again.
* Generalising one ticker's result to other securities, markets or periods.
* Relying on the synthetic demo mode for any conclusion about real markets: it is simulated data
  for offline demonstrations and tests.

## Data

* Daily OHLCV bars from Yahoo Finance through the `yfinance` adapter (free data, no API key),
  back-adjusted for splits and dividends with one factor per row; or deterministic synthetic
  data, clearly labelled SYNTHETIC DEMO DATA, when the user explicitly selects it. VolatilityLab
  never switches to synthetic data on its own. See [data.md](data.md).
* Default range: 2016-01-01 to the latest completed session (about ten years). How much history
  there is decides the analysis tier, which is always shown: a **full analysis** needs at least
  1,300 clean sessions (and the walk-forward requirement); a **short-history analysis** runs from
  558 sessions (smaller windows, no tuning, labelled less reliable: fewer test points); a **basic
  analysis** (no model, simple estimates only) runs from 63; fewer than 63 is an error. See
  [methodology.md](methodology.md) section 14.
* Any stock or ETF Yahoo Finance lists can be analysed (symbols as listed, up to 15 characters);
  crypto, currencies, futures, indices and options are refused. Prices and backtest money are in
  the listing currency the provider reports (for example GBp, pence, for London).
* Optional benchmark (default SPY) for three benchmark features; skipped when it equals the
  ticker or cannot be loaded (the run says so). For a listing whose exchange closes before the
  benchmark's (for example Tokyo or London against SPY) each session uses the benchmark's
  previous close, the latest one known at the listing's close.

## Training and evaluation protocol

* Features on row `t` use sessions `<= t` only. The target on row `t` is observable at the close
  of `t + h`; the last `h` rows are never used for training or evaluation.
* At each refit `T`, the point model trains on every label observable at `T`; a companion model
  of the same specification trains on rows before a purged 252-row calibration segment and sizes
  the interval from its residuals (the strict layout, where the point model is the companion,
  is selectable).
* Out-of-sample rows are split into development (four folds), an `h`-row gap and a final holdout
  (30 %, at least 126 rows). Tuning uses development rows only; the holdout is used for nothing
  but the final report and the importance audit.
* The latest forecast is made separately and never enters historical metrics or the backtest.

## Metrics reported

* MAE, RMSE and QLIKE (variance scale) for the ML model and both baselines on identical
  timestamps, for the development period (labelled optimistic) and the holdout (primary),
  with sample sizes and dates.
* Relative improvement versus each baseline and an approximate Diebold-Mariano test (rectangular
  long-run variance, HLN correction, `t(floor(n/h) - 1)`), with a verdict of "better" or "worse"
  only when `p < 0.05`.
* Results by development fold and by calendar year.
* Interval diagnostics: realised coverage versus nominal 80 %, average width, coverage by fold,
  rolling coverage, and the calibration sample size and dates.
* Block permutation importance on the holdout.
* Backtest statistics of volatility targeting with the ML forecast versus historical volatility
  and buy-and-hold (Sharpe, Sortino, CAGR, drawdown, Calmar, VaR, expected shortfall, exposure,
  turnover, trades, costs; net and gross; holdout sub-period; cost sensitivity).

## Observed results and known failure modes

The numbers below come from four runs made on 2026-09-30 with the default configuration
(`gbm_qlike`, `all_observable`, tuning on) on cached Yahoo Finance data for 2016-01-04 to
2026-09-29 (SPY and AAPL, both horizons computed). They describe those runs only; a new run with
new data will differ. Lower QLIKE is better.

**The ML model was much worse than EWMA in SPY's development period.** At `h = 20`, over
2020-03-02 to 2024-08-15 (1,123 forecasts), the ML model's mean QLIKE was 0.4776 against 0.2567
for EWMA (86.1 % higher) and 0.3408 for historical volatility (40.1 % higher). The approximate
Diebold-Mariano test still returned "no clear difference" (p = 0.222 and 0.467), which shows how
little power the test has with overlapping 20-session targets. The worst fold was the first,
2020-03-02 to 2021-04-12, covering the 2020 volatility shock: QLIKE 1.1658 against 0.4205 for
EWMA, and 80 % intervals covered only 46.3 % of outcomes. At `h = 5` the development-period
QLIKE was 32.3 % higher than EWMA.

**On the SPY holdout the picture reversed.** Over 2024-09-16 to 2026-08-31 (491 forecasts,
about 24 non-overlapping 20-session windows) the ML QLIKE was 0.3515, 26.1 % lower than
historical volatility (p = 0.0497, verdict "better") and 22.2 % lower than EWMA (p = 0.100, "no
clear difference"). The sign flip between development and holdout means neither period should
be read as a stable property of the model. For AAPL at `h = 20` the ML model was 2.7 % worse
than historical volatility and 24.4 % worse than EWMA in development, and 41.0 % and 32.9 % better
in the holdout (verdicts "better" and "no clear difference").

**ML-sized volatility targeting did not beat historical-volatility targeting for SPY.** Over
2020-03-02 to 2026-09-29, net of the default 5 bps per side, the ML-sized rule had a Sharpe ratio
of 0.73 against 1.01 for the historical-volatility rule, with 568 trades against 270 (about
twice as many), annual turnover of 9.05x against 3.55x and total costs of $3,679.70 against
$1,693.27 on $100,000. On the holdout sub-period the Sharpe ratios were 0.90 (ML) and 0.96
(historical volatility). The ranking did not change across 0 to 50 bps of costs. For AAPL the
ML-sized rule had the higher Sharpe ratio (0.99 against 0.88, 246 against 207 trades), so the
backtest comparison depends on the security.

Other failure modes built into the design:

* **Volatility shocks.** Trees cannot extrapolate beyond the volatility range seen in training,
  so forecasts lag sudden regime changes; interval coverage drops sharply in such periods.
* **Low power.** Overlapping targets leave few independent outcomes; many real differences will
  be reported as "no clear difference".
* **Turnover.** A forecast that moves more from day to day than trailing volatility produces
  more rebalancing and higher costs in the volatility-targeting rule.
* **Short histories.** Newly listed securities fail the history requirement or run with a
  shortened calibration window (with a warning).
* **Data errors.** Unadjusted splits, stale prices or missing sessions in the provider's data
  feed directly into features and targets; the quality checks flag but do not repair them.

## Ethical considerations

* VolatilityLab could be misread as a trading signal. Every view shows that it is for research
  and education, not investment advice, and that data are end-of-day, not live. Simulated
  backtests are labelled as simulated, forecasts as forecasts, regime probabilities as
  within-model probabilities, and retrospective fits as retrospective.
* Negative results are reported with the same prominence as positive ones; the research notes
  answer "Did ML beat simple baselines?" with Yes, Partly or No from the holdout tests.
* Synthetic data are never presented as market data: views, charts and exports of synthetic runs
  carry the SYNTHETIC DEMO DATA label, and VolatilityLab never falls back to synthetic data after
  a download failure.
* No personal data are collected. The server keeps results in memory and writes run artifacts
  locally; it has no user accounts.

## Caveats

* Single-stock studies suffer from selection bias; the suggested ticker list contains
  well-known surviving companies and ETFs.
* Free Yahoo Finance data are not point-in-time; history can be revised, and the dividend
  adjustment is re-anchored whenever a new dividend or split occurs.
* Backtest fills use adjusted prices, which are not execution prices; costs are illustrative;
  there is no spread, impact, tax or borrow model; live trading would differ.
* The ML hyper-parameters were chosen on the development period, which the full-period backtest
  also covers; the holdout sub-period is the cleaner comparison.
* The interval method has no coverage guarantee under serial dependence and regime shifts;
  realised coverage is always reported next to the nominal level.
