# Methodology

This page explains the **end-of-day stock and ETF dashboard**. See the
[architecture](architecture.md) for function contracts and the [feature reference](features.md)
for formulas. The other studies have separate protocols for [hourly crypto forecasts](../research/intraday/protocol.md),
[US industries](../research/industry/protocol.md) and [error calibration](../research/calibration/design.md).
All results are for research and education.

## 1. Research question

At the close of session `t`, can a machine-learning model forecast the realised volatility of
one stock or ETF (any listing Yahoo Finance covers) over the next `h` sessions (`h` = 5 or 20)
more accurately, out of sample, than two simple baselines: trailing historical volatility and an
EWMA estimate?

How much of this question can be answered depends on the price history available: about five
years allow the full protocol below, two and a quarter years a short-history version with fewer
test points, and three months only simple estimates without any model (section 14).

Secondary questions, all answered from the same run:

* How reliable are the forecast intervals (realised versus nominal coverage)?
* Which market regime does a causal Gaussian mixture assign to each session?
* Which inputs does the fitted model rely on in the holdout period?
* How does a long-only volatility-targeting rule sized with the ML forecast compare with the
  same rule sized with historical volatility, and with buy-and-hold, after illustrative costs?

VolatilityLab must be able to answer "no". A negative result is shown with the same prominence
as a positive one.

## 2. Target

With `r_t = ln(P_t / P_{t-1})` on split- and dividend-adjusted closes, the target on row `t` is
the annualised root-mean-square realised volatility of the next `h` sessions:

```
sigma_(t,h) = sqrt( (252 / h) * sum_{i=1..h} r_(t+i)^2 )
```

* 252 sessions per year is the annualisation convention used everywhere
  (`src.config.TRADING_DAYS`). Values are decimals internally (0.20 = 20 %); the interface
  converts to percent and labels it.
* No sample mean is subtracted (root-mean-square). Over 5 or 20 sessions the mean daily return
  is small relative to its noise, and the choice keeps the target on the same scale as the
  RMS feature estimators and baselines.
* The target on row `t` uses sessions `t+1 .. t+h`, so it becomes observable at the close of
  `t+h`. It is NaN unless all `h` future returns exist, so the last `h` rows never have a target:
  they are used for inference only, never for training or evaluation.
* The code computes it as `(r**2).rolling(h, min_periods=h).sum().shift(-h)`, the only forward
  shift in `src/` (a static test enforces this).

## 3. Features

Thirty causal model features (lagged returns, momentum over 5/10/20/60 sessions, realised
volatility over several windows, downside volatility, EWMA volatility, high-low and gap ranges,
distance from and slope of moving averages, trend efficiency, volume ratio and z-score,
drawdowns, and three optional benchmark features) plus one regime-only feature. Every value on
row `t` uses sessions `<= t` only: trailing windows with `min_periods = window`, no centred
windows, no backward filling and no full-sample normalisation. Imputation and scaling happen
inside the model pipelines and are fitted on training rows only. The benchmark is aligned to the
stock's sessions without filling. Full list with formulas and lookbacks:
[features.md](features.md).

## 4. Leakage prevention

### 4.1 Purged walk-forward

All historical forecasts come from a walk-forward on the modelling frame (rows after a
252-session warm-up). At each refit session `T` (every `refit_every = 21` sessions):

```
position p:  first ...... c0-h | c0-h+1 .. c0-1 | c0 ........ T-h | T-h+1 .. T-1 | T ........ T+20
companion:   [ training rows ]   purge (h-1)      [ calibration ]   not yet        |
                                                                    labelled (h-1) |
point model: [ training rows: every label observable at the close of T .......... ]
forecasts:                                                                         [ rows predicted by the fit at T ]
```

* Only labels observable at the close of `T` are used (`p <= T - h`).
* The calibration segment is the last `C = 252` observable labelled rows (`c0 .. T - h`).
* The companion model's training rows end at `c0 - h`, so no training target window overlaps a
  calibration target window: `h - 1` rows are purged between them.
* Forecast rows start at `T`; their target windows start at `T + 1`, after every outcome used
  by the fit.
* Every window is checked by `assert_no_overlap`, and an end-to-end test
  (`tests/test_pipeline_leakage_e2e.py`) runs the whole pipeline twice on synthetic data that
  differ only in their end date and requires bit-identical forecasts, intervals, baselines, refit
  dates and causal regime posteriors for every earlier date, and identical backtest paths up to
  the shorter run's final session (where that run liquidates).

The first refit is at `T0 = min_train + C + 2h - 2` (504 training rows, two purge gaps of
`h - 1`, 252 calibration rows). With the defaults the 20-session protocol needs 1,044 modelling
rows (1,296 sessions including the warm-up) for the full calibration window; the calibration
window is shortened, with a warning, down to 126 rows when history is shorter, and the loader
refuses fewer than 1,300 sessions (`data.min_sessions`).

### 4.2 Development, gap and holdout

Labelled out-of-sample rows are split chronologically:

* **holdout**: the last 30 % (at least 126 rows). It is never used for any choice.
* **gap**: the `h` rows before the holdout. Their labels are observable only after the holdout
  begins, so they are scored in neither segment.
* **development (dev)**: all earlier rows, in four contiguous folds `D1..D4`.
* **unlabeled**: the last `h` rows (forecasts exist, targets do not yet).

### 4.3 Tuning on development rows only

With `tune: true`, each model's three-candidate grid is compared by mean QLIKE on dev rows,
using a coarser walk-forward (refit every 63 sessions) whose predictions stop at the last dev
row. Every label involved is observable before the holdout begins (the gap guarantees it). The
winner is then used for the full walk-forward, including the refits inside the holdout, which
follow the preset schedule and only use then-observable labels. Because dev rows selected the
hyper-parameters, dev metrics of the selected configuration are optimistic and are labelled as
such; the holdout is the primary test.

### 4.4 Point model and companion calibration model

With the default `point_model_training: all_observable`, each refit makes two fits of the same
specification and parameters:

* the **point model**, trained on every label observable at the close of `T`, produces the
  forecasts, so it is as fresh as the data allow;
* the **companion model**, trained only on the purged rows before the calibration segment,
  predicts the calibration rows; its log residuals size the interval.

With `before_calibration` (the strict split layout) the point model is the companion model
itself, so it never sees the most recent year of labels. Section 11 reports how the two
layouts compared.

### 4.5 Latest forecast kept separate

The forecast for the sessions after the last available close is made by the same construction
at `T = N - 1`. It is stored separately and never enters historical metrics, coverage, feature
importance or the backtest. Every historical forecast comes from a model fitted only on data
available before it; no historical result uses a model trained on all data.

## 5. Models

All models map causal features at `t` to a strictly positive annualised volatility forecast
(floored at 1e-5 as a numerical guard).

* **Historical volatility (baseline)**: `hist_t = sqrt(252/20 * sum_{i=0..19} r_{t-i}^2)`,
  used as the forecast for every horizon.
* **EWMA (baseline)**: RiskMetrics recursion with `lambda = 0.94`, variance initialised as the
  mean of the first 20 squared returns, `s2_t = 0.94 s2_{t-1} + 0.06 r_t^2`,
  `ewma_t = sqrt(252 s2_t)`; flat across horizons. The `ewma_vol` feature is the same number.
* **`gbm_qlike` (default)**: scikit-learn `HistGradientBoostingRegressor(loss="gamma")` fitted
  on the realised variance `y^2`. With the log link the predictions stay positive. The gamma
  half-deviance `s2/mu - ln(s2/mu) - 1` is exactly the QLIKE loss used for evaluation (the full
  deviance is 2 x QLIKE), so the model is fitted with the loss it is judged on. The prediction
  estimates `E[realised variance | features]`; the reported volatility is its square root,
  which by Jensen's inequality is slightly above `E[volatility | features]`.
* **`gbm_logvol`**: `HistGradientBoostingRegressor(loss="squared_error")` on `ln(y)`, forecast
  `exp(prediction)`. This approximates the conditional median of volatility and is biased low
  for the mean; QLIKE penalises under-prediction. The bias is documented, not corrected.
* **`har_ridge`**: a HAR-style log-linear ridge regression of `ln(y)` on `ln` of `rv_5`, `rv_20`,
  `rv_60` and `ewma_vol` (median imputer, standard scaler, ridge, all inside one pipeline fitted
  on training rows); forecast `exp(prediction)` (also a median-type forecast).

* **`har_qlike`** fits a log-link model for variance with the four logged HAR scales,
  downside variance share and the current signed return in daily RMS units. Median imputation
  and standardisation are learned on the training rows. A damped Newton method minimises mean
  QLIKE plus `alpha / 2` times the squared slope norm, leaving the intercept free. The
  square root of fitted variance gives the volatility estimate. The ticker grid is
  `0.01, 0.001, 0.1`. The [industry experiment](../research/industry/README.md) fixes `0.01`
  for every window.

Boosting is deliberately shallow and regularised (candidates: 3 to 7 leaves, at least 100 rows
per leaf, 100 iterations, L2 penalty 1): consecutive targets overlap in `h - 1` returns, so a
thousand training rows hold only about `1000 / h` independent outcomes. Early stopping is
disabled everywhere because scikit-learn's internal validation split is random, not
chronological.

### Matched GJR-GARCH comparison

For each ticker horizon the [comparison](../src/evaluation/challenger.py) takes the final
model's recorded holdout origins and refit dates. At each distinct refit close it fits
[zero-mean GJR-GARCH(1,1)](../src/models/gjr.py) using the most recent 2,520 observed daily
log returns or the configured training cap, whichever is smaller. A fit may use fewer if
history is short, with a minimum of 63. GJR learns from contemporaneous daily returns.
A supervised target of length `h` is only available `h` closes after its origin. The two
training sets therefore have different rows even when both models refit on the same close.

For a return `r` and its previous one-day conditional variance `v` the updated state is
`omega + alpha * r² + gamma * min(r, 0)² + beta * v`. Multi-step projection uses
`rho = alpha + gamma / 2 + beta` under a symmetric-shock assumption. Each additional step
uses `omega + rho * previous`. Average the next `h` variances and annualise before taking
the square root. Intervening returns update the state between fits. If a refit precedes
the holdout, filtering includes the days leading up to the first scored origin.

Every holdout row must match. A failed window suppresses the entire comparison for that
horizon with a reason. Positive `delta` means mean QLIKE is lower for the selected model.
At 252 or more consecutive scored dates a pointwise 95% basic interval uses 9,999 circular
63-session block draws, seed 94107. This is descriptive and separate from the primary
baseline verdicts. Fewer dates yield scores without an interval. The pipeline does not
use this result for model selection, interval estimation, trading or risk sizing.

## 6. Forecast intervals

For each refit, the companion model predicts the calibration rows and the log residuals
`e_i = ln(y_i) - ln(pred_i)` are sorted. With `alpha = 1 - coverage` (coverage 0.80 by default)
and the finite-sample ranks

```
k_lo = floor((n + 1) * alpha / 2)        k_hi = ceil((n + 1) * (1 - alpha / 2))
```

the interval for a point forecast `p` is `[p * exp(e_(k_lo)), p * exp(e_(k_hi))]`. A rank below 1
gives a lower bound of 0 and a rank above `n` an unbounded upper limit; the lower bound is never
negative. This is split-conformal in form. If the calibration residuals and the future residual
were exchangeable, each tail would be missed with probability at most `alpha / 2`. They are not:
volatility errors are serially dependent, overlapping targets share returns, markets shift
between the calibration year and the forecast period, and under `all_observable` the point
model is a newer fit than the companion model whose errors size the interval. **There is no
coverage guarantee.** VolatilityLab therefore reports, for dev and holdout separately, the
realised coverage, the average width, the sample size and dates, coverage by fold and a
63-row rolling coverage, and it warns when coverage misses the nominal level by more than 10
percentage points, when fewer than 60 rows were evaluated, when the calibration window had to be
shortened, and when the mean absolute log error over the last 63 labelled forecasts exceeds 1.5
times the calibration-period level (a noisy early-warning signal, not a test).

## 7. Evaluation

Every comparison uses identical timestamps: a row is scored only if the target and all three
forecasts (ML, historical volatility, EWMA) exist.

* **MAE** and **RMSE** in decimal volatility units.
* **QLIKE** on the variance scale (Patton, 2011): `mean(s2/h2 - ln(s2/h2) - 1)` with
  `s2 = y^2` and `h2 = forecast^2`. It is 0 for a perfect forecast and penalises
  under-prediction of variance more than over-prediction. It is the primary loss.
* **Relative improvement** `100 * (baseline loss - ML loss) / baseline loss`: positive means the
  ML model is better.
* **Diebold-Mariano test** on per-row QLIKE differences `d_t = L_ML - L_baseline`:
  `DM = mean(d) / sqrt(LRV / n)`, where the long-run variance uses the rectangular (equal-weight)
  kernel over lags `1 .. h - 1` (the original Diebold-Mariano choice; the Bartlett estimate is a
  fallback when the rectangular one is not positive), multiplied by the Harvey-Leybourne-Newbold
  small-sample factor `sqrt((n + 1 - 2h + h(h-1)/n) / n)`, with a two-sided p-value from a
  Student t with `floor(n/h) - 1` degrees of freedom (`n - 1` when `h = 1`). At least 30 rows are
  required.

  Why this construction: targets of rows `t` and `t + k` share `h - k` returns, so loss
  differentials are autocorrelated up to lag `h - 1` even for an optimal forecast. Bartlett
  weights down-weight exactly those autocovariances and understate the variance of the mean.
  The code documents a simulation of overlapping, heavy-tailed, volatility-clustered errors with
  no true difference in which Bartlett weights with `t(n - 1)` rejected 11-13 % of the time at
  the nominal 5 % level, and this construction 4.3-5.3 %; `tests/test_metrics.py` checks that the
  size stays near 5 % for i.i.d. and MA(19) differentials. The degrees of freedom reflect that
  `n` overlapping outcomes contain only about `n / h` independent ones. The test remains
  approximate and has limited power at `h = 20`.
* **Verdict**: "better" or "worse" only when the DM p-value is below 0.05, otherwise "no clear
  difference" (which means the data cannot distinguish the models, not that they are equal).
  Raw losses, improvements and p-values stay visible next to every verdict.
* Results are also shown by development fold and by calendar year (against the better baseline
  of each year, chosen after the fact, a deliberately demanding comparison), and the sentence
  "Did ML beat simple baselines?" starts with Yes (every holdout comparison at every computed
  horizon is "better"), Partly (at least one is) or No.

## 8. Market regimes

* **Inputs**: `log_rv_20`, `mom_20`, `mom_60`, `efficiency_60`, `drawdown_252`, all trailing.
* **Causal walk-forward**: fits at sessions `T_j` every 63 sessions after a 504-session minimum.
  Each fit standardises with a `StandardScaler` fitted on rows `<= T_j` and fits a 4-state
  full-covariance `GaussianMixture` (3 initialisations, `reg_covar = 1e-4`) on the same rows.
  The fit scores only the following sessions, so every historical posterior was computable at
  that session's close with a model that had not seen it.
* **Identity**: the first fit numbers states by mean `log_rv_20` (S1 = calmest). Each later fit
  is matched to the previous fit's component means with the Hungarian algorithm
  (`linear_sum_assignment`, distances in units of the current training standard deviation); a
  matched distance above 1.5 flags the refit because a state's meaning may have changed.
* **Descriptions** come from the training-period averages of the sessions assigned to each state
  (`src/regimes/labeling.py`): a volatility word relative to the asset's own history (20/40/60/80th
  percentile cut points: very low, low, moderate, elevated, high), a direction from the
  annualised mean 60-session momentum with fixed thresholds (+/-8 % and +/-25 % a year:
  strong downtrend, downtrend, sideways, uptrend, strong uptrend), an efficiency qualifier
  relative to the 25th/75th percentiles ("persistent trend", "directional swings", "choppy") and
  a drawdown qualifier with fixed thresholds ("in drawdown" below -15 %, "near highs" above -3 %).
  States that would share a description are told apart by the characteristic that differs most
  (at least 0.25 standard deviations); the state id is always kept.
* **Current regime**: a final fit on all sessions through the last close (causal as of that
  close, but in-sample for the last session), matched to the walk-forward identities; the causal
  walk-forward assignment of the same session is shown alongside.
* **Retrospective**: the in-sample posteriors of that full-sample fit are available only behind a
  display toggle and are always labelled "Retrospective"; they are never used for the causal
  history, transitions or durations.
* Membership probabilities are posterior probabilities within the fitted mixture. They are not
  probabilities of profit, direction or persistence, and they ignore the uncertainty of the
  estimated model.

## 9. Feature importance

Block permutation importance on the final holdout of the displayed horizon:

* Each holdout row is re-predicted by the same walk-forward model that produced its forecast
  (never a later model and never the latest-forecast model); no model is refitted.
* A feature's values are shuffled in contiguous blocks of 20 sessions within the holdout; the
  importance is the mean increase in QLIKE over 10 repeats (the same permutation is used for
  every feature within a repeat), with the standard deviation over repeats. Whole feature groups
  are also permuted jointly.
* Caveats shown with the result: correlated features share or split importance; importance is
  predictive, not causal; it is global and explains no single forecast; the spread reflects only
  the random block orders; and the holdout audit is not used, and must not be used, to select
  features or tune the model.

## 10. Backtest

A long-only volatility-targeting experiment on historical out-of-sample 20-session forecasts
(the backtest always uses `h = 20`, whichever horizon is displayed).

* **Rules**: `w_t = clip(0.10 / forecast_t, 0, 1)` with the ML forecast (`vt_ml`) or the
  historical-volatility forecast (`vt_hist`), and buy-and-hold (`w = 1`). The remainder is cash
  earning `cash_rate_annual` (0 % by default, disclosed).
* **Dates**: from the first session on which both forecasts exist to the last session; all three
  strategies use identical dates. This period starts at the first out-of-sample forecast, so it
  covers development, gap and holdout forecasts; holdout metrics are reported separately by
  re-basing each equity curve at the holdout start. Development-period forecasts are
  out-of-sample in time, but the ML hyper-parameters were selected on them.
* **Timing**: the weight decided at the close of `t` is executed at the open of `t + 1`. The
  overnight move accrues to the position held before the trade, the intraday move to the new
  position, so no return is earned before the fill. Day 0 is all cash.
* **Costs**: `(commission + slippage) / 10,000` per unit of traded notional on every buy and sell
  (1 + 4 bps by default, illustrative). Trades are sized so the post-cost weight is exactly the
  target: buy `N = (w* V - H) / (1 + w* c)`, sell `N = (w* V - H) / (1 - w* c)`. A 5 percentage
  point rebalance band suppresses small trades (a full exit is never suppressed). Any position
  left at the end is sold at the last close with the same cost. No leverage, no shorting.
* **Prices**: split- and dividend-adjusted open and close prices as a total-return
  approximation; they are not literal historical execution prices.
* **Metrics**: cumulative return, CAGR, annualised volatility, Sharpe (risk-free rate = the cash
  rate), Sortino (0 % minimum acceptable return, downside deviation over all days), maximum
  drawdown, Calmar, average exposure, annual turnover, total costs, number of trades, historical
  one-day 95 % VaR and expected shortfall. A metric is "not available", with the reason, when it
  is not meaningful (fewer than 20 returns, zero volatility, no drawdown, fewer than 100
  observations for VaR/ES). Gross (zero-cost) results, calendar-year returns, a cost
  sensitivity from 0 to 50 bps per side, and exposure and realised-versus-target volatility
  statistics are reported alongside.
* **Interpretation**: lower average exposure mechanically lowers volatility and drawdowns, so a
  smaller drawdown than buy-and-hold is not evidence of forecasting skill. The informative
  comparison is `vt_ml` against `vt_hist` on the same dates.

## 11. Design choices checked for sensitivity

**Point-model training layout.** The default (`all_observable`: point model on every observable
label, intervals from a companion model) was compared with the strict split layout
(`before_calibration`) on SPY and AAPL. Four runs on 2026-09-30 with otherwise default settings
(market data from the local cache, sessions 2016-01-04 to 2026-09-29, both horizons computed)
gave these ML mean QLIKE values (lower is better):

| Ticker | Horizon | Segment | all_observable | before_calibration |
|---|---:|---|---:|---:|
| SPY | 20 | holdout (2024-09-16 to 2026-08-31, n = 491) | 0.3515 | 0.3304 |
| SPY | 20 | development (2020-03-02 to 2024-08-15, n = 1,123) | 0.4776 | 0.4547 |
| SPY | 5 | holdout (2024-09-18 to 2026-09-22, n = 504) | 0.4146 | 0.4235 |
| SPY | 5 | development (2020-01-16 to 2024-09-10, n = 1,170) | 0.5950 | 0.6935 |
| AAPL | 20 | holdout (2024-09-16 to 2026-08-31, n = 491) | 0.2901 | 0.2847 |
| AAPL | 20 | development (2020-03-02 to 2024-08-15, n = 1,123) | 0.2422 | 0.3043 |
| AAPL | 5 | holdout (2024-09-18 to 2026-09-22, n = 504) | 0.5356 | 0.5159 |
| AAPL | 5 | development (2020-01-16 to 2024-09-10, n = 1,170) | 0.4904 | 0.6311 |

The two layouts gave similar results. At the 20-session horizon the strict layout was slightly
better on both holdouts and the default was better on AAPL's development period; at 5 sessions
the default was better on SPY's holdout and on both development periods. Realised holdout
coverage of the 80 % intervals was 73-81 % under both layouts. **The default was chosen on
principle, not on these results**: a forecast made at `T` should use every outcome observable at
`T`, and the interval should be sized by a model that never saw its calibration rows. Choosing
the layout by holdout performance would turn the holdout into development data, so this
comparison is an audit only. These are four runs on two tickers; they do not establish that
either layout is better in general.

## 12. Reproducibility

* Every run writes an experiment manifest (JSON, also stored in a SQLite experiment store) with
  the ticker and coverage, the provider and its version, the retrieval time, SHA-256 snapshot
  hashes of the cleaned price data (and the benchmark), the feature names and specs, the full
  configuration and its hash, all random seeds, the selected hyper-parameters, the exact
  training, calibration, development, gap and holdout dates, the evaluation metrics, the
  backtest assumptions, installed package versions, and the code version (git commit when the
  project is a git work tree, otherwise a SHA-256 over `src/**/*.py`).
* Models, regime fits and permutations are deterministic given their seeds; walk-forward results
  are identical for any number of parallel workers.
* Market data are cached as the raw provider frame with a content digest; re-running with the
  same requested range reuses the same snapshot until the user presses "Refresh data".
* The exported configuration JSON can be passed back to `scripts/run_research.py --config`.
* Synthetic runs are deterministic for a given ticker, seed, date range and NumPy version.

## 13. Limitations

* **Single-stock selection bias.** Results for one ticker say little about others, and the
  ticker picker lists well-known surviving large caps and ETFs, which favours stocks that did
  well enough to still be listed.
* **Overlapping targets.** Consecutive `h`-session targets share `h - 1` returns, so a holdout of
  about 490 rows holds only about 24 non-overlapping 20-session outcomes. Metrics, coverage and DM
  tests are correspondingly noisy.
* **Free data are not point-in-time.** Yahoo Finance data can be corrected or revised without
  notice, and the dividend adjustment is re-anchored to the latest session whenever a new
  dividend or split occurs. Survivorship and corporate-action history are the provider's.
* **Adjusted prices are not execution prices.** Backtest fills use adjusted open and close
  prices; there is no bid-ask spread, market impact, borrow or tax model, and costs are
  illustrative.
* **Backtest versus live gap.** A simulation on historical bars with ideal next-open fills cannot
  reproduce live trading (latency, partial fills, data errors on the day, behavioural
  constraints). The ML hyper-parameters were chosen on the development period that the full
  backtest also covers.
* **Model scope.** The target is realised volatility from daily closes only; the models ignore
  scheduled events, options-implied volatility and intraday data. Regime descriptions are
  statistical groupings, not economic facts.

## 14. Analysis tiers (full, short-history, basic)

A newly listed stock cannot support the full protocol: with the defaults the purged walk-forward
alone needs 918 modelling rows after a 252-session warm-up. Rather than refusing such tickers,
the pipeline chooses the deepest analysis the history supports and says which one it ran
(`src.pipeline.plan_analysis`; `ResearchResult.tier` and `tier_info`). Let `n` be the number of
usable daily sessions after cleaning. Prices are loaded with a floor of 63 sessions
(`BASIC_MIN_SESSIONS`); fewer raise `InsufficientHistoryError` with the sessions available, since
when, the 63 needed and "newly listed: try again later".

| Tier | Needs (defaults) | What runs |
|---|---|---|
| Full analysis | `n >= data.min_sessions` (1,300) **and** the walk-forward requirement of the user's configuration (`max(warm-up, 251) + minimum_history_rows`, 252 + 918 = 1,170) | Everything in sections 2-10, with the user's configuration unchanged. |
| Short-history analysis | `60 + minimum_history_rows(20, short profile)` = 60 + 498 = 558 | The same model and purged walk-forward with the short profile (below); regimes, importance and the backtest when feasible. Labelled "less reliable: fewer test points". |
| Basic analysis | 63 | No model: recent volatility, simple estimates and the typical move they imply. |

The requirement numbers of all three tiers, for the current configuration, are reported with
every run (`tier_info.requirements`), so the interface can say how much more history the next
tier needs. The decision uses the stock's own features only (benchmark features never gate the
modelling start). If a tier fails although the history is long enough (for example because some
input is never complete in these data), the next tier is used and the reason is reported.

**Full analysis unchanged.** The full tier runs exactly the pre-tier code path with the user's
configuration; `tests/test_full_tier_golden.py` checks its forecasts, intervals, evaluation
tables, regimes, importance and backtest. Windows uses the original bit-for-bit fingerprints
recorded before the tiers existed. Other platforms compare every table against a fixed synthetic
run from commit `d478b78`, with small numeric tolerances for differences between math libraries.
The input snapshot, session count and within-platform causality checks remain exact. `result.config` is always the user's configuration (the run id and cache keys do
not change); the configuration the models actually used is `result.effective_config`.

**Short profile** (`short_profile_config`), derived deterministically from the user's
configuration, every size capped, never raised:

* `model.min_train_size = min(user, 252)`, `calibration_size = min(user, 126)`,
  `min_calibration_size = min(user, 63)`, `min_holdout_size = min(user, 63)`,
  `n_dev_folds = min(user, 2)`;
* `model.tune = False`: with two short development folds a hyper-parameter search would mostly
  fit noise, and the development period would be even more optimistic; the first grid entry is
  used;
* features: every model feature whose lookback exceeds 60 sessions is left out (`dist_ma_200`,
  `drawdown_252`), and the warm-up is 60 sessions, so the modelling frame starts on the 61st
  session. No feature is computed differently;
* regimes: `regime.min_train_size = min(user, 252)`; the regime model runs only if at least
  `min_train_size + 1` sessions have complete regime inputs. Its `drawdown_252` input needs 252
  sessions first, so this means about 504 sessions; otherwise regimes are omitted with a plain
  note;
* feature importance and the backtest run as usual and are omitted with a note if the final test
  period or the out-of-sample forecasts are too short.

The walk-forward construction, purging, calibration, segments and evaluation are exactly those
of sections 4-7, only with smaller windows; every leakage guarantee holds unchanged: no forecast
uses data after its refit date. `tests/test_tiers.py` checks, for a history of at least about 621
sessions, that appending later data never changes earlier short-tier forecasts, intervals or
regime posteriors, and that the latest forecast equals the historical forecast made at the same
refit. Between 558 and about 620 sessions the calibration window is shortened to fit (63-125
rows instead of 126, with a warning). Its length, and so the refit schedule, then depends on the
total history, so appending sessions can change earlier forecasts and intervals in that band,
although no forecast uses data after its refit date. From about 621 sessions (60 warm-up + 252
training + 126 calibration + the purge gaps and evaluation rows of the 20-session horizon) the
window is the full 126 rows and earlier forecasts no longer change
(`tests/test_listing_robustness.py` pins the band). What changes is precision: with as few as 63 holdout rows at the
20-session horizon there are only about three non-overlapping outcomes, so comparisons with the
baselines and interval coverage are very noisy. The short tier is always labelled as less
reliable.

**Basic analysis** (`compute_basic_analysis`, `ResearchResult.basic`): no model, no walk-forward,
no intervals, regimes, importance or backtest; no model could be tested honestly with so few
sessions. From the cleaned prices with the canonical causal estimators
(`src.features.volatility`, `src.models.baselines`), all values on session `t` using sessions
`<= t` only:

* daily log returns and the trailing RMS volatility over 5, 10, 20 and 60 sessions where defined;
* the historical-volatility baseline (20 sessions) and the EWMA estimate (lambda 0.94,
  initialised on 20 returns) at the last session;
* the typical move over the horizon from the EWMA estimate, `sigma = ewma * sqrt(h / 252)` (one
  standard deviation, size not direction), and in the listing currency
  `last reported close * sigma`;
* the last reported close and the latest simple return;
* the position of the latest 20-session volatility and of the EWMA estimate within every
  earlier 20-session reading (`100 * mean(history < value)`) and the median reading. The history
  is short, and every such comparison says so;
* the feature frame from the first session with a 60-session volatility, for the volatility
  landscape.

These are simple estimates, labelled as such, never presented as forecasts from a tested model.

**Volume.** If the provider's volume is unusable (a volume feature has no value at all after the
warm-up, e.g. volume reported as zero throughout), the two volume features are left out of the
models for that run with a warning. Any usable volume keeps them, so normal tickers are
unaffected.
