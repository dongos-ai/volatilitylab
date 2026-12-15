> **SYNTHETIC DEMO DATA — simulated prices, not real market data.** Nothing in this report describes a real security or real market prices.

# SYNTHETIC DEMO DATA — VolatilityLab research report: SPY (20-session horizon)

_Educational research output generated automatically from the measured results of one run. Not investment advice and not a trading recommendation. Observed data, forecasts, out-of-sample evaluations, model probabilities and simulated backtests are labelled as such._

> **Analysis tier: Full analysis.** SPY has 2,608 usable daily sessions since 2016-01-04 (about 10.3 years), enough for the full research protocol: a machine-learning forecast tested walk-forward on data it had not seen, a forecast range, market regimes, feature importance and a backtest.

## 1. Run metadata

| Item | Value |
| :--- | :--- |
| Run ID | 20261215T144252Z-SPY-h20-SYN-cb5421e3 |
| Created (UTC) | 2026-12-15T14:42:52Z |
| Data mode | SYNTHETIC DEMO DATA |
| Analysis tier | Full analysis |
| Ticker | SPY |
| Price units | simulated price units |
| Data coverage | 2016-01-04 to 2025-12-31 (2,608 sessions) |
| Requested range | 2016-01-04 to 2025-12-31 |
| Provider | synthetic (synthetic-v2 (numpy 2.5.3, seed 7)) |
| Retrieved at (UTC) | 2026-12-15T14:42:52+00:00 |
| Data snapshot SHA-256 | bd0b36bf8c837ffe1af9586e8172c56a2c6d79f93d4cf618927445c91ebfa62b |
| Configuration hash | cb5421e32aec6c33 |
| Code version | git 6644460d2bb959c8660466b3ac5c75b7e5bfff12 |
| Model | HAR-style ridge regression (log-linear) (`har_ridge`) |
| Selected horizon | 20 sessions (computed: 20) |
| Benchmark features | not used |
| Last session | 2025-12-31 (end-of-day data, not live prices) |

## 2. Research question

Can a machine-learning forecasting model (HAR-style ridge regression (log-linear)) forecast the realised volatility of SPY over the next 20 sessions more accurately, out of sample, than two simple baselines — trailing 20-session historical volatility and an EWMA (λ = 0.94) estimate? This run uses SYNTHETIC DEMO DATA (simulated prices labelled 'SPY', not a real security) from 2016-01-04 to 2025-12-31. Horizons computed: 20 sessions (the volatility-targeting backtest always uses the 20-session forecast).

Secondary questions: how reliable are the forecast intervals, which market regime does a Gaussian mixture assign to recent sessions, which inputs the model relies on, and whether using the forecasts to size a long-only position changes risk in a simulated backtest. This is an educational research tool, not investment advice or a trading system.

## 3. Target definition

The forecast target on row *t* is the annualised realised volatility over the next *h* sessions:

```
sigma_(t,h) = sqrt((252 / h) * sum_{i=1..h} r_(t+i)^2)
r_t         = ln(P_t / P_(t-1))      (P = split- and dividend-adjusted close)
```

- Annualisation uses the 252-session convention; values are decimals internally (0.20 = 20%) and are shown as percentages in this report.
- The forecast is made with information up to the close of *t*; the selected horizon is h = 20 sessions (computed: 20).
- The last *h* rows have no target yet: they are used for inference only, never for training or evaluation.
- Forecast losses: MAE and RMSE in decimal volatility units (0.0100 = 1 volatility point) and QLIKE on the variance scale, `QLIKE = s2/f2 - ln(s2/f2) - 1` with `s2 = y^2`, `f2 = forecast^2` (0 for a perfect forecast; under-prediction is penalised more than over-prediction).

## 4. Data and adjustment conventions

**Adjustment convention.** Synthetic prices with no corporate actions (SYNTHETIC DEMO DATA)

Features, targets and backtests all use the same adjusted open/high/low/close prices; the 'latest close' shown in the app is the provider's reported close (`raw_close`), used for display only. End-of-day data are never described as live prices.

**Data notes**
- SYNTHETIC DEMO DATA: simulated prices for the label 'SPY' (seed 7); they are not market observations of any real security.

**Data-quality checks (SPY).** Rows: 2,608 raw, 2,608 after cleaning. Nothing was filled or interpolated.

No data-quality issues were flagged.

**Run notes**
- The benchmark (SPY) is the analysed ticker itself, so benchmark features were omitted (they would duplicate the ticker's own features).

## 5. Methodology and leakage prevention

- **Features.** All features are trailing statistics that use data up to the close of *t* only (no centred windows, no back-filling, no normalisation with full-sample statistics). Learned preprocessing sits inside scikit-learn pipelines fitted on each training window.
- **Walk-forward.** The model is refitted every 21 sessions on an expanding window (minimum 504 training rows). A refit at session *T* uses only rows whose target was observable at *T* (rows p ≤ T − h). Predictions for the following sessions are stored as historical out-of-sample forecasts.
- **Purging.** Training targets of the calibration (companion) model end before the calibration segment begins, so no training target window overlaps a calibration target window.
- **Segments.** Labelled out-of-sample rows are split into development rows (4 folds), a purge gap of *h* rows and a final holdout (at least 30% of the rows, minimum 126). The holdout is never used for any choice.
- **Tuning.** Off: the default parameters were used.
- **Point and companion models.** At each refit the point forecast comes from a model trained on every label observable at that date; a companion model of the same specification, trained only on rows before a held-back calibration segment, predicts that segment, and the empirical quantiles of its log errors define the interval `[f * exp(q_lo), f * exp(q_hi)]` around the point forecast *f* (lower bound never negative).
- **Intervals.** Nominal coverage 80%; the recent-error check compares the last 63 labelled out-of-sample errors with the calibration errors.
- **Latest forecast.** Made by a separate fit at the last session; it is never part of the historical evaluation or the backtest.
- **Baselines.** Historical volatility (trailing 20-session RMS of log returns) and EWMA (λ = 0.94) are scored on exactly the same timestamps as the ML model.

**Model: HAR-style ridge regression (log-linear).** **HAR-style ridge regression (log-linear).** A linear model in logs: ln(y) is regressed on ln(rv_5), ln(rv_20), ln(rv_60) and ln(ewma_vol) (inputs clipped at 1e-6), in the spirit of Corsi's heterogeneous autoregressive (HAR) model. A scikit-learn `Pipeline` (median imputer → standard scaler → ridge) is fitted on the training rows only. The forecast is **exp(prediction)**, which approximates the conditional **median** of volatility (biased low for the mean).

| h | First OOS forecast | Refits | Calibration rows | Development rows | Gap rows | Holdout rows | Unlabelled rows |
| :--- | :--- | ---: | ---: | :--- | ---: | :--- | ---: |
| 20 | 2020-01-07 | 75 | 252 | 2020-01-07 to 2024-01-26 (n=1,059) | 20 | 2024-02-26 to 2025-12-03 (n=463) | 20 |

h = 20: no hyper-parameter search; parameters `{'alpha': 10.0}`.

**How leakage was prevented**

- **Causal features.** Every feature on row *t* uses data up to the close of *t* only: trailing windows, no centred windows, no back-filling, no normalisation with full-sample statistics.
- **Observable labels only.** The target of row *p* becomes known at the close of *p + h*; a model refitted at session *T* trains only on rows *p ≤ T − h*.
- **Walk-forward, h = 20.** 75 refits every 21 sessions on an expanding window; the first out-of-sample forecast is dated 2020-01-07. Development rows 2020-01-07 to 2024-01-26 (n = 1,059), a purge gap of 20 rows, and the holdout 2024-02-26 to 2025-12-03 (n = 463); the last 20 rows have no observed label yet and are never scored.
- **Purging.** Interval calibration uses the last 252 observable labels before each refit; the companion model that produces the calibration errors trains only on rows whose target windows end before the calibration segment starts, so no training target overlaps a calibration target.
- **Point model.** Each point forecast comes from a model trained on every label observable at the refit date; the interval uses the companion model's calibration errors.
- **No tuning.** Default parameters were used; the holdout was not used to choose anything.
- **Identical timestamps.** The ML model and both baselines are scored on exactly the same rows.
- **Latest forecast kept separate.** The forecast for the last session comes from a separate fit and is never part of the historical evaluation or the backtest.
- **Backtest timing.** Only historical out-of-sample 20-session forecasts are used; a weight decided at the close of *t* is executed at the open of *t + 1*, and no return is earned before the fill.
- **Regimes.** Historical regime assignments are causal walk-forward posteriors (first out-of-sample session 2018-11-26); the optional full-sample fit is labelled RETROSPECTIVE.
- **Feature importance** is an audit on the final holdout with the already-fitted walk-forward models; it is not used to select features or tune the model.

## 6. Forecast results

**Did ML beat simple baselines?** Partly — on the holdout the ML model was clearly better than the historical-volatility baseline (h = 20), but not clearly better than the EWMA baseline (h = 20).

**h = 20 sessions (selected horizon; drives the backtest)**
- Holdout (2024-02-26 to 2025-12-03, n = 463 forecasts, about 23 non-overlapping 20-session windows): ML mean QLIKE was 43.7% lower than the historical-volatility baseline (0.2154 vs 0.3825; p = 0.035; verdict: better); and 26.9% lower than the EWMA baseline (0.2154 vs 0.2946; p = 0.058; verdict: no clear difference).
- Development period (2020-01-07 to 2024-01-26, n = 1,059, no hyper-parameter search was run): ML mean QLIKE was 29.0% lower than the historical-volatility baseline (0.3148 vs 0.4436; p = 0.031; verdict: better); and 5.0% lower than the EWMA baseline (0.3148 vs 0.3314; p = 0.698; verdict: no clear difference).

No hyper-parameter search was run, so the development rows were not used for model selection; the holdout remains the designated final test.

QLIKE is a variance-based loss (lower is better). Verdicts use an approximate Diebold-Mariano test that allows for overlapping targets; 'no clear difference' means the data cannot distinguish the models, not that they are equally good.

### Horizon h = 20 sessions — selected horizon (used by the backtest)

**Latest forecast (FORECAST, not an observation)**

- Point forecast: **25.5%** annualised volatility over the next 20 sessions, made at the close of 2025-12-31.
- 80% interval: 14.7% to 37.2% (calibrated on 252 rows, 2024-12-17 to 2025-12-03; companion model trained through 2024-11-19).
- Baselines at the same close: historical volatility 25.1%, EWMA 24.1%.
- Training cutoff: rows 2016-12-21 to 2025-12-03 (2,336 rows); the last training label became observable at the close of 2025-12-31.
- Recent-error ratio (recent out-of-sample errors / calibration errors): 0.98.

**Holdout losses (OUT-OF-SAMPLE, primary test)**

| Model | MAE | RMSE | QLIKE | n | Dates |
| :--- | ---: | ---: | ---: | ---: | :--- |
| ML (har_ridge) | 0.0601 | 0.0752 | 0.2154 | 463 | 2024-02-26 to 2025-12-03 |
| Historical vol (20d) | 0.0719 | 0.0912 | 0.3825 | 463 | 2024-02-26 to 2025-12-03 |
| EWMA (λ=0.94) | 0.0681 | 0.0868 | 0.2946 | 463 | 2024-02-26 to 2025-12-03 |

**Additional holdout comparison with GJR-GARCH**

On the same 463 dates, mean QLIKE was 0.21541 for the selected model and 0.21123 for GJR-GARCH. GJR minus model was -0.00419. Positive values favour the selected model. Pointwise 95% basic interval [-0.04032, +0.03709] from 9,999 circular resamples in blocks of 63 sessions.

GJR used 23 matched refits with 2,117 to 2,520 daily returns and daily updates. This descriptive check has no role in selection or risk sizing.

**Development-period losses (out-of-sample, optimistic)** — No hyper-parameter search was run in this run.

| Model | MAE | RMSE | QLIKE | n | Dates |
| :--- | ---: | ---: | ---: | ---: | :--- |
| ML (har_ridge) | 0.0747 | 0.0993 | 0.3148 | 1,059 | 2020-01-07 to 2024-01-26 |
| Historical vol (20d) | 0.0830 | 0.1111 | 0.4436 | 1,059 | 2020-01-07 to 2024-01-26 |
| EWMA (λ=0.94) | 0.0788 | 0.1047 | 0.3314 | 1,059 | 2020-01-07 to 2024-01-26 |

**ML versus baselines** (improvement = 100 × (baseline loss − ML loss) / baseline loss; positive = ML better; verdict 'better'/'worse' only if the approximate Diebold-Mariano p < 0.05)

| Segment | Comparison | QLIKE impr. | MAE impr. | RMSE impr. | DM stat | DM p | n | Verdict |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| holdout | ML vs historical-volatility | +43.7% | +16.5% | +17.6% | -2.24 | 0.035 | 463 | better |
| holdout | ML vs EWMA | +26.9% | +11.8% | +13.4% | -2.00 | 0.058 | 463 | no clear difference |
| dev | ML vs historical-volatility | +29.0% | +10.0% | +10.6% | -2.22 | 0.031 | 1,059 | better |
| dev | ML vs EWMA | +5.0% | +5.2% | +5.1% | -0.39 | 0.698 | 1,059 | no clear difference |

On the holdout (463 forecasts, 2024-02-26 to 2025-12-03, 20-session horizon), the ML model's mean QLIKE was 43.7% lower (better) than the historical-volatility baseline (approximate Diebold-Mariano p = 0.035; verdict: better), and 26.9% lower (better) than the EWMA baseline (approximate Diebold-Mariano p = 0.058; verdict: no clear difference). Overlapping targets make these observations far from independent (about 23 non-overlapping 20-session windows), which the test accounts for only approximately, so verdicts are evidence rather than proof.

**Results by validation fold** (D1..Dk development folds, H holdout)

| Fold | Segment | Dates | n | QLIKE ML | QLIKE hist | QLIKE EWMA | ML vs hist | ML vs EWMA |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| D1 | dev | 2020-01-07 to 2021-01-11 | 265 | 0.1428 | 0.1924 | 0.1202 | +25.8% | -18.9% |
| D2 | dev | 2021-01-12 to 2022-01-17 | 265 | 0.3640 | 0.6042 | 0.4687 | +39.8% | +22.3% |
| D3 | dev | 2022-01-18 to 2023-01-23 | 265 | 0.5077 | 0.5128 | 0.4484 | +1.0% | -13.2% |
| D4 | dev | 2023-01-24 to 2024-01-26 | 264 | 0.2444 | 0.4651 | 0.2880 | +47.5% | +15.2% |
| H | holdout | 2024-02-26 to 2025-12-03 | 463 | 0.2154 | 0.3825 | 0.2946 | +43.7% | +26.9% |

**Results by calendar year** (best baseline chosen per year, a demanding comparison)

| Year | Segment | Dates | n | QLIKE ML | QLIKE hist | QLIKE EWMA | Best baseline | ML vs best |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- | ---: |
| 2020 | dev | 2020-01-07 to 2020-12-31 | 258 | 0.1445 | 0.1966 | 0.1226 | EWMA | -17.9% |
| 2021 | dev | 2021-01-01 to 2021-12-31 | 261 | 0.3706 | 0.6117 | 0.4751 | EWMA | +22.0% |
| 2022 | dev | 2022-01-03 to 2022-12-30 | 260 | 0.4993 | 0.4848 | 0.4139 | EWMA | -20.6% |
| 2023 | dev | 2023-01-02 to 2023-12-29 | 260 | 0.2606 | 0.4871 | 0.3284 | EWMA | +20.7% |
| 2024 | mixed | 2024-01-01 to 2024-12-31 | 242 | 0.1434 | 0.2284 | 0.1755 | EWMA | +18.3% |
| 2025 | holdout | 2025-01-01 to 2025-12-03 | 241 | 0.2773 | 0.5335 | 0.3992 | EWMA | +30.5% |

**Prediction-interval coverage**

| Segment | Nominal | Realised | Realised − nominal | n | Avg width | Dates |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| dev | 80% | 77.9% | -2.1 pp | 1,059 | 23.5% | 2020-01-07 to 2024-01-26 |
| holdout | 80% | 75.2% | -4.8 pp | 463 | 18.4% | 2024-02-26 to 2025-12-03 |

| Fold | Segment | Realised coverage | n | Avg width | Dates |
| :--- | :--- | ---: | ---: | ---: | :--- |
| D1 | dev | 78.9% | 265 | 15.7% | 2020-01-07 to 2021-01-11 |
| D2 | dev | 75.8% | 265 | 21.5% | 2021-01-12 to 2022-01-17 |
| D3 | dev | 73.2% | 265 | 30.8% | 2022-01-18 to 2023-01-23 |
| D4 | dev | 83.7% | 264 | 25.9% | 2023-01-24 to 2024-01-26 |
| H | holdout | 75.2% | 463 | 18.4% | 2024-02-26 to 2025-12-03 |

Consecutive targets overlap and volatility clusters, so interval hits are strongly autocorrelated; realised coverage is an estimate with sampling error and nominal coverage is not guaranteed.

Diebold-Mariano p-values use the original Diebold-Mariano long-run variance (equal weights on horizon-1 autocovariances, the dependence created by overlapping multi-session targets), the Harvey-Leybourne-Newbold small-sample correction, and Student-t critical values with one degree of freedom per non-overlapping target window (n/h - 1). In simulations of overlapping, volatility-clustered forecast errors with no true difference this test rejected at close to its nominal 5% rate (about 4-6%), but it remains an approximation: a 'better' or 'worse' verdict is evidence, not proof. 'No clear difference' means the data cannot distinguish the models, not that they are equally good.

**In which periods did it struggle?**

**h = 20 sessions**
- Calendar years where the ML model's QLIKE was worse than the better baseline that year (2 of 6): 2020 (dev, 2020-01-07 to 2020-12-31, n = 258): ML QLIKE 0.1445 vs EWMA 0.1226 (17.9% higher); 2022 (dev, 2022-01-03 to 2022-12-30, n = 260): ML QLIKE 0.4993 vs EWMA 0.4139 (20.6% higher).
- Validation folds where it was worse than the better baseline (2 of 5): fold D1 (dev, 2020-01-07 to 2021-01-11, n = 265): ML QLIKE 0.1428 vs EWMA 0.1202 (18.9% higher); fold D3 (dev, 2022-01-18 to 2023-01-23, n = 265): ML QLIKE 0.5077 vs EWMA 0.4484 (13.2% higher).

Choosing the better baseline separately for each year or fold is a deliberately demanding comparison, and short periods contain few independent observations, so single years are noisy. Years marked 'mixed' straddle the start of the holdout.

## 7. Market regimes

**Current state (MODEL PROBABILITY):** S4 · Moderate-vol strong downtrend, in drawdown for the session of 2025-12-31, membership probability 100.0% (fit on 2016-12-20 to 2025-12-31).

| State | Membership probability |
| :--- | ---: |
| S1 | 0.0% |
| S2 | 0.0% |
| S3 | 0.0% |
| S4 | 100.0% |

Final mixture fitted on all sessions through the last close; causal as of that close (the last session is in-sample for this fit).

> Regime membership probabilities are posterior probabilities within the fitted Gaussian mixture model: the model's relative weighting of its estimated clusters for a session's trailing features. They always sum to 100%, even for an unusual session that resembles no cluster well, and values near 0% or 100% are common because they ignore the uncertainty in the estimated model; they are not a calibrated measure of how reliable the classification is. They are not probabilities of profit, not probabilities of future price direction, and not probabilities that the state will persist. State descriptions summarise the training-period averages of the sessions assigned to each cluster; they are statistical groupings, not economic facts, and they can change when the model is refitted.

**State profiles** (training-period averages of the latest fit; descriptions are statistical groupings, not economic facts)

| State | Ann. vol | mom_20 | mom_60 | Efficiency 60 | Drawdown 252 | Training share | Training rows |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S1 · Moderate-vol downtrend, choppy | 22.5% | -1.8% | -3.5% | 0.06 | -10.5% | 18.8% | 443 |
| S2 · Elevated-vol strong uptrend, persistent trend | 29.0% | 6.4% | 19.3% | 0.23 | -3.7% | 27.4% | 646 |
| S3 · Moderate-vol uptrend | 23.9% | 1.8% | 5.5% | 0.08 | -5.7% | 36.9% | 869 |
| S4 · Moderate-vol strong downtrend, in drawdown | 23.6% | -4.1% | -13.0% | 0.19 | -18.8% | 16.9% | 399 |

**Transition probabilities** between consecutive causal assignments (row = from, column = to):

| From → to | S1 | S2 | S3 | S4 |
| :--- | ---: | ---: | ---: | ---: |
| S1 | 88.0% | 1.5% | 7.8% | 2.6% |
| S2 | 1.7% | 86.8% | 8.7% | 2.8% |
| S3 | 7.2% | 5.6% | 82.5% | 4.7% |
| S4 | 2.2% | 1.8% | 5.1% | 90.9% |

Average run length of causal assignments: S1 8.4 sessions, S2 7.6 sessions, S3 5.7 sessions, S4 10.8 sessions.

Causal walk-forward assignments start on 2018-11-26; 31 fits, of which 14 flagged a large move of a matched state's mean (state meaning may have changed).

A full-sample (retrospective) fit also exists for this run; wherever it is shown it carries the label: *RETROSPECTIVE (in-sample): posteriors from one mixture fitted on the full sample, so every historical session is classified by a model that had already seen later data. Not an out-of-sample result; use the causal walk-forward assignments for historical analysis.*

## 8. Feature importance

Block permutation importance on the **holdout** (2024-02-26 to 2025-12-03, n = 463 forecasts, h = 20); metric: increase in mean QLIKE when a feature is shuffled in blocks of 20 sessions (10 repeats; 23 walk-forward models). Larger = the models relied on it more.

| Rank | Feature | Group | Mean QLIKE increase | Std | Relative | Definition |
| ---: | :--- | :--- | ---: | ---: | ---: | :--- |
| 1 | ewma_vol | volatility | 0.2071 | 0.0473 | 96.2% | Exponentially weighted (RiskMetrics, lambda = 0.94) annualised volatility that gives the most weight to recent returns (weight half-life about 11 sessions); it is computed exactly like the EWMA baseline forecast at its default settings. |
| 2 | rv_60 | volatility | 0.0932 | 0.0287 | 43.3% | Annualised root-mean-square of the last 60 daily log returns (no mean subtracted), a trailing estimate of recent volatility. |
| 3 | rv_5 | volatility | 0.0009 | 0.0039 | 0.4% | Annualised root-mean-square of the last 5 daily log returns (no mean subtracted), a trailing estimate of recent volatility. |
| 4 | rv_20 | volatility | -0.0027 | 0.0055 | -1.3% | Annualised root-mean-square of the last 20 daily log returns (no mean subtracted), a trailing estimate of recent volatility; it equals the historical-volatility baseline forecast at the baseline's default 20-session window. |

Feature groups permuted jointly:

| Rank | Group | Features | Mean QLIKE increase | Relative |
| :--- | :--- | ---: | ---: | ---: |
| 1 | volatility | 4 | 0.1378 | 64.0% |

**Caveats**
- Block permutation: each feature is shuffled in contiguous blocks of consecutive sessions inside the evaluation period. This keeps short-range time dependence within a block but breaks the feature's alignment with the target. It assumes dependence longer than the block length is weak and that blocks are roughly exchangeable; results vary with the block length and the random block orders. With few blocks some blocks can stay in their original position, which dilutes the measured importance.
- Correlated features share or split importance: when several features carry similar information (for example several realised-volatility windows and EWMA volatility), permuting one leaves the others intact, so each can look unimportant even if together they matter. Group importance permutes a whole feature group jointly to show this. Permutation also creates feature combinations that may never occur in real data.
- Importance is predictive, not causal: it measures how much the fitted models' out-of-sample QLIKE worsens when a feature's values are shuffled, i.e. how much these models rely on it in this period, not whether the feature drives volatility.
- Importance is global: it summarises the whole evaluation period and does not explain any single forecast.
- Computed on the final holdout as an audit of an already-fixed model configuration (the walk-forward refits inside the holdout follow a preset schedule). It is not used, and must not be used, to select features or tune the model; doing so would turn the holdout into development data.
- The spread shown (standard deviation over repeats) reflects only the randomness of the block orders, not the sampling uncertainty of a finite evaluation period. Small values, especially those comparable to their spread, may be noise; a negative mean increase means the loss happened to be lower after shuffling.

## 9. Backtest

All figures in this section are **SIMULATED** on historical out-of-sample 20-session forecasts, 2020-01-07 to 2025-12-31 (1,562 sessions). They are not trading results or recommendations.

**Assumptions**
- Weight rule: w_t = clip(target_vol / forecast_vol_t, 0, max_weight) using the out-of-sample 20-session volatility forecast made at the close of t; buy-and-hold uses w_t = 1. Target volatility 10%, maximum weight 1.00.
- Leverage and shorting: Not allowed: every target weight lies in [0, 1] (the volatility-targeting weights are further capped at max_weight; buy-and-hold is always 1) and cash never becomes negative.
- Transaction costs: commission 1.0 bps + slippage 4.0 bps = 5.0 bps per side. Default transaction costs (commission plus slippage, charged per side on traded notional) are illustrative assumptions, not measured costs for any broker or security.
- Uninvested cash earns 0.00% per year, compounded per session as (1 + rate)^(1/252) - 1.
- Rebalance band: 0.05; initial capital 100,000.
- Money values (capital, costs) are in simulated price units.
- Each target weight is computed from forecasts available at the close of session t and is executed at the open of session t+1. The overnight move (close t to open t+1) accrues to the position held before the trade; only the intraday move (open to close of t+1) accrues to the new position. Trades are sized so that the post-cost weight equals the target exactly; with a rebalance band b > 0 no trade is made unless |target - current weight| > b (a target of 0 always exits in full, and a flat portfolio enters only when the target exceeds b). Day 0 is all cash.
- Any position still open on the last session is sold at that session's close and the same per-side cost rate is charged on the exit notional, so final equity is net of exit costs.
- Fills use split- and dividend-adjusted open/close prices as a total-return approximation; these are not literal historical execution prices.
- The backtest starts on the first session on which both the ML and the historical-volatility forecasts exist (day 0, all cash) and ends on the last available session; all strategies use identical dates. The target decided at the final close is never executed.
- Sharpe = mean(r - rf_d)/std(r - rf_d)*sqrt(252) with rf = the cash rate; Sortino uses a 0% minimum acceptable return and downside deviation over all days; VaR/ES are historical one-day losses; annualisation uses 252 sessions.

**Full period, net of costs**

| Metric | Buy & hold | Vol target · historical vol | Vol target · ML forecast |
| :--- | ---: | ---: | ---: |
| Cumulative return | 80.51% | 19.57% | 24.33% |
| CAGR | 10.00% | 2.93% | 3.58% |
| Annualised volatility | 27.32% | 11.24% | 10.88% |
| Sharpe ratio | 0.48 | 0.31 | 0.38 |
| Sortino ratio | 0.73 | 0.46 | 0.56 |
| Maximum drawdown | -43.78% | -21.98% | -21.18% |
| Calmar ratio | 0.23 | 0.13 | 0.17 |
| Average exposure | 100.00% | 46.42% | 43.16% |
| Annual turnover | 0.32x | 3.22x | 1.62x |
| Total transaction costs | 140.28 | 1,243.27 | 651.38 |
| Total costs (% of initial capital) | 0.14% | 1.24% | 0.65% |
| Number of trades | 2 | 217 | 144 |
| Historical 1-day VaR (95%) | 2.51% | 1.10% | 1.06% |
| Historical 1-day expected shortfall (95%) | 3.67% | 1.55% | 1.47% |
| Daily returns | 1,561 | 1,561 | 1,561 |

**Full period, gross (zero costs)**

| Metric | Buy & hold | Vol target · historical vol | Vol target · ML forecast |
| :--- | ---: | ---: | ---: |
| Cumulative return | 80.69% | 20.77% | 24.96% |
| CAGR | 10.02% | 3.09% | 3.66% |
| Annualised volatility | 27.32% | 11.24% | 10.89% |
| Sharpe ratio | 0.49 | 0.33 | 0.38 |
| Sortino ratio | 0.73 | 0.48 | 0.57 |
| Maximum drawdown | -43.75% | -21.85% | -21.03% |
| Calmar ratio | 0.23 | 0.14 | 0.17 |
| Average exposure | 100.00% | 46.42% | 43.16% |
| Annual turnover | 0.32x | 3.22x | 1.62x |
| Total transaction costs | 0.00 | 0.00 | 0.00 |
| Total costs (% of initial capital) | 0.00% | 0.00% | 0.00% |
| Number of trades | 2 | 217 | 144 |
| Historical 1-day VaR (95%) | 2.51% | 1.10% | 1.06% |
| Historical 1-day expected shortfall (95%) | 3.67% | 1.55% | 1.47% |
| Daily returns | 1,561 | 1,561 | 1,561 |

**Holdout sub-period, net of costs**

| Metric | Buy & hold | Vol target · historical vol | Vol target · ML forecast |
| :--- | ---: | ---: | ---: |
| Cumulative return | -34.93% | -16.31% | -16.61% |
| CAGR | -20.12% | -8.89% | -9.06% |
| Annualised volatility | 25.42% | 11.16% | 10.42% |
| Sharpe ratio | -0.76 | -0.78 | -0.86 |
| Sortino ratio | -1.04 | -1.07 | -1.17 |
| Maximum drawdown | -43.17% | -21.98% | -20.91% |
| Calmar ratio | -0.47 | -0.40 | -0.43 |
| Average exposure | 100.00% | 47.45% | 43.35% |
| Annual turnover | 0.52x | 3.47x | 1.82x |
| Total transaction costs | 32.55 | 324.28 | 168.77 |
| Total costs (% of initial capital) | 0.03% | 0.32% | 0.17% |
| Number of trades | 1 | 66 | 50 |
| Historical 1-day VaR (95%) | 2.43% | 1.16% | 1.08% |
| Historical 1-day expected shortfall (95%) | 3.66% | 1.61% | 1.49% |
| Daily returns | 482 | 482 | 482 |

Holdout metrics re-base each net equity curve at the close of the first backtest session on or after the holdout start (2024-02-26); positions held at that close carry in without a re-entry cost, and the first holdout return is the following session's. Currency amounts (equity, costs) are for a portfolio re-based to the initial capital at that close. The sub-period runs to the last session, including the final sessions whose forecast targets are not yet observable (their forecasts are still genuine out-of-sample signals).

**Cost sensitivity** (Sharpe / CAGR at each total per-side cost)

| Cost (bps per side) | Buy & hold | Vol target · historical vol | Vol target · ML forecast |
| :--- | :--- | :--- | :--- |
| 0 | 0.49 / 10.0% | 0.33 / 3.1% | 0.38 / 3.7% |
| 5 | 0.48 / 10.0% | 0.31 / 2.9% | 0.38 / 3.6% |
| 10 | 0.48 / 10.0% | 0.30 / 2.8% | 0.37 / 3.5% |
| 25 | 0.48 / 9.9% | 0.26 / 2.3% | 0.35 / 3.2% |
| 50 | 0.48 / 9.8% | 0.18 / 1.4% | 0.31 / 2.8% |

Each sensitivity value is the total per-side cost in bps (commission plus slippage) applied to every traded notional, including the final exit; all other settings are unchanged.

**Risk sizing**

| Strategy | Avg exposure | Realised vol | Target | 63-session windows above target |
| :--- | ---: | ---: | :--- | ---: |
| Buy & hold | 100.0% | 27.3% | none | 100.0% |
| Vol target · historical vol | 46.4% | 11.2% | 10% | 81.7% |
| Vol target · ML forecast | 43.2% | 10.9% | 10% | 55.8% |

**Calendar-year net returns**

| Year | Buy & hold | Vol target · historical vol | Vol target · ML forecast |
| :--- | ---: | ---: | ---: |
| 2020 | 2.3% | -2.9% | 0.2% |
| 2021 | 48.7% | 17.8% | 19.6% |
| 2022 | 46.7% | 12.6% | 13.7% |
| 2023 | 32.8% | 14.0% | 12.2% |
| 2024 | -6.3% | -3.1% | -2.6% |
| 2025 | -35.1% | -15.9% | -16.5% |

Calendar-year returns of the net equity curves. The first year (2020) is measured from the backtest start and the last year (2025) to the last session, so both may be partial years.

**Interpretation.** Volatility targeting is a risk-sizing experiment, not a directional forecast. Lower average exposure mechanically reduces volatility and drawdowns; differences versus buy-and-hold do not by themselves demonstrate forecasting skill. Compare realised volatility with the target and with the historical-volatility rule on the same dates. These are simulated results, not trading recommendations.

**How sensitive were results to costs?**

Simulated backtest 2020-01-07 to 2025-12-31 with an illustrative default cost of 5.0 bps per side (commission 1.0 + slippage 4.0 bps). These costs are assumptions, not measured costs.

- 0 bps per side — Sharpe: buy-and-hold 0.49, volatility targeting with historical volatility 0.33, volatility targeting with the ML forecast 0.38; CAGR (same order): 10.0%, 3.1%, 3.7%.
- 5 bps per side — Sharpe: buy-and-hold 0.48, volatility targeting with historical volatility 0.31, volatility targeting with the ML forecast 0.38; CAGR (same order): 10.0%, 2.9%, 3.6%.
- 10 bps per side — Sharpe: buy-and-hold 0.48, volatility targeting with historical volatility 0.30, volatility targeting with the ML forecast 0.37; CAGR (same order): 10.0%, 2.8%, 3.5%.
- 25 bps per side — Sharpe: buy-and-hold 0.48, volatility targeting with historical volatility 0.26, volatility targeting with the ML forecast 0.35; CAGR (same order): 9.9%, 2.3%, 3.2%.
- 50 bps per side — Sharpe: buy-and-hold 0.48, volatility targeting with historical volatility 0.18, volatility targeting with the ML forecast 0.31; CAGR (same order): 9.8%, 1.4%, 2.8%.

The Sharpe-ratio ranking does not change across the tested cost levels (0 to 50 bps): buy-and-hold > volatility targeting with the ML forecast > volatility targeting with historical volatility.
Sharpe from 0 to 50 bps: buy-and-hold 0.49 → 0.48; volatility targeting with historical volatility 0.33 → 0.18; volatility targeting with the ML forecast 0.38 → 0.31.

Gross (zero-cost) versus net results at the default cost:
- buy-and-hold: Sharpe gross 0.49 vs net 0.48; CAGR gross 10.0% vs net 10.0%; 2 trades (including the final exit), annual turnover 0.32x, total costs 140.28 in simulated price units.
- volatility targeting with historical volatility: Sharpe gross 0.33 vs net 0.31; CAGR gross 3.1% vs net 2.9%; 217 trades (including the final exit), annual turnover 3.22x, total costs 1,243.27 in simulated price units.
- volatility targeting with the ML forecast: Sharpe gross 0.38 vs net 0.38; CAGR gross 3.7% vs net 3.6%; 144 trades (including the final exit), annual turnover 1.62x, total costs 651.38 in simulated price units.

## 10. Warnings

**Regime model**
- Regimes: State identities may not be comparable across some refits: at 14 of 31 fits (training ending 2019-05-20, 2020-02-07, 2020-05-06, 2020-08-03, 2021-01-26, 2021-04-23, 2022-10-05, 2023-06-27 and 6 more) a state's mean moved more than 1.50 training standard deviations from the matched state of the previous fit (largest move 4.19; Euclidean distance over the 5 standardised features). A state id before and after these dates may not describe comparable conditions; see the refit table.
- Regimes: Descriptions are recomputed at every refit; those of S1, S2, S3, S4 changed at least once across the 31 fits (see the refit table). Descriptions shown are from the latest fit, so a historical session is described by the latest fit's averages, which may differ from how that state looked when the session was classified.

## 11. Measured findings

Measured on this run's data (not predictions of future performance):

- [SYNTHETIC DEMO DATA] h = 20, holdout 2024-02-26 to 2025-12-03 (n = 463): the ML model's mean QLIKE was 43.7% lower than the historical-volatility baseline (0.2154 vs 0.3825, approximate DM p = 0.035, verdict: better); 26.9% lower than the EWMA baseline (0.2154 vs 0.2946, approximate DM p = 0.058, verdict: no clear difference).
- [SYNTHETIC DEMO DATA] h = 20, development period 2020-01-07 to 2024-01-26 (n = 1,059): the ML model's mean QLIKE was 29.0% lower than the historical-volatility baseline (0.3148 vs 0.4436, approximate DM p = 0.031, verdict: better); 5.0% lower than the EWMA baseline (0.3148 vs 0.3314, approximate DM p = 0.698, verdict: no clear difference).
- [SYNTHETIC DEMO DATA] h = 20: the 80% prediction intervals covered 75.2% of 463 holdout outcomes (2024-02-26 to 2025-12-03); average width 18.4% of annualised volatility.
- [SYNTHETIC DEMO DATA] h = 20: over 2020-01-07 to 2025-12-03 the ML model's QLIKE was worse than the better baseline in 2 of 6 calendar years (2020, 2022); the largest gap was in 2022 (2022-01-03 to 2022-12-30: 0.4993 vs 0.4139, 20.6% higher).
- [SYNTHETIC DEMO DATA] Simulated backtest 2020-01-07 to 2025-12-31, net of illustrative costs: buy-and-hold Sharpe 0.48, CAGR 10.0%, max drawdown -43.8%, average exposure 100.0%; volatility targeting with historical volatility Sharpe 0.31, CAGR 2.9%, max drawdown -22.0%, average exposure 46.4%; volatility targeting with the ML forecast Sharpe 0.38, CAGR 3.6%, max drawdown -21.2%, average exposure 43.2%.
- [SYNTHETIC DEMO DATA] The ML-forecast volatility-targeting rule made 144 trades versus 217 for the historical-volatility rule over 2020-01-07 to 2025-12-31, with total costs of 651.38 in simulated price units versus 1,243.27 in simulated price units.
- [SYNTHETIC DEMO DATA] Over the holdout sub-period of the backtest (from 2024-02-26 to 2025-12-31): buy-and-hold Sharpe -0.76; volatility targeting with historical volatility Sharpe -0.78; volatility targeting with the ML forecast Sharpe -0.86.
- [SYNTHETIC DEMO DATA] Realised volatility of the simulated daily net returns over 2020-01-07 to 2025-12-31 versus the 10% target: buy-and-hold 27.3%; volatility targeting with historical volatility 11.2%; volatility targeting with the ML forecast 10.9%.
- [SYNTHETIC DEMO DATA] Across per-side costs of 0 to 50 bps (2020-01-07 to 2025-12-31) the Sharpe ranking of the three strategies did not change: at 0 bps buy-and-hold 0.49, volatility targeting with historical volatility 0.33, volatility targeting with the ML forecast 0.38; at 50 bps buy-and-hold 0.48, volatility targeting with historical volatility 0.18, volatility targeting with the ML forecast 0.31.
- [SYNTHETIC DEMO DATA] Block permutation importance on the holdout (2024-02-26 to 2025-12-03, n = 463): the largest QLIKE increases came from ewma_vol (+0.2071 QLIKE, 96.2%), rv_60 (+0.0932 QLIKE, 43.3%), rv_5 (+0.0009 QLIKE, 0.4%).
- [SYNTHETIC DEMO DATA] 14 of 31 regime-model fits (2018-11-23 to 2025-12-31) flagged a large move in a matched state's mean (possible change of a state's meaning).

## 12. Hypotheses and future work

The items below are **not** established findings; they are untested explanations or proposals.

- Hypothesis: the ML model may adapt more slowly than the baselines after abrupt changes in volatility (its largest shortfall at h = 20 was in 2022); this is a conjecture to be checked with errors conditioned on volatility shocks, not an established finding.
- Future work: realised holdout coverage at h = 20 was 75.2% against a nominal 80%; adaptive conformal methods that update the interval width online could be evaluated.
- Future work: rerun the identical protocol on market data; results on SYNTHETIC DEMO DATA only demonstrate that the pipeline works.
- Future work: evaluate the same protocol on a fixed universe of tickers to reduce single-stock selection bias, accounting for shared market shocks.
- Future work: test whether intraday realised variance changes the ranking against GJR-GARCH.
- Future work: use point-in-time price data with an explicit corporate-action history.
- Future work: study whether regime-conditional or blended forecasts (ML and EWMA) improve the holdout loss, with any such choice fixed on development data before looking at a new holdout.

## 13. Limitations

- **Single-stock selection bias.** All results concern one simulated series labelled 'SPY'. A ticker picked because it is interesting, or after trying several, gives an optimistic picture (selection bias and multiple testing); nothing here shows that the approach generalises to other securities or periods.
- **Overlapping targets.** Consecutive targets share h − 1 daily returns, so observations are far from independent: at h = 20 the 463 holdout forecasts contain only about 23 non-overlapping 20-session outcomes. p-values are approximate and statistical power is limited.
- **Synthetic data.** This run uses SYNTHETIC DEMO DATA generated by a simulator. The results demonstrate the research pipeline only and say nothing about any real market or security.
- **Free historical data are not point-in-time.** In market-data mode the free provider data can be corrected or revised without notice, and the split/dividend back-adjustment is anchored to the latest session, so the whole history changes when a new dividend or split occurs.
- **Adjusted prices are not execution prices.** Features, targets and backtest fills use split- and dividend-adjusted prices as a total-return approximation; nobody could have traded at those exact historical prices.
- **Backtest versus live trading.** The simulation assumes fills at the next session's open with an illustrative 5.0 bps per side, no market impact, no partial fills, no taxes and no data or execution delays beyond one session. Live results would differ, and past simulated performance does not predict future results.
- **Interval approximation.** The interval quantiles come from a companion model trained before a held-back calibration segment, whose errors only approximate those of the point model trained on all observable labels; time dependence and market shifts can make coverage differ from nominal (h = 20: realised holdout coverage 75.2% vs nominal 80% over 463 forecasts). Coverage is not guaranteed.
- **Regime identity drift.** Gaussian-mixture state ids are carried across refits by matching, but a state's meaning can change: 14 of 31 regime fits flagged a large move in a matched state's mean. Membership probabilities are within-model and often extreme; they are not probabilities of profit or direction.
- **Importance is predictive, not causal.** Permutation importance shows how much the fitted models rely on an input during the holdout; correlated inputs share importance, and it explains no single forecast.

## 14. Reproducibility

**Tested dependency versions (this run)**

| Package | Version |
| :--- | :--- |
| python | 3.14.11 |
| platform | Darwin |
| fastapi | 0.142.1 |
| uvicorn | 0.54.0 |
| starlette | 1.7.0 |
| pydantic | 2.13.5 |
| plotly | 7.1.0 |
| pandas | 3.0.6 |
| numpy | 2.5.3 |
| scikit-learn | 1.9.1 |
| scipy | 1.18.1 |
| pyarrow | 25.0.1 |
| yfinance | 1.7.0 |
| PyYAML | 6.0.3 |
| joblib | 1.6.0 |
| threadpoolctl | 3.7.0 |

Random seeds: model 42, regime 42, importance 42, synthetic_data 7.

**Rerun from the command line**

```
python scripts/run_research.py --ticker SPY --benchmark SPY --start 2016-01-04 --end 2025-12-31 --horizon 20 --model har_ridge --synthetic --seed 7 --no-tune
```

or reproduce the exact configuration (including every non-default setting) from the exported configuration file: `python scripts/run_research.py --config <config JSON from the export bundle>`.

- Configuration hash of this run: `cb5421e32aec6c33` (passing an explicit `--end` date changes the hash when the original configuration had no end date, but not the data).
- Data snapshot SHA-256: `bd0b36bf8c837ffe1af9586e8172c56a2c6d79f93d4cf618927445c91ebfa62b`. Market data are read from the local Parquet cache for the same ticker and date range unless `--refresh` is given; re-downloaded data may differ because the provider revises history, which the snapshot hash would reveal.
- Model fits are deterministic given the configuration, the data and the seeds.

---

> **SYNTHETIC DEMO DATA — simulated prices, not real market data.** Nothing in this report describes a real security or real market prices.
