# Do other industries help forecast volatility?

This is a retrospective experiment. The [design](protocol.json) was fixed in local Git after checking archive availability, headers and dates, before computing performance. This is an internal record, not an independent preregistration. Report all comparisons, even if the answer is no. Any subsequent design change or analysis prompted by the results belongs in the research notes.

## Hypotheses and scope

1. Common shocks could give a cleaner measure of risk than one industry's own noisy returns. Test whether adding a basket of the **other nine** industries reduces forward variance loss relative to the same estimator with only own information.
2. Additional information might help a weak model without beating a strong univariate model. Compare the augmented forecast with asymmetric GJR-GARCH as a separate test.

The family consists of those two comparisons at 5 and 20 sessions on **value-weighted** portfolios. Use two-sided tests and Holm correction across the four comparisons at 5%. A lower sample loss alone is insufficient. Repeat the full exercise with equal-weighted portfolios as a sensitivity check. Many of the same firms occur in both versions, so this is no independent replication.

## Data and timing

Use both daily total-return tables from the [December 2024 archive](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library_202412_archive.html) of the Kenneth R. French Data Library. Keep [all ten industries](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_10_ind_port.html) from 1990 through 2024. Reject missing data, repeated dates, a changed archive digest or an incomplete panel. Do not substitute adjusted OHLCV data or fabricate intraday inputs.

Work in log returns. Compute a target-specific peer basket by averaging the nine other **simple** returns each day, then taking log(1 + return). Use only data through close t. The target is 252 times the mean squared log return over t+1 through t+h. Score every eligible origin from the first session of 2005 through the last one with a complete outcome by the end of 2024. Keep the full end of each horizon's sample.

Refit separately for each industry every 21 sessions starting at the first test origin T. Use the most recent 2,520 labelled rows with origin ≤ T−h for supervised models. A realised label may enter a later fit as soon as it matures. GJR uses the most recent 2,520 daily returns through T, then filters forward daily between refits. No tuning, performance-based exclusions or switches between estimators. Both return tables are historical reconstructions. Same-day availability of these research portfolios in real time is unverified.

## Nine forecasts

- Historical RMS over 20 sessions and EWMA with decay 0.94, initialised on 20 returns.
- VolatilityLab's existing log-volatility HAR ridge, penalty 10 on the sum-of-squares scale.
- Zero-mean Gaussian quasi-likelihood GJR-GARCH(1,1) with nonnegative dynamics, stationary persistence and a symmetric innovation assumption for the expected multi-step recursion.
- A log-link variance regression minimising mean QLIKE plus 0.01 times half the squared slope norm. Standardise within each training window and leave the intercept unpenalised. **Symmetric** uses log 5-, 20- and 60-session RMS and log EWMA volatility. **Own** adds the downside fraction of 20-session squared returns and today's signed return scaled by daily 20-session RMS.
- **Peers** adds the same six predictors from the peer basket to Own. **Lag 1** and **Stale** replace today's peer block with its values one and 252 sessions earlier, respectively, for training and prediction. These are information-delay controls. A lagged feature may still contain information.

## Inference and falsification

Score the same dates for every model within a horizon. Report QLIKE on variance, volatility MAE and calibration as mean realised variance divided by mean forecast variance. Primary statistic D is **comparator QLIKE minus Peers QLIKE**, averaged equally across industries within each date and then across dates. Positive D favours Peers. Report percentage loss reductions relative to the comparator for scale.

Resample whole dates in contiguous circular blocks of 63 sessions, using 9,999 draws, with the same indices for each model and industry in a panel. Use a two-sided centred bootstrap test with a plus-one correction and pointwise 95% basic intervals for D. Apply Holm to the four primary p-values only. Vary block length to 21, 126 and 252. Show all industries and years, each non-overlapping start offset, and sensitivity to omission of a year. Do not count ten industries on a single day as ten independent experiments. Block inference still assumes sufficient stability and does not capture future structural breaks.

Verify the design using a future-return perturbation, an exclusion test for peer construction, a hand-calculated target, a scalar recursion for GJR and an independent check of the QLIKE fit. Include simulated examples with known dependence and a null. Predictive association cannot establish that industries cause one another's volatility. Forecast scores do not measure trading returns.
