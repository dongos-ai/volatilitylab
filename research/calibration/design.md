# Does a delayed scale correction improve variance forecasts?

**Follow-up.** The [industry study](../industry/protocol.md) prompted this question. HAR ridge ranked first on volatility MAE but near the bottom on variance QLIKE. The original scores and tests stay fixed. This is a new retrospective design recorded in local Git before computing any calibration results or fitting the earlier period. Archive headers and session counts have been inspected. The record is internal and carries no independent timestamp.

## A forecastable hypothesis

Exponentiating a prediction of log volatility can produce systematic errors in the level of variance. If the level error persists, a scale estimated from **completed** forecasts should reduce future QLIKE for HAR ridge. It might also make typical absolute volatility errors larger.

Hold the [original models, horizon definitions, scoring rule, portfolio universe and data vintage](../industry/protocol.json) fixed. Use value-weighted returns. The [new settings](design.json) define two disjoint eras.

- **Earlier, 1967–1989.** This is the test sample. Use only 1953–1989 data, with enough warm-up for the full delayed feature, refit and calibration history.
- **Recent, 2005–2024.** This is a diagnostic on the original sample. Verify that all scored raw HAR and GJR losses agree with the original study.

Run the original refit loop starting 525 sessions (25 refit periods) before the first scored origin in each era. This preserves the original phase and supplies 504 completed forecasts even at the 20-day horizon. No history carries across eras. Treat each era's last eligible origin separately by horizon.

## Exact rule

For each industry, horizon and model, let `r[s]` be realised variance over `s+1,...,s+h` divided by the **raw** variance forecast at s. Use the original numerical floor of 1e-12 on both variances. At the close of t multiply the new raw variance forecast by the arithmetic mean of the latest 504 ratios with `s+h <= t`. Never feed corrected forecasts back into the ratio. A different multiplier is computed for each industry. Use the square root for volatility MAE.

Only two tests form the new family. Compare **raw HAR loss minus corrected HAR loss** at 5 and 20 days in the earlier era. Use the original 63-session circular block, 9,999 draws, original seed, two-sided centred tests, pointwise basic intervals and Holm across those two tests at 5%. A positive difference with adjusted p below 0.05 supports improvement at that horizon. Keep industries together by date.

Report both eras and horizons even when correction fails. Show unadjusted scores for the same correction on GJR, shorter windows of 252 and 126 sessions, block lengths 21, 126 and 252, volatility MAE, every industry and omission of each year. These diagnostics cannot replace the two fixed tests. Do not claim a live or independent-market validation. Both eras are US reconstructions.

## A separate accounting identity

For any positive constant multiplier c, mean QLIKE after scaling minus original mean QLIKE equals `mean(r) (1/c - 1) + log(c)`. The best single multiplier in hindsight is `c* = mean(r)`. The corresponding reduction is `c* - 1 - log(c*)`. Average this identity across industries to split the raw HAR minus GJR gap into a difference of removable constant scale errors and the residual gap after both ex-post corrections. This is an accounting exercise with future information. It is neither a feasible forecast nor an upper bound on time-varying rules.

Require hand-checked date boundaries, equality to a streaming implementation, invariance to changes in unavailable outcomes, direct verification of the constant-scale identity, and replay from pooled daily scores. Publish aggregate diagnostics and date-level cross-industry mean losses only.
