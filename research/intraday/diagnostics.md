# Supplementary diagnostics

These specifications were recorded after the first live issue and before comparing historical losses. They do not expand the primary family in [the design](protocol.md).

- Index cohorts by target start date. Require the entire outcome window inside that cohort, including at the change of year into 2026. Use complete UTC days across instruments, hours, forecasts, distribution estimates and both horizons for the balanced forecast comparison. Leave unusable dates in the calendar with zero weight. For economic results, only missing opens and missing signals affect fills.
- Label a market-hour as high volatility when its trailing 24-hour log mean variance exceeds the 75th percentile of the preceding 720 such observations, with at least 480 valid. Keep the remaining observations separate. This split is known at forecast time.
- Weekly fits use all eligible matured labels in 180 days. As a stress test, freeze training an extra 168 hours early and refit from a 180-day window ending then. This separates training outcomes from the last week of inputs. Compare on common observations, without choosing a gap by performance.
- Test the alternate five-minute proxy on the same forecasts. Report all six offsets for six-hour targets and annual omissions. Inspect the path by week and market. Report if the sign of the incremental effect depends on one date, one market, or the period choice. A rotating response within the same hour probes alignment but is not an independent information source.
- For a falsification check, simulate matching histories and assign variance outcomes either with or without a known negative interaction between aligned pressure and reversal. Keep control features and outcome noise paired across conditions. Check recovery of the direction and contrast and report failures. This is a code and identification check on controlled inputs, not an estimate of power on real markets.
- Score seven forecast quantiles in annualised volatility percentage points. The equally weighted mean pinball loss gives each quantile the same weight. Also show central 50%, 80% and 90% coverage and width, conditional coverage, and per-quantile hit frequencies. Require the same maturity rule for the rolling unconditional comparator. No claim of exact conditional coverage follows.

## Simulation audit added after scoring

The fixed-design simulation pairs covariates and a moving average of independent Gamma draws across the null and injected-signal conditions. Each seed fits on 4,320 rows and scores 1,440 rows. The synthetic design originally split adjacent rows. A six-hour average at row i uses innovations i through i + 5, so the last training outcome shares some innovations with the first five test outcomes. This overlap concerns only the synthetic demonstration. The market study separately enforces label maturity at every refit.

Run `python scripts/run_intraday.py simulate` to reproduce both the original check and a sensitivity using only disjoint training and test innovations. For horizon h, discard the first h − 1 test outcomes after fitting. The seeds, training samples and coefficients stay fixed. The [per-seed output](evidence/controls.json) retains the original fields and adds `null_purged_gain` and `signal_purged_gain`. A win means the model containing the interaction scores lower QLIKE on average.

| Test | Rows per seed | Null wins | Injected wins | Mean gain, null | Mean gain, injected |
| --- | ---: | ---: | ---: | ---: | ---: |
| One hour | 1,440 | 16/32 | 32/32 | −0.00003105 | +0.00938514 |
| Six hours, original | 1,440 | 15/32 | 32/32 | −0.00000976 | +0.00967553 |
| Six hours, disjoint innovations | 1,435 | 13/32 | 32/32 | −0.00001035 | +0.00967471 |

Two null comparisons change sign. The planted coefficient of −3 is deliberately large. Recovering it in a controlled design says little about detectability of a small effect on market data.
