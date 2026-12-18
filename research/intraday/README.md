# Does a fast reversal predict calmer trading?

A sudden move into a thin order book can reverse within minutes. If that reversal reveals temporary pressure, does it improve the next volatility forecast? We compared a model that pairs each shock with its own five-minute unwind against one that already sees pressure, reversal, activity and shock size separately.

**The additional term did not establish a reliable improvement.** The most informative result was the failure of two models in the same week. A handful of overlapping labels changed a coefficient enough to make both models understate subsequent risk. A comparison of their average losses had disguised this as a large gain.

[Interactive study](https://dongos-ai.github.io/volatilitylab/) · [Paper](../../docs/intraday-study.pdf) · [Offline ZIP](https://github.com/dongos-ai/volatilitylab/raw/refs/heads/main/docs/VolatilityLab-Intraday.zip)

[Original design](protocol.md) · [Daily scores](evidence/daily.csv.gz) · [Numerical results](evidence/summary.json) · [Reproduce from source](#refit-the-historical-studies) · [Timing trial](pilot.md) · [Verify a forecast](forward-replay.md)

## The four planned comparisons

BTC, ETH, SOL and XRP spot, each against USDT on Binance. A forecast at cutoff T uses only completed inputs before T. The target starts an hour later. All models share the same 1,079 complete UTC days in 2023–25. Each horizon has 103,584 market-hour cases.

Lower QLIKE means a better variance forecast. The gap is benchmark loss minus Reversal loss. The gain divides the gap by the benchmark mean. Positive favours Reversal. Controls isolates the joint term. Jump omits several other predictors as well.

| Horizon | Benchmark | Benchmark loss | Reversal loss | Gain | Gap | 95% interval for gap | Holm p |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 hour | Controls | 0.447932 | 0.447103 | +0.1852% | +0.000830 | [−0.001237, +0.002669] | 1.0000 |
| 1 hour | Jump | 0.446131 | 0.447103 | −0.2179% | −0.000972 | [−0.004087, +0.002144] | 1.0000 |
| 6 hours | Controls | 0.352747 | 0.352812 | −0.0184% | −0.000065 | [−0.000342, +0.000201] | 1.0000 |
| 6 hours | Jump | 0.353715 | 0.352812 | +0.2554% | +0.000903 | [−0.000985, +0.002347] | 1.0000 |

The intervals are pointwise. Each of 9,999 paired bootstrap draws uses blocks of 14 dates, preserving the common calendar, intraday dependence and cross-section. Holm adjusts the four test decisions. An inconclusive result does not imply an effect of exactly zero.

[Why match the dates?](bootstrap.md) At six hours, Controls and Reversal both lose heavily on similar dates. Giving each model a separate resampled calendar would multiply the standard deviation of their mean loss difference by 351.74. The calculation uses integer counts and runs with standard Python.

Only XRP improved over Controls at one hour. Removing 2023 reverses the pooled sign. January–November 2026 supplies another 333 days and 31,968 cases per horizon. Gains against Controls were +0.0081% and −0.0551% at one and six hours respectively. This later sample shares rolling training history with the first. Together the two periods give **271,104 matched cases per model**, with many overlapping outcomes.

## Does the pairing matter?

Part of the original feature can be computed from the hourly averages alone. [Separate the product of the two hourly summaries from the covariance within a shock](pairing.md). Refit both terms. Allowing a separate coefficient on the covariance **raised** mean loss at both horizons in both periods.

At one hour in 2023–25, 42,767 forecasts used the negative coefficient predicted by the hypothesis. They contributed −0.0644 percentage points to the overall gain. The other 60,817 contributed +0.2496 points. The original +0.1852% average therefore came from fits with the opposite sign. These exploratory comparisons reuse the original outcomes.

## Trace the failure

1. **Challenge the original result.** The [simulation, placebo and stability checks](diagnostics.md) distinguish an estimator that can recover a planted effect from a feature that helps in actual data. On [eight additional markets](replication.md), a six-hour gain of 1.32% appeared. Four separate earlier-period decisions remain unresolved because four bars end before they start. The [exploratory rerun](clock-sensitivity.md) leaves those decisions open.
2. **Find the influential observations.** [One AVAX week](influence.md) supplied 98.79% of the eight-market signed gain. Six overlapping labels contributed 76.84% of the sum of training outcomes. The coefficient on weekly variance changed from positive to strongly negative. Removing just those labels lowered Controls loss from 117.052 to 0.259. A matched omission a week earlier left it at 114.605. None of those deletions changes the published forecasts.
3. **Ask when a warning was possible.** The [weekly-to-daily variance gap](warning.md) was outside its training range before the damaging refit. Substituting a simple trailing forecast on warnings cut six-hour loss by 17.11% overall. Removing 12–18 October across all markets turned the gain into a 0.22% deterioration.
4. **Check what the clock measured.** [A trade-level replay](sampling.md) found that less than 1% of minute offsets gave a larger variance reading in the shock hour than the usual UTC grid. [A second exchange](venue.md) also showed severe errors on a five-minute clock. Changing to fifteen minutes reversed which exchange looked worse. These measurements share a single event.
5. **Try a repair and specify how it can fail.** On [six more markets](constraint.md) before the shock, requiring a nonnegative weekly slope improved Controls on all six but lost to HAR on every one. That fails the stated success rule. [Twelve further pairs](universe.md) selected by prior volume include two series that stop early. Conditioning on endpoint availability changes the weights on dates, even when no scored date disappears.

## What the other evidence can support

| Question | Evidence and limit |
| --- | --- |
| What can a false alarm cost? | A [one-sided limit](reserve.md) bounds the running excess QLIKE per market, even with missing outcomes. Excluding the shock week leaves a gain of 0.0102%. The planned 2022 comparison stopped on invalid timestamps. |
| Do independent records agree? | [Reconcile trades, minutes and hours](quality.md). Deleting 23 disputed market-hours changed 1,690 point forecasts and 85,097 model quantiles on the primary calendar. All four adjusted p-values remained 1. |
| Does pressure measure liquidity? | [Absolute depth](tape.md) had little association. [Opposing depth relative to the other side](depth.md) was lower just before stronger pressure events than the timing placebo suggested. These two studies read 229,694,185 trade and best-quote messages from Binance and Kraken. Shared events and a limited date sample prevent a causal conclusion. |
| Which point forecast belongs in a report? | [Score one BTC forecast with standard Python](point-loss.md). In all 24 historical comparisons, the median reduced absolute volatility error. Using that median squared for variance raised mean QLIKE, despite winning more than half the time. |
| Are the ranges useful? | Seven empirical quantiles use matured errors only. [A matched-history check](intervals.md) finds little change in unconditional coverage. The simpler HAR had lower 80% interval scores in 2023–25. |
| Can a forecast guide exposure? | Four [hypothetical risk accounts](economics.md) averaged +87.02% gross over 2023–25 and −4.29% at five basis points per one-way trade. The 2026 check lost money before costs. [Quote sizes](quotes.md) limit even the amount visible at the best price. No fill or profitability claim. |
| What was quick? | [C++17 kernels](native.md) accelerate minute features and exact rolling quantiles. Timing samples, workload, host and compiler flags are public. The [full checked study](native.md#the-whole-study) took 6.97% less time on the same machine. A [paired run](native.md#do-the-forecasts-themselves-agree) compares each forecast and quantile. |
| Was anything recorded before its outcome? | All [six scheduled issues](pilot-results.md) appeared on GitHub before their targets. The 48 outcomes were appended later. The overlapping windows cover 19 distinct hours. [A second solver](forward-replay.md) reconstructs the published forecasts and all seven quantiles. A single day tests publication and replay. It cannot validate a forecasting advantage. |
| Would six fixed starts capture a full day? | [Shift the six hours on historical dates](schedule.md). At one hour in 2023–25, moving the start times an hour later reversed the model ranking. A 12-day cycle can balance the hours, but some schedules give large errors even on the same history. |
| What was independently recomputed? | [A second implementation](independent-audit.md) reads the original archives, reconstructs eligibility, solves the regression by profiling the intercept and checks the final inference. This is an internal computational replication. Outside replication remains open. |

## Verify the published evidence offline

From the repository root with Python 3.14, use an environment containing only the two numerical dependencies and their transitive requirements.

```sh
python -m pip install -c requirements-lock.txt numpy pandas
python -I scripts/verify_intraday.py
```

The nineteen checks verify the archived study, source fingerprints, daily scores, inference, accounting constraints, timing rules and forecast chain. They do not download market data, rerun a hardware benchmark or establish a server timestamp. Add `--verbose` for individual results or `--online` to retrieve and compare the public GitHub records. A network failure, changed public file or unavailable workflow record prevents online verification. The release check requires a complete ledger. The optional `--interim` flag is for historical checkpoints during collection.

A full Git clone also supports [offline signature verification](forward-replay.md#verify-the-signed-forecast-times-offline). GitHub signed the schedule and all six forecast trees before the corresponding targets. The signatures and workflow records both rely on GitHub’s clock.

## Refit the historical studies

Use a fresh environment with the full lock file. The [reproduction command](../../scripts/reproduce_intraday.py) first checks every required file. Only that step accepts download permission. The remaining checks run in separate Python processes, share one new panel and stop at the first discrepancy.

```sh
python -m pip install -r requirements-lock.txt
python -I scripts/reproduce_intraday.py --download
```

The base run checks about 448 MB of compressed Binance minutes, fits the six forecasts and seven quantiles, reconstructs the simulated accounts, compares the public aggregates, refits with the second solver and audits the intervals and both point forecasts. The full historical sequence uses 2,901 files, about 6.18 GB of cached inputs. Allow additional room for private panels. The commands below show the plan, run it with explicit download permission, then replay the populated cache without network access.

```sh
python -I scripts/reproduce_intraday.py --extensions --download --plan
python -I scripts/reproduce_intraday.py --extensions --download
python -I scripts/reproduce_intraday.py --extensions
```

To inspect a cache before fitting, run `python -I scripts/cache_intraday.py --cache data_cache --extensions`. Drop `--extensions` for the 236-file base study. The command reports missing files and rejects wrong digests before allowing a download. Add `--download` only to fetch absent files. It checks the daily universe ranking before retrieving the selected minute histories. It closes and hashes temporary files before publishing them with a hard link. Use a local filesystem that supports hard links.

For Windows use this entry point or `scripts/reproduce_intraday.py` for acquisition. Some older individual scripts keep a temporary file open during cleanup, which [can fail on Windows](https://docs.python.org/3/library/tempfile.html#tempfile.NamedTemporaryFile). We kept the source used by the signed pilot byte-for-byte intact.

The [minute archives](minutes.json) and [selected dates](ticks.json) are pinned. The broader market, trade and quote studies specify their own inputs alongside their results. Check the providers’ access terms before downloading. Missing or revised inputs can prevent exact replication. A partial download can be resumed by rerunning the command. A checksum mismatch requires inspecting the affected file. The code never silently replaces the reference.

Use `--cache DIR` for the parent of the study-specific caches, `--out DIR` for private runs, or `--native PATH` after [building the optional C++ library](native.md). Default local paths are `data_cache/` and `artifacts/intraday/`. Leave raw prices, trade and quote files, panels and live caches outside the public tree. No command in the historical run issues a prospective forecast.

## Source map

| Start here | What to look for |
| --- | --- |
| [Study settings](design.json) and [hypothesis](https://github.com/dongos-ai/volatilitylab/commit/404724229d0e9836625a56c956f8b333f4fedad0) | Fixed variables, training window, label embargo, placebo, block size and decision family |
| [Minute features](../../src/intraday/features.py) and [weekly estimation](../../src/intraday/walk.py) | Exclusive cutoffs, explicit gaps, label maturity and seven rolling quantiles |
| [Log-link model](../../src/models/variance.py) and [independent solver](../../scripts/audit_intraday.py) | Damped Newton steps, coefficient scaling, unpenalised intercept and profiled Hessian |
| [Paired evaluation](../../src/intraday/evaluate.py) and [public audit](../../src/intraday/verify.py) | Balanced samples, circular resampling, confidence intervals and sensitivity |
| [Forward issuer](../../src/intraday/live.py), [record format](../../src/intraday/record.py) and [receipt verification](../../scripts/check_pilot.py) | Forecast fingerprints, append-only events and external timestamps |
| [Explorer](../../web/src/views/intraday/) and [paper build](../../scripts/paper/README.md) | Portable study, downloadable comparisons and figure reconstruction |

The [earlier industry panel](../industry/README.md) and [calibration experiment](../calibration/README.md) concern US portfolio returns on a different trading calendar.
