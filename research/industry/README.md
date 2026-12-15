# What did the other nine industries add?

[Report](../../docs/industry-study.pdf) · [Interactive file](../../docs/industry-study.html) · [Protocol](protocol.md) · [Machine-readable settings](protocol.json) · [Daily losses](evidence/daily-loss.csv.gz) · [Scale follow-up](../calibration/README.md)

**Very little at five days, and a small loss at twenty.** The contribution of other industries is hard to distinguish from sampling noise. A model using only its own industry's past returns, GJR-GARCH, had the lowest variance loss in each of four panels. A different model won on volatility MAE. That disagreement led to a [second experiment on an earlier period](../calibration/README.md).

## The experiment

A market-wide shock could be easier to see in several industries than in one. But each industry already responds to market news. Does the rest of the cross-section add useful information *after* accounting for the industry's own recent volatility and signed shocks?

Research on [intraday commonality](https://academic.oup.com/jfec/article/22/2/492/7081291) and [volatility spillovers](https://www.sciencedirect.com/science/article/pii/S0169207024000967) motivates the question. This test deliberately limits the extra information to a cheap daily basket. It cannot adjudicate richer networks, different sampling frequencies or causality.

The [original local design commit](https://github.com/dongos-ai/volatilitylab/commit/c959c69236db54d4a4cd6e60f648144d988e8074) fixed the information sets, evaluation period and four-test family before fitting. This is an internal record of a retrospective study. There was no independent preregistration. The phase counts, annual omissions and block-length checks were planned. The concentration calculation below and the latent-state diagnostic were developed after inspecting results.

### One forecast in detail

The inputs come from the [December 2024 archive](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library_202412_archive.html) of the Kenneth R. French Data Library. The [ten industry portfolios](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_10_ind_port.html) provide two parallel sets of daily simple returns. The value/equal choice changes stock weights **within** each industry. Each industry gets equal weight in the final score.

| Forecast at the close of 3 January 2005 | Five sessions | Twenty sessions |
|---|---|---|
| First training origin | 23 Dec 1994 | 2 Dec 1994 |
| Last training origin | 27 Dec 2004 | 3 Dec 2004 |
| Its outcome becomes observable | 3 Jan 2005 | 3 Jan 2005 |
| New forecast becomes scorable | 10 Jan 2005 | 1 Feb 2005 |
| Final forecast origin | 23 Dec 2024 | 2 Dec 2024 |
| Scored dates per industry | 5,028 | 5,013 |

For each industry, average the other nine **simple** returns first. Apply `log1p` to that basket and separately to the industry's own return. The peers never include the target. For log returns $r$, the target variance at close $t$ is

$$
v_{t,h} = \frac{252}{h} \sum_{j=1}^{h} r_{t+j}^{2}.
$$

This is a daily squared-return proxy. It includes drift and noise. The [proxy comparison conditions studied by Patton](https://public.econ.duke.edu/~ap172/Patton_vol_proxies_JoE_2011.pdf) matter when translating a ranking into claims about latent volatility. The results here refer to this particular observable target. No intraday path is reconstructed.

At each refit close $T$, the supervised fit uses the latest 2,520 labels with origin at or before $T-h$. Learned transforms are recomputed inside that window. Parameters stay fixed for 21 sessions while inputs update each day. GJR uses 2,520 returns through $T$ and filters each subsequent close. No model is tuned on these outcomes. Across 8,817 source sessions, the two weighting schemes give 200,820 scored industry rows and 1,807,380 individual forecasts. Many use the same returns.

## Nine forecasts on identical dates

Lower is better. QLIKE scores variance and MAE scores annualised volatility in percentage points. The MAE columns here use the primary value-weighted portfolios. Both metrics and the ratio of average realised to average predicted variance are in [the complete summary](evidence/summary.json).

| Model | Value QLIKE 5 | Value QLIKE 20 | Equal QLIKE 5 | Equal QLIKE 20 | MAE 5 | MAE 20 |
|---|---:|---:|---:|---:|---:|---:|
| Trailing 20-day RMS | 0.43951 | 0.39371 | 0.38363 | 0.33715 | 6.281 | 5.563 |
| EWMA | 0.39522 | 0.34652 | 0.34765 | 0.30203 | 6.131 | 5.257 |
| HAR ridge | 0.46434 | 0.35688 | 0.42053 | 0.33412 | **5.741** | **4.858** |
| GJR-GARCH | **0.35574** | **0.28239** | **0.32399** | **0.26585** | 5.916 | 5.095 |
| Symmetric | 0.38145 | 0.31273 | 0.34170 | 0.28811 | 6.156 | 5.339 |
| Own | 0.36950 | 0.30944 | 0.33279 | 0.28746 | 6.019 | 5.271 |
| Peers | 0.36699 | 0.31238 | 0.33291 | 0.29881 | 5.972 | 5.300 |
| Peers delayed one day | 0.36499 | 0.31221 | 0.33089 | 0.29723 | 5.941 | 5.283 |
| Peers delayed 252 days | 0.37154 | 0.31380 | 0.33678 | 0.30277 | 6.036 | 5.355 |

**Baseline dynamics.** EWMA starts with the first 20 squared returns and retains 94% of yesterday's estimate. The [HAR-style](https://doi.org/10.1093/jjfinec/nbp001) ridge fits log volatility to logged 5-, 20- and 60-day RMS and EWMA volatility. Its penalty is 10 on the sum of squared errors. This daily-return specification differs from the intraday realised-volatility literature.

**Asymmetry.** The [GJR model](https://doi.org/10.1111/j.1540-6261.1993.tb05128.x) reacts differently to negative and positive returns. The [implementation](../../src/models/gjr.py) fits a zero-mean Gaussian quasi-likelihood twice from fixed starting points, using a reverse recursion for the gradient. It keeps the better converged feasible fit. Positive intercept, nonnegative dynamics and $\rho=\alpha+\gamma/2+\beta\leq0.999$ enforce the chosen stationary specification under symmetric innovations. The filter starts at the first 63 observations' mean square within each training window with a small lower bound. Multi-day expectations assume symmetric innovations and average projected variances before taking a square root. The optimisation can converge locally.

**Same estimator, different information.** Symmetric uses the four HAR predictors. Own adds the share of 20-day squared returns from negative days and the current signed return divided by daily 20-day RMS. Peers appends the same six predictors from the held-out industry's peer basket. Delay controls shift the entire peer history for fitting and scoring. Lagged predictors can still contain signal. One-day delay slightly improved both sample means, so these data give little support to the importance of seeing peer returns immediately.

For observed variance $v$ and forecast $q$, define $L(v,q)=v/q-1-\log(v/q)$ after flooring each variance at $10^{-12}$. Unlike a squared error on log volatility, its conditional optimum is the conditional mean of the variance target. With $q=\exp(a+z^\top b)$ the [variance estimator](../../src/models/variance.py) minimises

$$
\frac{1}{n} \sum_i \left(a + z_i^\top b + v_i e^{-a-z_i^\top b}\right) + \frac{0.01}{2} \lVert b \rVert_2^2 .
$$

A damped Newton step uses the exact Hessian. The free intercept implies that the mean fitted variance ratio $v_i/q_i$ on the training set should be one. The slope penalty makes the solution unique even when columns are correlated. The audit checks all slope gradients too. These conditions apply in sample. Future calibration can drift.

## Evidence for the four planned comparisons

Compute the loss separately for each forecast. Within each date average **comparator loss minus Peers loss** across the ten industries, then average those differences across dates. A positive difference $D$ favours Peers. The gain is $100D$ divided by the comparator's mean loss. Intervals use QLIKE units, so they refer to $D$ itself.

| Horizon | Comparator | D | Gain | Pointwise 95% interval | Raw p | Holm p |
|---|---|---:|---:|---:|---:|---:|
| 5 | Own | +0.00251 | +0.68% | [−0.00260, +0.00741] | 0.3198 | 0.7170 |
| 5 | GJR | −0.01125 | −3.16% | [−0.02767, +0.01079] | 0.2390 | 0.7170 |
| 20 | Own | −0.00294 | −0.95% | [−0.00965, +0.00305] | 0.3520 | 0.7170 |
| 20 | GJR | −0.02999 | −10.62% | [−0.05322, +0.00393] | 0.0385 | 0.1540 |

The twenty-day GJR comparison illustrates why the design matters. Its unadjusted p-value was 0.0385. The smallest of four p-values must clear 0.0125 in the [Holm step-down procedure](https://www.ime.usp.br/~abe/lista/pdf4R8xPVzCnX.pdf). None did. That leaves uncertainty about both gains and losses. Failing to reject a zero difference cannot establish equivalence.

### Dependence, asymmetry and sensitivity

Today and tomorrow share 19 out of 20 future returns at the longer horizon. Industries also face common shocks. The [paired implementation](../../src/evaluation/paired.py) resamples whole dates using [circular blocks](https://statistics.stanford.edu/technical-reports/circular-block-resampling-procedure-stationary-data) of 63 sessions. For each of 9,999 draws it samples starts uniformly with replacement, wraps around the end and truncates to the original length. Within a panel the same draw applies to both contrasts. The random seed is 94107.

For resampled differences $D_b^\star$, define centred errors $e_b=D_b^\star-D$. Count each draw whose absolute error is at least as large as the observed absolute difference. The two-sided p-value includes a plus-one correction.

$$
p = \frac{1 + \sum_{b=1}^{9999}\mathbf{1}(|e_b| \geq |D|)}{10000}.
$$

The basic interval subtracts the 97.5th and 2.5th percentiles of $e_b$ from $D$. Its two tails have equal probability. The absolute-error test uses a symmetric distance threshold. In a skewed sample the interval may include zero even when the unadjusted p-value falls below 0.05. The intervals are pointwise. Decisions use adjusted p-values.

| Value-weighted comparison | Positive industries | Positive years | Positive non-overlapping starts | Range of D after omitting a year |
|---|---:|---:|---:|---:|
| 5 vs Own | 6/10 | 12/20 | 4/5 | [+0.00194, +0.00317] |
| 5 vs GJR | 0/10 | 7/20 | 0/5 | [−0.01397, −0.00682] |
| 20 vs Own | 3/10 | 8/20 | 6/20 | [−0.00408, −0.00215] |
| 20 vs GJR | 0/10 | 4/20 | 0/20 | [−0.03550, −0.01626] |

- **Sensitivity to block length.** Against GJR at 20 days the raw p-value was 0.0269, 0.0385, 0.0476 and 0.0502 with 21, 63, 126 and 252 sessions. Picking a block after seeing these values would change the apparent strength of evidence.
- **Concentration.** After scoring, the worst 63-session run for that comparison was 11 February–11 May 2020. Its cumulative loss difference was −72.70 out of −150.36 for the full period, or 48.35% of the net gap. Omitting one year at a time, including 2020, still left the estimate negative. Omission removes forecasts originating or maturing that year. Subsequent fits keep their full historical inputs.
- **Changing portfolio weights.** Relative to Own, the equal-weighted Peers gains were −0.04% and −3.95%. At twenty days the raw p-value was 0.0157. This is exploratory. The same companies contribute to both sets of returns.
- **Limits.** The ten industry results, the annual scores and the different starting offsets are related. Their counts are diagnostics. Block inference assumes enough temporal stability that the observed sequence represents relevant future variation. Historical reconstruction and timestamp uncertainty preclude any claim of executable signals at the close.

## Can the model detect a planted signal?

The [simulation](../../src/industry/simulation.py) creates 32 pairs of 2,000-session paths. Within each pair the target is exactly the same. Only the peers change. A common standard normal shock $u_t$ drives tomorrow's latent log variance through $s_{t+1}=0.88s_t-0.55u_t$ with $s_0=0$. The target log return is $0.01e^{s_t/2}$ times independent Gaussian noise. Each of four informative peers observes $0.01(u_t+0.4z_{i,t})$. The null peers instead share an independent common shock. The idiosyncratic noise is paired. The first scored origin has zero-based index 1,100 and each fit gets 756 labels.

| Signal to the peers | 5-day D vs Own | Positive trials | 20-day D vs Own | Positive trials |
|---|---:|---:|---:|---:|
| Driving innovation plus noise | +0.12393 | 32/32 | −0.00890 | 10/32 |
| Unrelated innovation plus noise | −0.03956 | 3/32 | −0.05015 | 6/32 |

These [paired paths](controls.json) show both a working short-horizon signal and a failure at twenty days. Extra regressors can cost more estimation precision than the information is worth. The null comparison measures finite-sample forecast degradation. It does not estimate a test's false-positive rate.

A separate analytical diagnostic assumes the current latent state is known. Integrating Gaussian shocks with the lognormal mean formula gives two conditional variance forecasts, with and without the exact current shock. The average expected loss reduction from observing it falls from 0.08982 at five days to 0.01974 at twenty. The fitted models see neither latent state nor exact shock, so this comparison is a different information experiment. It supplies no bound on their loss difference. A [quadrature test](../../tests/test_industry_simulation.py) integrates the first shock back out.

## Replicate and audit

Run commands from the repository root. The [quick replay](../../README.md#reproduce-results) works with only NumPy and pandas. It verifies the public checksums, calendar and industry-by-year QLIKE margins, then recomputes the date-level paths, confidence intervals and tests. Aggregate loss vectors cannot reconstruct price histories, independently recover MAE or prove that raw inputs were available at a particular time. Full replication covers those numerical checks that require private rows.

```bash
python -m pip install -r requirements-lock.txt
python scripts/run_industry.py simulate --jobs 2 --check
python scripts/run_industry.py run --download --jobs 4 --check
```

The [source reader](../../src/industry/source.py) requires the [December 2024 daily ZIP](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp_202412/10_Industry_Portfolios_daily_CSV.zip). The exact SHA-256 is `e2c3cb591feb794a2d22930dab5f487ea5f5c51ede7dd7a5703ada022ae8b36a`. It refuses a changed archive or incomplete panel. The default cache is `data_cache/industry-202412.zip`. Use `--archive PATH` for an existing local copy. The data provider maintains the source and its terms.

Every fit creates a fresh directory with `forecasts.parquet`, `refits.parquet`, `manifest.json` and a `public/` subdirectory. The first three stay local. The manifest records code, dependency versions, input digests and file hashes. Each of the 9,580 industry, horizon and weighting refit records contains training boundaries, forecast boundaries, filtered GJR state, coefficients, iteration counts and gradient norms. GJR can reuse a single fit across horizons. In a log-link coefficient vector the order is the four logged scales, downside share and signed shock, followed by the peer equivalents when present. Symmetric uses only the first four.

Run the following with the directory printed by the full run in place of `RUN_DIR`.

```bash
python scripts/run_industry.py audit RUN_DIR
python scripts/check_inference.py --benchmark 15
```

The [row audit](../../src/industry/audit.py) checks forecast keys, maturities and targets, replays the historical and exponential averages and advances GJR one scalar step at a time. The [regression audit](../../src/industry/regression_audit.py) rebuilds the windows, solves ridge by normal equations, checks the log-link objective's first-order conditions to $10^{-8}$ and reproduces every forecast from training-window transforms. The [tests](../../tests/test_industry_audit.py) also alter fitted coefficients and forecasts together. A correct implementation of one stage cannot compensate for a broken one downstream.

**Can a wrong model pass a replay?** Replacing every GJR forecast with an arbitrary constant and setting the coefficients to match it can pass a recursion check. The [fit audit](../../src/industry/gjr_audit.py) therefore differentiates the training likelihood forward through time, independently of the optimiser's reverse pass. It requires the same coefficients at both horizons for a given refit. It also checks nonnegative parameters and the persistence cap.

At a constrained minimum the gradient may be nonzero. The diagnostic scales each score component by the root mean square of its log-variance derivative and finds the closest combination of active constraint gradients with nonnegative multipliers. It flags a residual norm above 0.001, treating bounds within 1e-8 in unit-RMS coordinates as active. The threshold screens for material stationarity errors and allows numerical noise. Passing is a local check. It cannot establish global optimality. [Tests](../../tests/test_gjr_audit.py) compare the forward score with finite differences and exercise both sides of a binding constraint.

The published checksums identify exact bytes. For cross-platform refits `--check` allows $10^{-5}$ absolute error on aggregate scores and interval statistics, up to two changed bootstrap tail counts and the corresponding Holm tolerance. It requires the same decisions. The follow-up inherits the estimators and source vintage, with its own periods and test family. A change to the input digest requires a new study.

### Cost of resampling

The direct checker gathers every sampled date in batches of 64. The production kernel makes a cumulative sum over the series plus its wraparound, subtracts two entries per sampled block and processes at most 128 draws at once. With $n$ dates, $B$ draws and block length $b$, the work per column falls from $O(Bn)$ to $O(n+B\lceil n/b\rceil)$.

One local measurement on macOS arm64 with Python 3.14.11 and NumPy 2.5.3 used the two value-weighted 20-day loss differences, 5,013 dates, block 63 and 9,999 draws. The [benchmark](../../scripts/check_inference.py) warms both functions, checks every draw, alternates order over 15 repetitions and traces allocations separately.

| Implementation | Median | Interquartile range | Peak traced allocation |
|---|---:|---:|---:|
| Explicit sampled dates | 159.15 ms | 158.59–159.81 ms | 7.58 MiB |
| Prefix sums | 4.04 ms | 4.02–4.05 ms | 0.61 MiB |

The ratio of medians was 39.38× and the maximum absolute difference was $3.05\times10^{-16}$. This measures the resampling kernel only. Traced allocations exclude some native memory and do not represent process RSS. Machine, libraries and load affect timings.
