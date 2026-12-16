# Rebuilding the hourly study independently

[Estimator](../../src/intraday/walk.py) · [Audit script](../../scripts/audit_intraday.py) · [Tests](../../tests/test_intraday_audit.py) · [Protocol](protocol.md) · [Input hashes](minutes.json)

**The raw-data reanalysis reproduced all four primary decisions.** The largest absolute difference in a daily mean QLIKE loss was 2.33 × 10⁻⁹. All 100 block-bootstrap p-values and all four Holm-adjusted values agreed exactly. This checks the implementation on the same markets and dates. It provides no evidence about performance in new markets.

## Three ways to check the result

Run from the checkout root. The commands use Python's isolated mode. The audit imports only the standard library, NumPy and pandas. Reading an optional stored Parquet panel also needs PyArrow. The script makes no network requests.

1. **Check inference offline.** Install NumPy and pandas as pinned in [the lock file](../../requirements-lock.txt). Recompute the headline statistics from the 2,860 calendar rows in [daily.csv.gz](evidence/daily.csv.gz). This stage takes the reported daily scores as inputs.

```sh
python -I scripts/audit_intraday.py
```

2. **Start with the original minutes.** Use the full project environment for the download, or supply a private directory of all 236 ZIPs matching the manifest. The second command needs only NumPy and pandas. It independently decodes each archive, reconstructs the UTC grid, solves all 8,560 regressions, forms empirical quantiles and redoes the inference. No saved model output is used as a predictor.

```sh
python scripts/run_intraday.py download
python -I scripts/audit_intraday.py --cache data_cache/intraday
```

3. **Check an estimator run.** The first command prints the path of a new private run. Set `RUN` to that path. Repeat with `--native artifacts/native/libvolatilitylab.so` added to the first command after [building the C++ engine](native.md).

```sh
python scripts/run_intraday.py run --check
python -I scripts/audit_intraday.py --cache data_cache/intraday --panel "$RUN/panel"
```

The third command sequence retains the independent estimates for inference. It also checks every logged training clock, fitted window, label, state, point prediction and predictive quantile against the private run. The checks include warm-up, incomplete dates and forecasts whose labels have yet to arrive at the end of the sample. There are 286,152 market–horizon–cutoff rows, including 271,104 balanced cases used for scoring.

## A second route to the optimum

The production solver jointly estimates intercept and slopes. Instead, let $z_i$ denote the window-standardised features and $y_i$ the annualised variance. For any slope vector $b$, the intercept score equation fixes $a(b)=\log\operatorname{mean}_i(y_i e^{-z_i^T b})$. Up to a constant the objective becomes

$$
L(b)=a(b)+\overline z^T b + 0.005\lVert b\rVert^2.
$$

Set $w_i$ proportional to $y_i e^{-z_i^T b}$ and normalise to unit sum. The gradient is $\overline z-\sum_i w_i z_i + 0.01 b$ and the Hessian is the weighted covariance of $z$ plus $0.01 I$. This guarantees a unique minimum even for collinear inputs. The audit uses damped Newton steps in this smaller system and requires a maximum absolute gradient below 10⁻¹². When a saved panel is supplied it also evaluates the original joint score equations at the stored coefficients.

Quantiles use a sorted Python list that ages by elapsed hours even through missing slots. For each bootstrap draw the audit expands the circular blocks to explicit date indices and counts repeated inclusions. All comparisons share each draw. Gaps retain their place in calendar time and contribute zero to the denominator.

## Numerical checks

Observed on arm64 macOS with Python 3.14.11, NumPy 2.5.3 and pandas 3.0.6. Read the exact counts, maxima and tolerances from `raw.comparisons` in the JSON output. The output includes runtime versions and SHA-256 fingerprints of the audit, design, manifest, scores and summary. No per-origin data leave the machine.

For each finite pair the required bound is $|x-y|\le A+R|y|$, with $A$ and $R$ in the last column. Missing locations must agree exactly. Counts are scalar checks, including repeated fields in the summary. For example, 20 of the 100 block p-values also appear as headline fields at the primary block length. All hit, coverage and p-value checks require exact agreement.

### Independent estimates versus published values

| Quantity | Checks | Max absolute error | A / R |
|---|---:|---:|---:|
| `max_return_bp` | 4 | 0 | 1e-11 / 1e-9 |
| `profile_gradient` | 8,560 | 9.993e-13 | 1e-12 / 0 |
| `daily_loss` | 16,944 | 2.33e-9 | 1e-8 / 1e-9 |
| `group_loss` | 456 | 3.09e-11 | 1e-11 / 1e-9 |
| `group_delta` | 380 | 3.089e-11 | 1e-10 / 1e-9 |
| `mae_pp` | 24 | 7.411e-10 | 1e-11 / 1e-9 |
| `variance_ratio` | 24 | 8.45e-11 | 1e-11 / 1e-9 |
| `pinball_pp` | 672 | 6.403e-10 | 1e-11 / 1e-9 |
| `quantile_hits` | 588 | 0 | exact |
| `coverage` | 252 | 0 | exact |
| `width_pp` | 252 | 2.227e-9 | 1e-11 / 1e-9 |
| `loss` | 24 | 8.862e-12 | 1e-10 / 1e-9 |
| `delta` | 40 | 8.864e-12 | 1e-10 / 1e-9 |
| `gain_percent` | 20 | 1.873e-9 | 1e-8 / 1e-9 |
| `bootstrap_p` | 120 | 0 | exact |
| `bootstrap_bounds_se` | 360 | 2.065e-11 | 1e-10 / 1e-9 |
| `holm_p` | 4 | 0 | exact |

### Independent estimates versus private panels

The two columns give maximum absolute errors against the NumPy/pandas and C++ runs. `certified_forecasts` evaluates logged coefficients on reconstructed features. `certified_quantiles` uses the checked stored forecasts and newly calculated outcomes. The two `refit` rows compare directly with the independent optimiser. The log-variance comparison covers five fitted models. The level comparison also includes the trailing baseline.

| Quantity | Checks per run | NumPy | C++ | A / R |
|---|---:|---:|---:|---:|
| `training_center` | 118,128 | 8.948e-14 | 7.949e-14 | 1e-11 / 1e-9 |
| `training_scale` | 118,128 | 7.15e-14 | 1.001e-13 | 1e-11 / 1e-9 |
| `stored_gradient` | 8,560 | 9.989e-10 | 9.989e-10 | 1.01e-9 / 0 |
| `gradient_difference` | 8,560 | 1.218e-13 | 6.547e-14 | 1e-11 / 0 |
| `refit_log_variance` | 1,422,280 | 7.686e-9 | 7.686e-9 | 1e-7 / 0 |
| `certified_forecasts` | 1,706,736 | 5.045e-13 | 8.988e-13 | 1e-11 / 1e-9 |
| `target` | 286,065 | 3.375e-14 | 6.821e-13 | 1e-11 / 1e-9 |
| `target_5m` | 286,065 | 4.263e-14 | 1.137e-13 | 1e-11 / 1e-9 |
| `certified_quantiles` | 13,572,524 | 5.94e-13 | 1.046e-12 | 1e-11 / 1e-9 |
| `refit_quantiles` | 13,572,524 | 1.288e-8 | 1.288e-8 | 1e-11 / 1e-7 |

The audit also requires exact archive digests, clock boundaries, missing dates, sample sizes and group membership. Its scope is the minute-to-forecast pipeline and the primary statistical analysis. Costs, event-tape diagnostics and the prospective record have separate checks. Both implementations share a specification and public data sources. A common error in the design or provider data could survive every numerical check. This is a separate implementation within the same project, without independent human review.
