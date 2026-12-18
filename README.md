# VolatilityLab

**Volatility forecasts, market regimes and risk-sizing research for any stock or ETF, with the evidence and caveats next to every number.**

[Five-page report](docs/industry-study.pdf) · [Download study ZIP](https://github.com/dongos-ai/volatilitylab/raw/refs/heads/main/docs/VolatilityLab-Study.zip) · [Reproduce results](#reproduce-results) · [Run the dashboard](#quick-start)

## Can the other nine industries improve a volatility forecast?

For each of ten US industries, the study compares a model that sees its own returns with one that also sees the other nine. Both make forecasts at the same close. A separate GJR-GARCH model sets a harder benchmark. The experiment covers 2005–2024 and uses the [December 2024 Kenneth R. French Data Library archive](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library_202412_archive.html).

**The extra information gave no reliable improvement.** At five days, adding peers reduced average variance loss by 0.68%. At twenty days, it increased loss by 0.95%. GJR-GARCH recorded the lowest average variance loss across all nine models, both horizons and both portfolio weightings. None of the four planned comparisons cleared the 5% threshold after adjusting for multiple tests.

[![Interactive study with paired loss differences, uncertainty and cumulative results over time](docs/industry-study.png)](docs/industry-study.pdf)

*Unzip the study and open `VolatilityLab-Study.html` in a browser. Or save the [standalone file](docs/industry-study.html) using GitHub’s download button. Switch the weighting, horizon and benchmark, inspect individual years or export the scores. No server or market-data connection is needed.*

### Why two error measures disagree

HAR ridge made the smallest average absolute error in **volatility** yet consistently understated **variance**. That discrepancy motivated a second experiment. It scales today's forecast using only the last 504 forecasts whose outcomes are already known. The test uses an earlier, disjoint period, 1967–1989. The recent period that motivated it stays descriptive.

| Test horizon | HAR ridge QLIKE | Corrected HAR QLIKE | Change in volatility MAE | Holm p | Uncorrected GJR QLIKE |
|---|---:|---:|---:|---:|---:|
| 5 sessions | 0.54887 | **0.43033** | +0.709 pp | 0.0062 | 0.40894 |
| 20 sessions | 0.31555 | 0.28428 | +0.773 pp | 0.2763 | 0.25812 |

Lower is better for both errors. **Correcting HAR cut five-day variance loss by 21.60%** at the cost of larger absolute volatility errors. The twenty-day result was inconclusive. Uncorrected GJR-GARCH still scored better on variance at both horizons. Neither study measures trading returns.

**Check the industry scores with Python 3.12+ alone.** From the repository root, run

```bash
python scripts/check_industry_scores.py
```

This [standard-library check](scripts/check_industry_scores.py) verifies the two file hashes and recomputes eight comparisons from daily average losses. Read the first two rows together. At five days, adding peers cut variance loss by **0.68%** against the own-industry regression but lost to GJR-GARCH by **3.16%**. The last column shows the range of mean loss differences when you omit each year in turn, including forecasts that mature in that year. The range measures sensitivity to individual years. The [paired tests](research/industry/README.md#evidence-for-the-four-planned-comparisons) quantify uncertainty.

### How much does the first forecast date matter?

[Explore forecast start dates in the browser](https://dongos-ai.github.io/engineering-portfolio/#volatility)

Two consecutive 20-session forecasts share 19 returns. The script also takes every twentieth forecast, starting at each of the first 20 dates. Within a sequence, one target ends as the next starts. The check uses the saved forecasts and validates those dates before computing the gains.

| Value-weighted study | Starts where peers beat own history | Range of changes in loss, positive favors peers | Starts where peers beat GJR-GARCH |
|---|---:|---:|---:|
| Every fifth session | 4 of 5 | −0.06% to +1.44% | 0 of 5 |
| Every twentieth session | 6 of 20 | −5.01% to +3.49% | 0 of 20 |

Changing the first date can reverse the comparison with the own-industry model. GJR-GARCH had lower average loss than the peer model for every start under both weightings. These sequences share history across starts, so the counts are a sensitivity check. The original paired tests use all dates.

[Original design and results](research/industry/README.md) · [Calibration derivation and tests](research/calibration/README.md) · [Data and timing](research/industry/protocol.md) · [Simulation controls](research/industry/README.md#can-the-model-detect-a-planted-signal)

## Reproduce results

The repository includes daily cross-industry loss averages, summaries, checksums and synthetic controls. It excludes the source archive, raw returns and individual forecast histories. From a fresh Python 3.14 environment, the following commands check the published inference without fitting models or fetching financial data.

```bash
python -m pip install -c requirements-lock.txt numpy pandas
python scripts/run_industry.py verify
python scripts/check_inference.py
```

The first check rebuilds the diagnostic paths, annual results, confidence intervals and adjusted tests. The second independently gathers sampled dates and checks **48 comparisons** across four block lengths. Each date carries the whole cross-section. The 200,820 industry, date, horizon and weighting combinations in the first study share many outcomes.

To refit all nine models and reproduce the follow-up, install the full environment. Only the first archive retrieval needs a download. Each run writes to a new directory under `artifacts/industry/`.

```bash
python -m pip install -r requirements-lock.txt
python scripts/run_industry.py simulate --jobs 2 --check
python scripts/run_industry.py run --download --jobs 4 --check
python scripts/run_industry.py calibrate --jobs 4 --check
```

See the [replication guide](research/industry/README.md#replicate-and-audit) for the archive hash, private ledger checks and kernel benchmark. The two designs were recorded in local Git before their respective fits. Both are retrospective historical studies.

## Quick start

The dashboard uses the same estimators through FastAPI and a React client. With the Python dependencies above and Node.js 24 installed, run

```bash
npm --prefix web ci --ignore-scripts
npm --prefix web run build
python -m src.api
```

Open [the local app](http://127.0.0.1:8000) and choose **Industry study** or select **Synthetic demo data (offline)** and press **Analyse**. Market mode retrieves end-of-day prices on request. A failed retrieval never silently substitutes simulated data. See [deployment](docs/deployment.md) for Docker and development mode.

![Synthetic example of the ticker dashboard, showing the forecast interval and four historical volatility windows](docs/volatility-landscape.png)

The ticker workflow compares up to ten tickers. For a single run it shows walk-forward forecasts, empirical interval coverage, regime probabilities, feature importance and a cost-aware volatility-targeting backtest. Short histories receive a smaller analysis. The **Forecasts** view adds a GJR-GARCH comparison on exactly the model's held-out dates. Its results never drive selection or risk sizing.

### Offline CLI quick check

```bash
python scripts/run_research.py --synthetic --ticker SPY --start 2016-01-04 --end 2025-12-31 --horizon 20 --model har_ridge --no-tune --out ./artifacts/quick-check --db ./artifacts/quick-check/experiments.sqlite
```

In the [fixed synthetic report](docs/synthetic-report.md), HAR beat trailing volatility on QLIKE. Against GJR-GARCH the difference was indistinguishable from zero. The nominal 80% interval covered 75.2% of outcomes. The 463 forecasts span only about 23 non-overlapping windows. To try the asymmetric variance estimator, change the model to `har_qlike`.

## Engineering and verification

- [Variance regression](src/models/variance.py) uses a damped Newton step and an unpenalised intercept. [GJR-GARCH](src/models/gjr.py) uses an analytic gradient and constrained Gaussian quasi-likelihood.
- [Rolling fits](src/industry/walk.py) admit only matured outcomes. An [independent audit](src/industry/regression_audit.py) reconstructs the features, solves the ridge equations and checks the fitted log-link scores. Tests perturb future data and corrupt individual forecasts.
- [Paired inference](src/evaluation/paired.py) uses circular blocks, prefix sums and bounded batches. [Delayed calibration](src/evaluation/calibration.py) has a separate streaming implementation for cross-checking.
- [Cross-platform regression](docs/architecture.md#15-reproducing-the-synthetic-reference-across-platforms) runs the previous release and current code on the same host. All 16 existing synthetic output tables must match at 17 significant digits.
- [Continuous integration](.github/workflows/verify.yml) exercises the numerical results, API, web build, offline downloads and container. Network and cached-price tests are opt-in.

```bash
python -m pytest -q
npm --prefix web test
npm --prefix web run build
```

[Methodology](docs/methodology.md) · [Model card](docs/model_card.md) · [Architecture](docs/architecture.md) · [Features](docs/features.md) · [Data](docs/data.md) · [API](docs/api.md) · [Frontend](docs/frontend.md) · [Deployment](docs/deployment.md) · [Engineering portfolio](https://github.com/dongos-ai/engineering-portfolio)

**Research and education only. Not investment advice.** The industry series are historical reconstructions. Their availability at each historical close is unverified. Price revisions, overlapping targets and market changes limit generalisation. VolatilityLab has no brokerage integration and places no orders.
