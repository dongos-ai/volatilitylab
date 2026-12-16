# Does joint pressure and reversal improve on Controls elsewhere?

We chose this follow-up after seeing the original results and before inspecting the new panels. This is a retrospective test within the same project. It asks one question at one and six hours in each of two fixed cohorts. Does **Reversal** reduce mean variance QLIKE relative to **Controls**, which already contains the separate pressure and reversal terms?

| Cohort | Binance spot symbols | History begins | Scored UTC dates, inclusive |
| --- | --- | --- | --- |
| Held-out assets | ADAUSDT, BNBUSDT, DOGEUSDT, LTCUSDT, LINKUSDT, AVAXUSDT, ATOMUSDT, TRXUSDT | 1 January 2022 | 1 January 2023 – 30 November 2026 |
| Earlier calendar | BTCUSDT, ETHUSDT, XRPUSDT, LTCUSDT | 1 January 2019 | 1 January 2020 – 31 December 2021 |

Each row is one period. The first shares market shocks with the original study. The second revisits three original assets, and LTC appears in both rows on different dates. These are selected survivors on one venue. Their histories cannot establish performance on delisted instruments or a point-in-time investable universe.

## Frozen forecasts and calendar

Use the [original protocol](protocol.md), [parameters](design.json) and [forecast code](https://github.com/dongos-ai/volatilitylab/tree/818758c064b11ec841c4c2df6cec938d4e07512e/src/intraday) unchanged. Keep the **1 January 2023 00:00 UTC** refit anchor and extend its 168-hour grid both ways. Train separately for each market and horizon on mature labels only, with the same one-hour embargo, features, penalty and calibration. No refitting to pooled markets, tuning, date splits or model selection.

Pin each monthly one-minute ZIP against its provider SHA-256 before fitting. Retain zero-trade bars. Count missing and abbreviated minutes as gaps. For these new archives quarantine any otherwise valid minute-aligned bar that ends within its own minute but before the last tick of that minute. Never fill a gap or bridge a return. Validate the remaining clocks, prices, volumes and trade counts under the original rules. Report coverage, gaps and exclusions. If a required archive or checksum remains unavailable, a source fails validation, training fails or a cohort cannot be scored, record the failure and leave that cohort unresolved. Retry the same source only. Never drop or replace a market, narrow a window or reduce the eight-test family.

Within each cohort use the original balanced calendar. Require all 24 target starts, all markets, both horizons, both outcome proxies and every model and quantile on each included date. Targets must end inside the period, so the final date is excluded. Publish daily losses for all six models at each horizon, retaining excluded dates with a zero inclusion flag and blank losses. Average equally across markets and starts within dates and equally across included dates. Keep the rotated negative control and leave-one-market-out estimates on that same calendar as descriptive checks. No inference on other comparisons.

## Eight decisions fixed in advance

Write $C$ and $R$ for mean Controls and Reversal losses. Report $100(1-R/C)$ when $C>0$. Fix a **1% relative loss reduction** as a practical hurdle for the extra term. This is a forecast criterion with no implied trading return. For each cohort and horizon test two thresholds $q$, zero and 0.01. Use the Fieller contrast $(1-q)C-R$, so the 1% comparison uses $0.99C-R$ and retains the sampling uncertainty in both losses. If $C$ is zero, leave the relative comparison unresolved.

For each cohort separately, draw 99,999 circular block replicates of its full calendar using NumPy’s default random generator with seed 197407. Sample independent uniform starts for 14-day blocks, wrap at the calendar end and truncate the last block to the original length. Apply identical dates to every market, horizon, model, threshold and inclusion flag within a cohort. Resample zero-weight gaps in place and divide sums by each draw’s included count. A draw with no included dates invalidates inference. Use batches and block sums.

Bonferroni gives a nominal 5% family error budget over two cohorts × two horizons × two thresholds, without assuming independence. Form **two-sided 99.375% basic intervals** for each contrast. Subtract the 0.996875 and 0.003125 quantiles of replicate minus observed contrast from the observed value, in that order, using linear interpolation. Coverage is approximate under serial dependence and regime shifts.

For either threshold, a lower endpoint above zero supports exceeding it. An upper endpoint below zero supports falling short. Otherwise the result is unresolved, including a bound touching zero. Failing to show improvement does not rule out a material gain. Ruling out 1% does not establish equality. Claim a consistent improvement or a consistent material gain only if the corresponding lower endpoints are positive in all four cohort–horizon pairs. Report all eight intervals regardless of sign.
