# Does requiring coverage at the end change the apparent gain?

The first three panels selected named markets that survived. This follow-up fixes a different sampling rule **before** calculating the rankings or inspecting the selected histories. We already know the original results and the dates of major market shocks. We checked that the public archive directory lists symbols and supports pagination. This is a descriptive historical test of sample selection on one exchange. No new significance test, independent market period or claim of a historically complete symbol list.

## Selection before the forecast period

1. Snapshot the [public spot kline directory](https://data.binance.vision/?prefix=data/spot/monthly/klines/). Include all symbols matching `^[A-Z0-9]+USDT$`. Consider even names absent from current trading. Retain the inventory and absence flags so subsequent changes in the directory do not silently change the study.
2. Use each listed symbol's **November 2022** monthly archive of daily bars. This was the last full calendar month with a publication buffer before the start of 2023. Require a full bar with positive trade count and positive quote volume for every one of the 30 UTC dates. Ineligible and unavailable files get explicit status. Verify available ZIPs against provider checksums. A failed request does not establish absence.
3. Exclude the 18 distinct USDT pairs already used in the [main](design.json), [extension](replication-plan.md) or [constraint](constraint-plan.md) experiments. Rank the remaining eligible pairs by descending sum of the month's daily quote volume using decimal arithmetic. Break ties by ascending archive symbol. Take the first **12**. Publish the ranking, eligibility and input digests before fitting. No exclusions for token type, later prices, subsequent liquidity, archive coverage, relisting or quality of the forecasts. Never promote a replacement.
4. Use only files under that exact symbol. Do not bridge a ticker change, follow a token migration or substitute a related market. The archived directory available today may omit past listings, include later additions or reflect revisions. A ticker can be reused. This design can measure a particular end-of-sample filter within a recoverable universe. It cannot reconstruct the full set known to a trader in 2022.

## Fixed panel with gaps

For each selected name inventory monthly one-minute ZIPs from **January 2022 through November 2026**. Pin available files against provider hashes before fitting. Count an unlisted month as missing. Check the [same price, volume, UTC and trade identities](../../src/intraday/replication_sources.py) as the asset extension. Keep valid zero-trade bars. Quarantine abbreviated minutes. Never bridge a missing price or use a shortened minute. Stop on a checksum failure, unavailable listed source, unexpected invalid bar, numerical failure or unverified fit. Report an unresolved study if a failure cannot be corrected within these rules.

Use the [original estimator](protocol.md), [clock and parameters](design.json) at the **six-hour horizon**. Evaluate targets starting 1 January 2023 through 30 November 2026, with every label ending by 1 December 2026 00:00 UTC. Training may only use completed labels in the preceding 4,320 hours. Keep the exact weekly grid even when a market disappears. If fewer than 2,880 valid rows are available at a refit, record that block as unavailable. Do not fit on fewer observations, extrapolate an old fit, or take a label from the future. This is the one change needed to handle entering and exiting series.

Compute point forecasts for HAR, Controls, Reversal, Rotated and [restricted Controls](constraint-plan.md) only. Score annualised one-minute variance with QLIKE. Require all 24 starts for all five methods and outcomes **within each symbol and UTC date**. Retain excluded rows with blank losses. No alternate target or calibration-history filter. The final date lacks six-hour follow-through by design. Publish the per-market coverage and all daily mean losses, with both models in each comparison sharing the same observations. A missing month or trailing gap cannot establish a delisting or imply a zero payoff.

## Primary descriptive comparison

First pool **all eligible market-days** with equal weight. Then keep only those tickers with a full valid last minute of **30 November 2026 at 23:59 UTC**, even if that final bar reports zero trades. This is a deliberately retrospective filter. Keep every forecast, date and fitted model unchanged. Show how many markets and rows each figure uses. Also show the complement. Leave an empty group undefined.

For each set, report mean losses and the relative reduction `100 × (1 − candidate / benchmark)`. The question of interest is Reversal versus Controls. Show Rotated versus Controls as a placebo and restricted Controls versus both Controls and HAR to check the response to the earlier failure. Keep the sign convention of the original study, so a positive benchmark-minus-candidate loss difference favours the candidate. Report the Reversal comparison by market, by calendar year, with each market omitted once, and with 10–18 October 2025 omitted for every market. That interval includes the known shock and the week that followed.

**Separate composition from timing.** Use the absolute QLIKE gap for Reversal versus Controls. Let $A$ be the pooled gap using every eligible row. Let $A_c$ use all rows on dates when at least one endpoint ticker has a score. On those dates let $B_c$ be the mean of the daily endpoint-only gaps weighted by the original number of eligible tickers each day. Let $B$ be the pooled endpoint-only gap. Report the exact identity

$$
B - A = (A_c-A) + (B_c-A_c) + (B-B_c).
$$

The three components are loss of dates, changing the market mix within dates, and changing the weights of the retained dates. This identity needs no model of missing prices. If there are no endpoint observations the decomposition is undefined. Recheck it independently from the public daily file.

Nothing here estimates returns following the disappearance of a market. The observable target itself may cease to exist. Requiring full future labels for measurement still conditions on their availability. We will report the results in either direction, including any single market that dominates, and make no claim about trading capacity or causality.
