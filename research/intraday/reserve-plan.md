# Can a fallback limit the damage it can do?

We designed this check after seeing the [eight-market warning results](warning.md). A weekly-to-daily variance gap above its training maximum warned of the AVAX failure. Replacing Controls with Trailing on every warning looked helpful in all eight markets, but it increased pooled forecast loss outside one week. Can we limit the cost of a wrong intervention **before** seeing the next outcome?

This is a retrospective supplement. It changes no original forecasts, thresholds or live records. We know about large market events in both periods. We chose the rule before computing its historical performance. We ran a first calculation on the original dates while writing this plan. We fixed the comparison below before using 2022 as the scoring period. That year has already supplied warm-up data. This is a separate scoring exercise within the same project.

## One rule, with a cost for changing a forecast

For each asset at each hourly cutoff take the [original six-hour forecasts](protocol.md) from Controls $C$ and Trailing $T$. Both are positive annualised variances. Use only the [Gap warning](warning-plan.md). With no warning or $T \le C$, output $C$. Otherwise raise the forecast towards $T$ subject to a limit on the **sum of additional QLIKE losses** since inception. There is no trading rule.

Give each market a total allowance of $\log 2$ QLIKE units. This equals the worst additional loss from doubling one variance forecast over all positive outcomes. Divide the allowance equally among seven balances. The six-hour target plus the one-hour information gap means a label first becomes eligible at the cutoff seven hours later.

1. Number scheduled target starts $i=0,1,\ldots$ in UTC hours from the period start, including all gaps. Use balance $i \bmod 7$. First process the forecast from $i-7$ if there was one. At that point its target has ended. For an observed target $y$ add $y(1/C-1/G)$ using the earlier baseline and earlier issued forecast $G$. A missing outcome earns no credit, even if the earlier forecast used the entire balance. Process maturities at cutoffs with missing predictors too.
2. On a qualifying warning spend $r=\min\{\log(T/C),B\}$ from the current balance $B$ and issue $G=C\exp(r)$. Otherwise spend zero. A missing forecast gives no issue. Deduct the charge immediately. Never transfer between balances or markets. Do not replenish at a refit, a new month or a change of year.
3. Account for the forecast actually returned. Round the available balance, proposed cap and credits conservatively and the logarithmic charge upwards. An unchanged forecast has zero debit and zero credit. Binary floating-point resolution can leave a positive allowance too small for any change. Check the bound independently on the returned forecasts.

As a sensitivity allow one more hour before using a matured label. Use eight balances of $\log 2/8$ and credit at $i+8$. This also changes how much each slot can spend. Do not choose a delay by comparing performance.

## Two fixed replays

Use the eight USDT spot pairs from the [extension](replication-plan.md), ADA, BNB, DOGE, LTC, LINK, AVAX, ATOM and TRX. Run from fresh balances at the start of each of these two periods.

| Period | First archive | First target start, UTC | Last target start, UTC |
| --- | --- | --- | --- |
| Original | January 2022 | 1 January 2023 00:00 | 30 November 2026 18:00 |
| Earlier | January 2021 | 1 January 2022 00:00 | 31 December 2022 18:00 |

Use the same Binance spot source checks, one-minute proxy, training window, weekly grid anchored to 1 January 2023 00:00 UTC, one-hour information gap and gap threshold. Reuse the pinned monthly archives. Pin the additional 2021 files against provider digests before fitting. Keep valid zero-trade bars. Quarantine abbreviated bars ending within their own minute. Never bridge missing prices. A reversed clock, missing source, failed fit or other validation failure leaves the affected replay unresolved. No substitutions.

Use all available issues at each start and score every one with an observed target. The target must end by the period boundary. Compare on the same cases within each market, weighting every scored market-hour equally. There is **no** retrospective complete-day or cross-market filter. Crediting an omitted win and excluding it from a reported loss total can invalidate the bound. The new denominators therefore differ from the original warning study.

## What counts as helpful?

Compare Controls, HAR, substituting Trailing on every Gap warning, substituting only when it raises Controls, and both delayed rules. Report issue and score counts, warnings, upward requests, full, partial and unfunded changes, loss sums and changes by market and period. Check the largest cumulative excess loss over Controls at any prefix including the empty prefix, in each market, with no reset. Reconcile the ledger against an independent calculation.

The practical hurdle is lower pooled mean loss than **both Controls and HAR in each period** under the seven-balance rule. A tie or unresolved comparison fails to establish usefulness. Keeping Controls forever would also satisfy the bound. Report the same loss differences during and outside the known 12–18 October 2025 target-start week without restarting the balances. Those slices carry no separate guarantee. Show a path that exhausts a balance before an important warning.

The bound concerns extra variance loss under specified accounting. It gives no limit on underprediction, absolute loss, portfolio drawdown or trading cost. These two calendar periods share fitted histories and selected survivors. We will not fit a budget to these results, perform a new significance test or infer future performance.
