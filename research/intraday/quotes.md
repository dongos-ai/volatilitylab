# How much of an hourly adjustment fits at the best quote?

**At 100,000 USDT of account equity, 1,173 of 1,283 requested adjustments fit the displayed quantity at the decision. At one million USDT only 613 fit.** These figures refer to the *change* needed to reach a volatility target. Account equity resets at each measurement. A displayed quantity can disappear before any order arrives.

The [plan](https://github.com/dongos-ai/volatilitylab/blob/4055ddfef5027effff68b1fff39997f38c2c5a89/research/intraday/quotes-plan.md) preceded acquisition of the [60 quote files](https://github.com/dongos-ai/volatilitylab/blob/59034456ce7e60527f47f8daaabf36b3df449ffe/research/intraday/quotes/ticks.json), whose hashes were published before scoring. The hourly forecasts and [hypothetical accounts](economics.md) were already known. This descriptive check leaves their results unchanged.

## What counted as a request?

The [Tardis Binance spot sample](https://docs.tardis.dev/historical-data-details/binance) contained 29,787,238 updates. Each of four USDT pairs contributes 23 whole hours, 01:00 through 23:00 UTC, on the first day of March, June, September and December from 2023 through September 2026. These 15 dates are separate from both previous quote samples.

At hour $S$, take the latest message received **strictly before** $S$. Carry the previous tradable opening inventory to this midpoint. Use the one-hour Reversal forecast at $S-1$ hour, with no trade band, to set the risky weight. The [sizing equation](quotes-plan.md#size-the-change-before-observing-an-opening-trade) accounts for crossing the spread and checks cash, units and the resulting weight. Neither the opening print nor its availability enters the request. We compare the absolute quantity with the size at the best ask for a buy or best bid for a sale. Equality counts as a fit.

Of 1,380 decisions, 18 quotes exceeded the two-second age limit and 79 fresh observations needed no change within $10^{-12}$ of target. No signal was missing. Each remaining request gets one vote, regardless of size. The table uses the 12 sampled days in 2023–25 and the three in 2026. Each percentage uses that row’s request count.

| Period | Market | Buys | Sells | Requests | Fit at 10,000 | Fit at 100,000 | Fit at 1,000,000 |
|---|---|---:|---:|---:|---:|---:|---:|
| 2023–25 | BTC | 116 | 103 | 219 | 93.15% | 86.30% | 67.12% |
| | ETH | 145 | 121 | 266 | 98.12% | 93.23% | 54.89% |
| | SOL | 141 | 124 | 265 | 99.62% | 93.58% | 41.13% |
| | XRP | 133 | 133 | 266 | 99.25% | 90.98% | 35.71% |
| 2026 | BTC | 36 | 28 | 64 | 96.88% | 93.75% | 60.94% |
| | ETH | 36 | 33 | 69 | 97.10% | 92.75% | 53.62% |
| | SOL | 36 | 31 | 67 | 100.00% | 95.52% | 40.30% |
| | XRP | 40 | 27 | 67 | 97.01% | 86.57% | 19.40% |
| **All** | **Pooled** | **683** | **600** | **1,283** | **97.74%** | **91.43%** | **47.78%** |

## A one-minute delay changes which requests fit

Keep the original quantity and side. Of 1,380 later snapshots, 11 were stale, including 10 on requested adjustments. Neither clock had a missing or invalid quote. This leaves **1,273 paired requests**. At one million USDT, the net increase of 12 fits hides 326 changes in classification. A delayed size match asks only whether the original quantity was displayed. The new price could change affordability or leave the account off target.

| Equity in USDT | Fit at decision | Fit at +60 s | Both | Lost | Gained | Neither |
|---:|---:|---:|---:|---:|---:|---:|
| 10,000 | 1,244 (97.72%) | 1,236 (97.09%) | 1,215 | 29 | 21 | 8 |
| 100,000 | 1,163 (91.36%) | 1,124 (88.30%) | 1,058 | 105 | 66 | 44 |
| 1,000,000 | 609 (47.84%) | 621 (48.78%) | 452 | 157 | 169 | 495 |

## What did the opening print miss?

For buys, compare the quoted ask minus the reference price. For sales, reverse the subtraction and use the bid. Positive means adverse. Both clocks use the original decision midpoint as the denominator in basis points. The ex post opening comparison instead divides by the first trade price in the opening minute. It includes every request with an opening trade, even those too large for the displayed size. One SOL request lacked that reference.

| Signed difference in bp | Requests | Mean | 5th percentile | Median | 95th percentile |
|---|---:|---:|---:|---:|---:|
| Decision side versus midpoint | 1,283 | 0.3615 | 0.0006 | 0.2100 | 1.3151 |
| Same, paired only | 1,273 | 0.3528 | 0.0006 | 0.1834 | 1.3126 |
| Delayed side versus decision midpoint | 1,273 | 0.2752 | −13.5799 | 0.2520 | 14.1694 |
| Change in side price over one minute | 1,273 | −0.0776 | −14.0157 | 0.0000 | 13.7777 |
| Decision side versus opening trade | 1,282 | 0.3685 | 0.0000 | 0.0000 | 1.9650 |

The opening trade matched the quoted side 627 times. The quote was worse 636 times and better 19 times. These marginal prices exclude fees, deeper levels, queue changes and market impact. A quote and a later first trade also have different clocks. The differences cannot identify actual slippage or justify a trading size. The small, shared set of first-of-month dates limits generalisation.

## Reproduce

[Summary](quotes/summary.json) · [Source hashes](quotes/ticks.json) · [Sizing and aggregation](../../src/intraday/quotes.py) · [Offline checks](../../src/intraday/quotes_audit.py)

From the repository root, `python scripts/quotes.py verify` uses NumPy and pandas to check the published hashes, counts, transitions, rates and pooled means. It cannot recover raw quantiles or validate event times from aggregates. The summary SHA-256 is `01eacdf2789f4b9a6cc7692863f439819ab4c3875d3c8de7587ff748fee09df5`.

With the full project dependencies, the following commands rebuild the forecast ledger and check every aggregate. The last command downloads only the pinned quote archives. Omit `--download` when those files are already cached. Keep the cache and private panel outside the published study.

```sh
runs="$(mktemp -d)"
python scripts/run_intraday.py download --cache data_cache/intraday
python scripts/run_intraday.py run --cache data_cache/intraday --out "$runs" --check
python scripts/quotes.py replay --cache data_cache/intraday \
  --quotes data_cache/quotes --panel "$runs"/flow-reversal-v1-*/panel --download --check
```
