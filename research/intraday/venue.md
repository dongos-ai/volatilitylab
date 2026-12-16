# The error travels, but its size depends on the clock

**Both exchanges showed a severe HAR failure after the AVAX shock.** On five-minute returns the mean loss was 103.54 on Binance and 32.05 on Bybit. A trailing 24-hour average scored about 0.29 on each. Changing to fifteen-minute returns reduced both fitted losses sharply and reversed the ranking. This is one selected week. The exchanges are exposed to the same event.

[Comparison rules](venue-plan.md) · [Bybit fingerprints](venue/trades.json) · [All 96 losses](venue/summary.json) · [Forecasts](../../src/intraday/venue.py) · [Interactive comparison](https://dongos-ai.github.io/volatilitylab/#/intraday?section=venue)

## What changed?

We already knew about the [Binance error](influence.md) and its sensitivity to [minute boundaries](sampling.md). We published the [comparison rules](https://github.com/dongos-ai/volatilitylab/commit/79303597cd29b062f61c60361e537b0ba8729031) before inspecting the Bybit event history. We then published [17 Bybit file hashes](https://github.com/dongos-ai/volatilitylab/commit/bf645ee5805b665e8269a3dfdea66a9bb58b9c79) before estimating. The corresponding GitHub workflow records are [08:52:09](https://github.com/dongos-ai/volatilitylab/actions/runs/49757630016) and [08:53:12](https://github.com/dongos-ai/volatilitylab/actions/runs/49757809949) UTC on 16 December 2026.

Use the same spot pair AVAXUSDT. HAR uses only prices and calendar terms. That lets us ask whether the weekly coefficient and the forecast error recur on a second venue without relying on the meaning of a trade-direction field. This test cannot validate the original pressure or reversal features.

| Return spacing | Exchange | Shock variation¹ | Label share² | Weekly slope | HAR QLIKE | Trailing QLIKE |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 min | Binance | 1.110447 | — | — | — | — |
| 1 min | Bybit | 0.444788 | — | — | — | — |
| **5 min** | **Binance** | **1.462192** | **81.49%** | **−1.0386** | **103.5434** | **0.2907** |
| **5 min** | **Bybit** | **0.697876** | **67.92%** | **−0.9143** | **32.0509** | **0.2978** |
| 15 min | Binance | 0.075457 | 20.31% | −0.4196 | 1.2917 | 0.2955 |
| 15 min | Bybit | 0.113270 | 26.82% | −0.5106 | 2.0620 | 0.2833 |

¹ Sum of squared log changes in the hour starting 10 October 2025 at 21:00 UTC. This column is unannualised. Each spacing changes training predictors, labels, forecast inputs and evaluation targets together.

² Six overlapping labels containing that hour as a percentage of the summed training variance. Slope refers to log weekly variance in unstandardised units.

At the 12 October 00:00 UTC refit, both five- and fifteen-minute grids supplied the same 4,320 eligible training cutoffs. Their six-hour labels ended between 15 April 01:00 and 12 October 00:00 inclusive. The forecast cutoffs run hourly for 168 hours from the refit. Each target starts an hour later and the last ends at 06:00 UTC on 19 October.

| Five-minute clock | First 142 cutoffs | Final 26 |
| --- | ---: | ---: |
| Binance HAR | 122.4371 | 0.3544 |
| Binance trailing | 0.2708 | 0.3993 |
| Bybit HAR | 37.8613 | 0.3175 |
| Bybit trailing | 0.2798 | 0.3958 |

At the 17 October 22:00 cutoff, the shock has left the weekly predictor. The ordering against trailing reverses on both venues in those last 26 cases. Other inputs also change. This split was motivated by the known Binance failure.

## Separate the training history, forecast inputs and scoring prices

The fit supplies all coefficients, including the centring and scales learned in training. The input venue supplies the eight predictors at the cutoff. The target venue supplies realised variance. Lower QLIKE is better. Each cell uses the same 168 cutoffs. Only the two rows with all sources on one venue are forecasts for that venue in the ordinary sense.

| Fit | Input prices | Scored on Binance | Scored on Bybit |
| --- | --- | ---: | ---: |
| Binance | Binance | **103.5434** | 104.7374 |
| Binance | Bybit | 47.7443 | 48.3105 |
| Bybit | Binance | 63.5695 | 64.3302 |
| Bybit | Bybit | 31.6581 | **32.0509** |

For example, changing the evaluation prices alone increases loss from 103.5434 to 104.7374. Changing the inputs alone lowers it to 47.7443. Using Bybit for both training and inputs reduces loss on Binance outcomes to 31.6581. On this grid the smaller Bybit error cannot be explained by easier scoring prices.

We switch from Binance to Bybit in all six possible orders and [average each incremental change](https://doi.org/10.1515/9781400881970-018). Contributions sum to the change in loss. The range describes order dependence. It has no sampling probability attached.

| Source changed | Mean at 5 min | Range at 5 min | Mean at 15 min |
| --- | ---: | ---: | ---: |
| Training and fit | −28.16003 | [−40.40721, −16.08627] | +0.46824 |
| Forecast inputs | −44.08251 | [−56.42697, −31.91146] | +0.31853 |
| Scoring prices | +0.75012 | [+0.39287, +1.19408] | −0.01649 |
| Total change | **−71.49243** | | **+0.77028** |

At five minutes every ordering assigns a reduction to the fit and inputs and a small increase to scoring prices. At fifteen minutes all three directions reverse. A change in spacing can change what is being measured. It does not identify a superior exchange, a causal price leader or a universally best sampling frequency.

## Why the one-minute comparison has no answer

Use the last trade strictly before each cut, requiring a trade inside that bucket. On Binance all provider minutes in a bucket must also exist. An hour requires a previous close and every internal price through its end. An empty final bucket can therefore invalidate two hours. We keep the gaps and never extend the last trade across an empty bucket.

Across 308,160 minutes there are 132 with no trade on Binance and 3,792 on Bybit. Bybit's longest uninterrupted stretch of complete hourly inputs on the one-minute grid is 143 hours. HAR requires 168. No shared training row exists under this rule. Even Binance has only 2,139 eligible training rows against a minimum of 2,880. The original [provider-bar study](protocol.md) retained explicit zero-trade closes, which is why it can have a different answer. At five and fifteen minutes every bucket contains a trade. Each grid loses its first hour for lack of a pre-April close.

## Two archives and one schema trap

- The [Binance minutes](replication/minutes.json) and [Bybit spot trades](https://public.bybit.com/spot/AVAXUSDT/) span April–October 2025. The seven Bybit monthly files contain 12,110,997 observations. The headers name five columns but every data row has six. The [reader](../../src/intraday/venue_sources.py) checks the widths and reads the second and third fields by position. It requires millisecond stamps in the named period and positive decimal prices. No clock ran backward. The [exchange documentation](https://bybit-exchange.github.io/docs/v5/market/recent-trade) describes the API. It does not supply a full historical CSV dictionary.
- The ten daily files covering 10–19 October label the final field `rpi`. All 1,005,567 timestamp and price observations match the monthly source with multiplicity. Both tie rules agree across packages. Daily records are a cross-check and add no observations. The provider lists no historical checksums here. Our digests identify the bytes we saw. Neither matching files nor monotone times guarantee that the feed was complete.
- The last timestamp includes multiple trades in 107,654 minutes. Selecting the first price at that timestamp instead of the last changes 6,793 one-minute, 1,380 five-minute and 432 fifteen-minute prices. Bybit's five-minute HAR loss becomes 32.1821 and its fifteen-minute loss becomes 2.0711. Within-millisecond ordering has little effect here. Exchange timestamps establish no common receiver clock.

## Reproduction

```sh
python -I scripts/venue.py verify
python -I scripts/venue.py replay --download --check
python -I scripts/venue.py replay --check
```

The second command fetches seven Binance ZIPs and 17 Bybit files. The third uses only the local cache. The offline audit reconstructs input and outcome eligibility from the invalid hourly ranges, checks the two time subsets against the total, and verifies the six-order arithmetic with an independent algebraic identity. Range indices are zero-based and half-open. The grids start with the hour ending at 01:00 UTC on 1 April, the first candidate training cutoff at 18:00 on 14 April and the first test cutoff at 00:00 on 12 October, respectively. Corner keys are fit, inputs and target in that order, with `B` for Binance and `Y` for Bybit.

A separately written internal reader searched raw millisecond prices and reproduced every selected mark. An independent numerical implementation using SciPy checked all 96 mean losses and 108 contribution statistics. The largest relative discrepancies were 2.14 × 10⁻¹⁰ and 5.73 × 10⁻¹⁰ respectively. This is an internal replication on the same records. The [released aggregate](venue/summary.json) SHA-256 is `d3094f0986912d10b86384f0c2e6b3115e7ea7c8b8b60bb6faaa6864c813aad8`.
