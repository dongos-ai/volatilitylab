# When two records of the same market disagree

**Deleting disputed observations changed forecasts for weeks but left the main conclusion intact.** The signed hashes identify exactly which files we read. They cannot tell us whether two summaries of the same trades agree. We tested the records in three ways.

| Comparison | Sample | Exact matches | Definition |
| --- | ---: | ---: | --- |
| Exchange minutes against exchange hours | 172,311 complete market-hours | 172,288 | Nine fields |
| Exchange trades against other minutes on the three clock-failure dates | 3,748 ordinary minutes | 3,739 | Nine fields |
| Separate trade feed grouped by exchange time | 46,016 interior minutes | 45,901 | Trade count and four prices |
| Same feed grouped by receipt time | 46,016 interior minutes | 27,032 | Trade count and four prices |

[Archived counts and daily changes](quality/results.json) · [Hourly SHA-256 values](quality/hours.json) · [Daily trade SHA-256 values](reserve/trades.json) · [Code](../../scripts/quality.py)

## Do 60 minutes make an hour?

We took every [monthly minute file](minutes.json) in the BTC, ETH, SOL and XRP study and obtained the hourly file for the same pair and month. We verified each against its original provider checksum. Of 172,320 scheduled hours, nine lacked a complete pair. For each remaining hour we took the first open, highest high, lowest low and last close, then summed trade count, base quantity, quote value and the two taker-buy quantities. We used exact decimal arithmetic and the [Binance spot schema](https://github.com/binance/binance-public-data#spot), including the change from millisecond to microsecond timestamps in January 2025.

All 23 disagreements involve the count and four quantities. They span nine UTC timestamps between February and June 2022. Six are in BTC, seven in ETH, five in SOL and five in XRP. Only XRP on 29 April at 09:00 UTC also differs on close. Summing to the same total would still allow trades to be allocated to the wrong minute.

### Follow a discrepancy into a forecast

As a retrospective stress test we removed **all 60 minutes** of each disputed hour, used no replacement price and reran the models. The gap also breaks the first return of the next hour. We compared forecasts with an absolute tolerance of 10⁻¹⁰ on their original scales.

- ETH on 30 June 2022 at 01:00 UTC matters even though evaluation began in 2023. The missing returns propagate through the 168-hour inputs. At the 1 January 2023 refit, 52 training rows drop out at one hour and 57 at six hours. The 8 January refit has its full original history again.
- On the original evaluation calendar, **1,690 of 1,243,008** point forecasts changed. For each horizon these are the five fitted ETH models at 169 target starts. The last affected target starts at 00:00 on 8 January, using the cutoff an hour earlier.
- Forecast ratios enter a rolling 1,440-hour calibration history only when their outcomes mature. Warm-up forecasts also matter. **85,097 of 8,701,056** fitted and trailing volatility quantiles changed across the four markets. Changes lasted through 8 March at 16:00 for one-hour forecasts and 9 March at 06:00 for six-hour forecasts. The unconditional quantiles stayed unchanged.
- Outcomes and eligibility did not change. The 2026 check had no forecast differences above tolerance. The deletion test cannot establish which archive is correct.

The 2023–25 paired comparison changed on eight dates at each horizon. We replaced only those daily means and repeated the [same inference](bootstrap.md) on the same calendar. A positive gain means lower QLIKE for Reversal. All four gap intervals still include zero.

| Horizon | Benchmark | Original gain | After omission | Adjusted p after omission |
| --- | --- | ---: | ---: | ---: |
| 1h | Controls | +0.185198% | +0.185143% | 1.0000 |
| 1h | Jump | −0.217929% | −0.217951% | 1.0000 |
| 6h | Controls | −0.018440% | −0.018453% | 1.0000 |
| 6h | Jump | +0.255427% | +0.255384% | 1.0000 |

Reversal’s 80% coverage moved from 79.5808% to 79.5818% at one hour and from 79.2815% to 79.2835% at six hours. Most changes to a quantile did not move an outcome across an interval endpoint.

## Can an overlong minute be trusted?

The [planned 2022 comparison](reserve-plan.md) stopped on malformed clocks in three 2021 archives. We compared the [three intervals](reserve-clock.md) with 896,693 transactions from the corresponding daily files. Each file had consecutive trade IDs in timestamp order. We used the archived decimal quote value on each trade, with a buyer acting as maker counted on the sell side of taker flow.

The three affected minutes match every field under both the usual 60-second window and the reported inclusive end. No trades occurred in the overruns. The overlapping TRX minute at 05:00 on 24 December also matches all 28 trades. This cannot justify altering the timestamps.

The ordinary minutes showed a different problem. Nine TRX minutes on 24 December reported 87 trades against 564 in the trade archive, a shortfall of 477. Seven closes differed. Each of the nine bars matched a single contiguous portion of that minute’s transactions on all nine fields. This describes the pattern without assigning a cause.

We also checked the three suspect months against hourly records. Four complete hours disagreed in each April file and 28 in December. The nine trade mismatches span five December hours, four already flagged. Dropping the union of 29 December hours and eight April market-hours in addition to the [four-minute exclusion](reserve.md) removed the first 147 TRX forecasts of 2022. In the 69,893 cases left, the original limited rule lost 0.00614% relative to Controls. Refitting after the extra exclusions lost 0.00599% on those same cases. Both beat HAR. The planned result remains unresolved.

## Which minute did a trade belong to?

On 32 BTC and ETH market-days in the [original trade panel](tape.md), we compared a Tardis capture of Binance with the exchange minute archive. We used the [exchange and receiver fields](https://docs.tardis.dev/downloadable-csv-files/data-types#trades) on the same 67,666,277 messages. Exchange-time ties use trade ID. Receipt-time ties keep file order. Prices use integer units of 10⁻⁸. **145,659 messages** crossed a minute boundary between those two clocks.

We set the first and last minute of each receiver day aside. On exchange time the 32 opening minutes agreed. Thirteen closing minutes fell short by 67 trades in total. The capture also contains 86 trades from the preceding exchange day.

| Interior minutes, 00:01 through 23:58 UTC | Exchange time | Receipt time |
| --- | ---: | ---: |
| Count agrees | 45,901 | 28,704 |
| Close agrees | 46,015 | 36,200 |
| Open, high, low and close agree | 46,012 | 31,290 |
| All five fields agree | 45,901 | 27,032 |

The exchange-time tally was short by 2,138 trades in 115 interior minutes. Across 12 market-days, 114 gaps in trade IDs skipped exactly 2,138 numbers. Two gaps crossed minute boundaries. As a stronger check, suppose one ID denotes one trade. Start from the first observed in-day ID on each day with a complete first minute. Accumulate the official minute counts to predict the minute of every observed ID. All 67,666,191 in-day messages landed in their predicted minute.

The two feeds describe the same venue and selected dates. ID continuity is an assumption. An exchange timestamp alone cannot tell us when a particular participant could have observed the price. These comparisons do not change any recorded forecast or establish execution quality.

## Reproduce

```sh
python -I scripts/quality.py
python -I scripts/cache_intraday.py --cache data_cache --extensions --download
python -I scripts/quality.py --cache data_cache
```

The first command checks counts, source fingerprints, the alternative score calendar and paired inference offline. The other commands require the [full study environment](README.md#refit-the-historical-studies). They populate the complete private archive cache and then reconstruct this diagnostic, including both forecast paths. Omit the middle command if the full cache already exists.
