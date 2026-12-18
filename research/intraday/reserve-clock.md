# What can we learn after a clock failure?

The [planned 2022 comparison](https://github.com/dongos-ai/volatilitylab/blob/7a9c01ecf8caa04eb7863da80dae1ce17c026f12/research/intraday/reserve-plan.md) is **unresolved**. Three archived minute bars run past their minute. We stopped at the first failing source, after processing ADA, BNB, DOGE and LTC. We had seen their issue counts, warning counts and peak excess losses. We had also inspected the original 2023–26 results. We then screened all 192 monthly sources in the 2021–22 panel. Fresh downloads of the three failing archives matched the pinned bytes and provider checksums.

| Pair | Minute start in 2021, UTC | Reported inclusive end | Next recorded start |
| --- | --- | --- | --- |
| LINKUSDT | 25 April 04:00:00 | 04:01:00.132 | 08:45:00 |
| TRXUSDT | 25 April 04:00:00 | 04:01:02.102 | 08:45:00 |
| TRXUSDT | 24 December 04:59:00 | 05:00:01.217 | 05:00:00 |

The first relevant weekly refit is 26 December 2021 at 00:00 UTC. Its earliest training cutoff is 4,326 hours earlier, 28 June at 18:00. The 168-hour feature window needs the previous minute close at 17:59 on 21 June. The April errors precede that dependency, but the December error is in range. The original source validation applies to every file regardless.

## One exploratory calculation

We wrote this rule after inspecting the clocks, before running the altered replay. Require the original strict failure on the three listed files. For a separate calculation exclude every minute whose start lies in one of the listed overlong intervals for that market, including both endpoints. This drops the three malformed bars and the overlapping TRX minute at 05:00 on 24 December. Validate each identity, next start and all other fields. Stop on any other unexpected clock. Retain the existing treatment of within-minute early endings and leave every gap in place.

Hold the original forecasts' specifications, warning, eligibility, allowance, seven- and eight-hour delays and comparison periods fixed. Refit from the censored inputs. Do not insert a price, shorten the history, tune the rule or count this result as passing the original hurdle.

## Could the trade records explain the clocks?

We pinned the three [daily trade archives](reserve/trades.json) against provider checksums before reading their contents. Use the [exchange field definitions](https://github.com/binance/binance-public-data#spot) and integer milliseconds. Compare the number of trades and the first, highest, lowest and final price in each affected minute with the transactions in its usual half-open 60-second window. Check base quantity, quote value and both taker-buy totals by summing the corresponding decimal fields. Repeat for the overlong intervals through their inclusive recorded end. Count trades in a reported overrun separately. Compare ordinary minutes from those same dates as a control.

These are two records from one provider. Agreement cannot establish the original arrival time of a message. Neither agreement nor disagreement changes the stop or supplies replacement data.
