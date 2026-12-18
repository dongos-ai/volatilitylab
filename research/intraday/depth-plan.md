# Does directional pressure pick out an unusually thin side just before a move?

The [quarter-start study](tape.md) found weak associations with opposing depth. Its three-quote rule selected on quote availability after the shock, and the shock itself used full-hour information. This follow-up asks one narrower question. **When a high-pressure move occurs, was the side approached by the move unusually thin relative to the other side, more so than it was five minutes earlier?**

These rules follow inspection of the original results. They precede access to the additional tapes. The original study, predictors and four forecast tests remain fixed. A successful result here would support one implication of a liquidity explanation, without establishing causation, forecast value or executable prices.

## Reserved observations

Use only 1 February, 1 May, 1 August and 1 November UTC in 2023, 2024, 2025 and 2026. These 16 dates exclude every January, April, July and October date in the original tape study. Use [Tardis trades and quotes](https://docs.tardis.dev/downloadable-csv-files/data-types) for BTC and ETH on [Binance spot](https://docs.tardis.dev/historical-data-details/binance) in USDT and [Kraken spot](https://docs.tardis.dev/historical-data-details/kraken) in USD. Kraken uses XBT/USD before 10 July 2026 and BTC/USD afterwards. That gives 64 instrument-days and 128 gzip files. The Binance minute-bar study covers these dates. Only the new event tapes are held out.

Publish the rules before fetching. Freeze a separate file manifest with SHA-256 hashes before computing outcomes. Do not substitute dates, venues or instruments. Report unavailable inputs and withhold a complete result if any required file cannot be validated. Publish aggregates only.

## Which moves qualify?

Follow the [existing feed rules](tape.md) for receiver times, half-open UTC minutes, arrival ties, trade direction and invalid states. Number minutes 0 through 1,439. Consider starts t from 61 through 1,434 inclusive. This leaves space on the calendar for a trailing baseline and for the post-event selection check. Require observed trades in every minute from t−61 through t. Never carry a trade price across an empty minute.

Let r be the log return from the last trade in t−1 to the last in t, V the quote-currency turnover in t and b twice the taker-buy share of V minus one. Let σ² be the mean squared minute return over t−60 through t−1, and M the mean turnover over those same 60 minutes. Keep r² > 4σ². Define

```text
s = sign(r)
p = max(0, s × b) × |r| / (|r| + σ × V / M)
```

Keep zero pressure and rank ties. The label and pressure are known at the end of t. Later prices, later quote availability and the rest of the hour cannot affect event eligibility. This trailing definition intentionally differs from the original retrospective label. No return direction is assumed known before the move.

## One event, two prior books

At u = t and u = t−5 minutes use the last received quote **strictly before** the boundary, at most two seconds old. Require positive, finite prices and sizes and bid below ask. A later invalid quote supersedes an earlier valid one. Use the same event sign s at both times. For each side, value is its best price times displayed size.

```text
L(u) = s × log(ask value at u / bid value at u)
```

For an up move this is log ask value over bid value. For a down move it is log bid value over ask value. Negative L means the opposing side is thinner. Taking the ratio removes common multiplicative depth fluctuations. Pairing the same event with its book five minutes earlier controls for slower intraday changes. This placebo can still capture persistent asymmetry. Neither step eliminates side-specific trends or news.

**Primary support** requires both prior snapshots. Eligibility is independent of subsequent quote availability. Report the counts of qualifying shocks, valid immediate quotes and valid pairs separately. For each venue, instrument, UTC date and direction, compute Spearman correlations on the identical paired events using average ranks at ties.

```text
R₀ = rank correlation of p with L(t)
R₅ = rank correlation of p with L(t−5)
C  = R₀ − R₅
```

The prediction is R₀ < 0 and C < 0. The older quote should have a weaker negative association. Its correlation need not be zero. A negative immediate relationship that is equally strong five minutes earlier fails the timing prediction.

## Weighting and decision

Require at least eight events and variation in p and both depth ratios within each direction. Otherwise leave the direction unavailable. Keep an instrument-day only when both directions qualify, giving up and down equal weight. Average available instruments equally within date, then dates equally within venue. Show support by instrument, both directions, individual dates and leave-one-date-out ranges. For the cross-venue comparison subtract Kraken from Binance on identical qualifying instrument-dates before averaging instruments within date and then dates. These dates share market conditions. The underlying shock minutes can differ by venue.

The proposed pattern must have **both** negative R₀ and negative C on **each** venue. Failure of either sign on either venue fails the replication screen. Require at least eight qualifying dates per venue and four per instrument on that venue. Below that support, report insufficient coverage. Flag any sign that changes when a date is omitted. These are descriptive criteria. The effective evidence comes from a small set of shared dates. No event-level significance tests or new forecast decisions follow.

## Two fixed checks

1. **Selection after the move.** Repeat on primary pairs that also have two-second valid quotes strictly before t+1 and t+6. Show the change in support and compare both sets of correlations on their common qualifying instrument-dates. This isolates how requiring later quote activity changes the sample.
2. **Clustering.** Start with the first eligible shock of the day and skip the next five minutes after each retained shock, across both directions and before any quote check. Repeat the primary calculation on this subset.

Report both checks even when sparse. Neither can replace the primary result. Do not tune the lag, age, pressure rule or minimum counts after seeing the new observations.
