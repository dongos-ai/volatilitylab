# Can six scheduled starts stand in for a full day?

We chose this historical diagnostic after seeing the main results and several trial outcomes. The [six forecast starts](pilot.md) had already been published. We wrote the design before computing the following rotation comparisons. There is no new prospective test, change to the trial or model selection.

## A fixed population and quantity

Use the original four markets, [fitted rules](protocol.md), horizons and common target dates. Keep the two periods separate. Take the mean Controls minus Reversal variance loss across four markets at each UTC start. Positive favours Reversal. The quantity to approximate is the equal-weight mean of these differences over all 24 hourly starts and included dates. Use QLIKE units throughout. Retain the official gaps, outcome boundaries and one-hour information delay. Do not rerun a regression at a different time.

Consider the starts 06, 07, 12, 13, 18 and 19 UTC and all 24 shifts obtained by adding a common number of hours modulo 24 **within each target date**. Only the hours at which we record a score change. All other observations remain available for model fitting and calibration. Each shift has equal weight. Compare the unshifted six-start mean, the minimum and maximum means, the number of positive means and the full-day mean. Include all four period and horizon combinations, irrespective of sign.

## Three possible ways to spend six observations per day

1. Draw one of the 24 shifts uniformly and repeat it on every date.
2. Draw a new uniform shift independently for each date.
3. Group the UTC calendar into consecutive 12-day blocks starting on the first day of each period. In each block toss a fair coin to choose even or odd shifts. Randomly permute the twelve shifts of that parity, without replacement, over the twelve dates. Use independent draws across blocks. Excluded dates still consume their slots. Truncate the final block to the available prefix. This balances the clock in complete blocks because each start hour appears three times.

Derive why twelve is the shortest cycle that makes every hour appear equally often with this pattern. For each design compute the exact root mean square distance of the sampled mean from the known full-day mean over its possible schedules. Use the finite population of recorded historical losses. Publish sufficient moments to reconstruct the calculations and check the formula against direct enumeration on small examples. Compare the moments with a separate calculation from the private forecasts.

No significance tests, power projections or optimal start times. Variation over schedules on one fixed history excludes uncertainty about new events, changing markets and data availability. The result will not be used to extend, pool or reweight the live record.
