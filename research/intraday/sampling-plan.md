# Does the minute boundary explain the AVAX forecast failure?

This is a post hoc measurement check. The [finding that motivated it](influence.md) is already public. We know about the timestamp cluster, the adjacent-return merge, the volume-weighted alternative and the refit failure. We fix the following calculations before inspecting the distribution over sampling offsets. Leave every existing forecast, label, test and decision intact. No new significance test or fitted model selection.

## Keep the entire hour

Use the [same pinned Binance spot trades](https://data.binance.vision/?prefix=data/spot/daily/trades/AVAXUSDT/) for 10 October 2025 and the same 59 monthly AVAXUSDT ZIPs as the influence check. Verify all 1,440 minutes against the trade archive. Use the previous minute close at the start of each UTC hour. Last price at a cut means the final transaction **strictly before** the cut, preserving exchange order within tied microseconds.

For each UTC hour [0,H) of the day and step Δ of 60 or 300 seconds, fix endpoints 0 and H and insert all cuts u + kΔ inside the hour. Vary u uniformly and continuously in [0,Δ). At u = 0 this recovers ordinary minute or five-minute realised variance. For positive offsets there are two shorter end intervals whose durations sum to one step. This keeps the hour fixed. Never let adjacent hours' trades enter the measurement.

For each offset calculate the sum of squared log increments across those cuts. Integrate the step function exactly using the distinct transaction timestamps modulo Δ. A phase interval carries weight proportional to its duration. Do not give each distinct result or each trade equal weight. Report the ordinary reading, mean, minimum, lower 5th, 50th and 95th percentiles and maximum. Use the smallest value at which the cumulative probability reaches the requested level. Also report the fraction exceeding the ordinary reading by more than a relative 1e−9. This tolerance avoids classifying numerical noise as a difference. These are summaries of alternative clocks on **one observed path**.

Verify the mean using a separate implementation. For tick log changes d_i at times t_i, each pair enters the same interval with probability max(1 − |t_i − t_j| / Δ, 0). Therefore the exact mean is the sum over all ordered pairs of d_i d_j times that weight. Cross-check both implementations with direct resampling on small paths, including simultaneous changes at different cuts. Keep raw prices, timestamps and individual trades out of the repository.

## Trace one measurement into one weekly fit

Study the already identified 21:00–22:00 UTC hour. For each method, refit at 12 October 2025 00:00 UTC and retain the same 4,320 training rows, same 168 forecasts and same evaluation labels as in the original [influence diagnostic](influence.md). Use Controls, Reversal, HAR and [restricted Controls](constraint.md).

Use the mean over one-minute offsets for this one hour. Vary two inputs independently to separate their effects.

1. **Labels.** Replace that hour's contribution to the six overlapping six-hour training outcomes.
2. **Variance predictors.** Replace that hour in the 1, 6, 24 and 168-hour rolling log-variance features wherever it appears, in training and evaluation. Leave all other features including the jump proxy on their original clock.

Show neither replacement, labels alone, predictors alone and both. Repeat the joint replacement at the 5th, 50th and 95th percentiles of one-minute offsets. Recompute standardisation and optimise each time. Compare the fitted weekly slope in original units and mean QLIKE across the 168 forecasts, the first 142 and the final 26 separately. Check the unchanged case against the previous refits.

This intervention isolates two numerical channels. It does not recreate a tradable recording process, re-time all predictors or link an offset change to an economic cause. The loss at mean variation need not equal the average loss across clocks. The other 23 hours give same-day context. They are not independent controls. No claim of unbiased integrated variance or external replication is intended.
