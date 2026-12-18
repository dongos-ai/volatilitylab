# Does the AVAX failure transfer to another spot exchange?

We already know what happened to AVAXUSDT on Binance during the week after 10 October 2025. The original HAR forecast had a very large error. Is that a property of this event across markets or of the price series we measured? Before looking at the Bybit event history, we checked [filenames](https://public.bybit.com/spot/AVAXUSDT/), [public trade documentation](https://bybit-exchange.github.io/docs/v5/market/recent-trade) and a small file prefix from 8 March, outside this study. This is one selected incident. No independent event, new significance test, trade or causal claim.

## Freeze prices and clocks

Use spot AVAXUSDT only. Read the seven monthly Bybit trade archives for April through October 2025. Check the corresponding daily versions for 10–19 October inclusive against the monthly source. Publish the SHA-256 digests before estimating anything. These hashes identify what we downloaded. The directory lists no exchange checksums. The two packaging frequencies are from one provider. For Binance use the [existing pinned AVAX minute archives](replication/minutes.json).

Extract strictly positive transaction prices and exchange timestamps in milliseconds from Bybit. Do not interpret order identifiers, volume or trade direction. Reject malformed times or prices. Order by exchange time with file order breaking ties. Use every record. Check the overlapping daily and monthly files for the same timestamp and price observations with multiplicities. Require agreement on the selected last prices too. Report any disagreement and leave affected comparisons unresolved. Report time disorder, ties, gaps and endpoint coverage. Use only prints in the stated UTC interval. A complete file cannot establish feed completeness or simultaneous receipt at two venues.

Take the final print strictly before each fixed UTC cut, requiring it to fall in the immediately preceding bucket. On Binance use the last traded minute close in the bucket, with all provider minutes present. No carry across empty buckets, zero filling, interpolation or future backfill. An hour needs both endpoints and every internal cut. Its variation is the sum of squared log changes. The **five-minute grid** is primary. Also show one and fifteen minutes. The latter trades resolution for coverage. Keep all three outcomes, including no result when the clock is too sparse. On Bybit repeat with the first print at each final tied timestamp as a sensitivity to ordering. No choosing a winner across clocks.

## Same clock and forecast problem on each venue

Use the price-only [HAR model](protocol.md) with the same log link, standardisation, unpenalised intercept, 0.01 regularisation, grid and floors. The four predictors use log annualised trailing mean variation over 1, 6, 24 and 168 hours. Four calendar terms use target hour and weekday. Use the selected spacing for both inputs and targets. This exercise cannot validate the original order flow variables. The traded-bucket rule can exclude more observations than the earlier provider-bar design.

At F = 12 October 2025 00:00 UTC take the **same training rows** at both venues. Of the 4,320 candidate hourly cutoffs, keep only those with full inputs and six-hour outcomes on both venues. Each training label must end in (F − 4,320h, F]. Require at least 2,880 matched rows. Recompute the scaler on each venue's training history. Verify fitted log forecasts with an independently profiled likelihood. If a fit cannot be verified, leave the comparison unresolved.

Evaluate the 168 successive cutoffs beginning at F. Each label starts an hour after its cutoff. Use only cutoffs with full inputs and outcomes on both venues. Report the counts and mask even if there are no common cases. Compare mean QLIKE for the full week, the first 142 cutoffs while the 21:00 UTC shock hour remains in the weekly input, and the final 26. Report a simple trailing 24-hour mean on its own venue. Show each venue's event-hour variation, share of training variance in the six event labels, and weekly slope in original log units. Report the event share only if all six labels are present.

## Change one source at a time

For each spacing and ordering, compute all eight mean losses L(f, x, y) on identical rows. Each coordinate names Binance or Bybit.

- f supplies the fitted coefficients, including its training means and scales.
- x supplies the eight input values at each forecast origin.
- y supplies the evaluation variance used to score that forecast.

The two same-venue corners are the primary comparison. The other six are diagnostic substitutions. They involve no real-time cross-exchange execution assumption.

From the all-Binance corner switch to the all-Bybit corner in each of the six possible orders. For each coordinate average its signed incremental change across orders. These [Shapley contributions](https://doi.org/10.1515/9781400881970-018) must add to the change in loss. Report the minimum and maximum increment for each coordinate to expose interaction and dependence on ordering. Also show the decomposition on the two time subsets when they are nonempty. A negative contribution reduces loss when switching to Bybit.

Publish matched counts, eligibility, fitted diagnostics, loss aggregates and arithmetic checks without trading data. The source substitutions separate numerical channels within a selected week. They cannot establish which venue led prices or which prices were correct.
