# Does the pressure measure pick out a thin book?

The [forecast design](protocol.md) uses trades to estimate directional pressure. A high value might reflect informed trading, sparse liquidity or both. This separate descriptive diagnostic tests whether high-pressure shocks tend to start with wider spreads, less displayed value on the side being consumed, or a larger subsequent reversal. These choices were written after inspecting file headers, venue identifiers and sample rows, before computing this diagnostic. They add no tests to the forecast study's decision family.

## Reconstruction

- Use the [128 pinned gzip files](ticks.json) from [Tardis](https://docs.tardis.dev/downloadable-csv-files/data-types). There are 16 first days of calendar quarters in 2023–26, two instruments and two venues. The [Binance](https://docs.tardis.dev/historical-data-details/binance) spot pairs quote BTC and ETH in USDT. The [Kraken](https://docs.tardis.dev/historical-data-details/kraken) pairs quote them in USD. The identifier XBT/USD became BTC/USD in July 2026. Retain only aggregate statistics in Git.
- Work in microseconds on the receiver clock (`local_timestamp`). Use half-open UTC minutes. Preserve feed order among ties. Verify file hashes, metadata, fields, day boundaries, finite positive trade prices and sizes, taker sides and time order. Do not infer trade direction from price changes. A large gap can indicate an outage or quiet trading. A raw minute with no trades remains missing. Use only hours with all 60 minute closes and a prior minute close, so the first hour of each day drops out. Report this selection by venue.
- At each minute boundary sample the latest top-of-book update strictly before that instant. An update stamped exactly at the boundary belongs to the next interval. An empty side, nonpositive value, locked spread or crossed book invalidates that snapshot. Never substitute an earlier valid update for a later invalid one. Report missing, invalid and stale boundary counts separately. Primary maximum age is two seconds. Repeat at 0.5 and ten seconds.
- Sum event order flow imbalance over each minute as a diagnostic following [Cont, Kukanov and Stoikov](https://arxiv.org/abs/1011.6402). Add current bid size on a bid increase, subtract old size on a decrease, and take the difference at a tie. Reverse this logic on the ask. A move up in ask price adds the old ask size. Exclude the first event and transitions through invalid quotes. Report same-minute direction agreement on nonzero observed totals. This relationship uses overlapping information and has no prospective interpretation.

## Event and comparison

Compute the same shock mask, pressure `p` and five-minute clipped reversal `a` as in the [design](protocol.md) using last trades and local arrival times. The shock mask and scale depend on the complete hour. These are retrospective event labels. No tape measurements are used by the forecaster.

For an event minute starting at `t` use the strict prior quote at `t`. Measure opposing depth in quote currency at the best ask for positive shocks and the best bid for negative shocks. Use ask minus bid rounded to eight decimal places for spread ranks so a constant tick width cannot generate spurious rank variation from a changing midpoint. For reporting, express spread as 10,000 times width divided by midpoint. Keep the same opposing side at the end of the shock minute and five minutes later. Report median changes from pre-event spread in basis points and median percentage changes from pre-event depth.

Require valid snapshots at all three boundaries for matched comparisons. As a check on transaction-price bounce, repeat the clipped reversal calculation with the midpoint log return **over the five response minutes**, keeping the original trade-price shock denominator, sign and event set. Also restrict the two-second comparison to the first event in each non-overlapping six-minute window by skipping the following five minutes after a retained event, regardless of quote availability.

Calculate within-day Spearman correlations of `p` with pre-event spread, pre-event depth, trade reversal and midpoint reversal separately for each instrument and venue. Use average ranks at ties. Require at least eight matched shocks and variation in both quantities. Report missing correlations as unavailable. Equal-weight valid instrument-day correlations within each venue. For paired contrasts subtract Kraken from Binance only on the same asset and date when both correlations exist. Average asset differences within date, then average dates. Show the range from leaving out each date in turn. Medians of event measures are summarised by the median of contributing instrument-day medians.

No significance claim follows from event counts. Nearby shocks share responses, days are sparse, and the complete-hour rule selects more active markets. Quote updates reflect reconstructed top-of-book feeds, with different timestamps and batching across venues. Displayed depth at one level is a partial liquidity measure. USDT and USD are separate units. A descriptive association cannot identify causality or establish executable prices.

## Findings

**The pressure measure did not consistently select a thinner book.** On the primary two-second clock the mean within-day rank correlation of pressure with prior opposing depth was +0.035 on Binance and −0.011 on Kraken. The spread correlations were slightly negative on both venues. At the same time, net order flow pointed in the direction of the shock in 94.0% and 95.7% of matched events respectively. A strong relationship *during* the shock coexists with little evidence of unusually thin quotes *before* it.

[Rules as recorded before scoring](https://github.com/dongos-ai/volatilitylab/blob/792bcc94e7e44d2f86edf8b347c58c2ca18fb8cf/research/intraday/tape.md) · [Daily rows and aggregate results](evidence/tape.json) · [Streaming reducer](../../src/intraday/tape_feed.py) · [Alternate reconstruction](../../src/intraday/tape_audit.py)

### What survives the timing rules?

Each venue contributes 32 instrument-days, two assets on each of 16 dates. The first hour of each day has no prior close, leaving 736 possible hours per venue. Three Kraken instrument-days contribute no complete hour. The first quote boundary is missing by construction on every day. No locked, crossed or incomplete book messages occurred in the pinned files. Tests include all three cases.

| Observation | Binance | Kraken |
|---|---:|---:|
| Trades | 67,666,277 | 877,668 |
| Trades tied with the preceding arrival time | 17,049,146 | 364,012 |
| Quote updates | 17,627,774 | 19,143,703 |
| Quotes tied with the preceding arrival time | 0 | 138,711 |
| Minutes without a trade | 0 | 1,993 |
| Complete hours | 736 | 440 |
| Quote boundaries including midnight on both ends | 46,112 | 46,112 |
| Missing / invalid / older than two seconds | 32 / 0 / 38 | 32 / 0 / 6,202 |
| Qualifying shocks | 2,331 | 1,565 |
| Matched on all three boundaries | 2,328 (99.9%) | 1,253 (80.1%) |
| Positive pressure among matches | 2,176 | 1,041 |
| Flow and shock signs agree / nonzero observed flows | 2,188 / 2,328 | 1,199 / 1,253 |

The receiver clock matters most on Kraken. Tightening the limit to half a second leaves 455 matches, down from 1,253. Its pressure–depth correlation becomes more negative, but only 19 instrument-days contribute. The age rule changes both the mix of dates and which shocks qualify inside each date.

### Rank relationships with pressure

Each cell reports the mean Spearman correlation and the number of contributing instrument-days in parentheses. All matched shocks appear in the count, including those on days with fewer than eight usable pairs. Spread ranks often have no variation. Coding unavailable correlations as zero would give the spread comparison a misleadingly large sample.

| Venue | Quote age and sampling | Matched | Prior width | Prior depth | Trade reversal | Midpoint reversal |
|---|---|---:|---:|---:|---:|---:|
| Binance | **2 s** | 2,328 | −0.0296 (9) | +0.0348 (32) | −0.0452 (32) | −0.0469 (32) |
| Binance | 0.5 s | 2,121 | −0.0587 (8) | +0.0486 (32) | −0.0402 (32) | −0.0415 (32) |
| Binance | 10 s | 2,331 | −0.0296 (9) | +0.0350 (32) | −0.0458 (32) | −0.0475 (32) |
| Binance | 2 s, disjoint | 1,748 | +0.0608 (4) | +0.0154 (32) | −0.0466 (32) | −0.0493 (32) |
| Kraken | **2 s** | 1,253 | −0.0219 (20) | −0.0113 (26) | −0.0412 (26) | −0.0439 (26) |
| Kraken | 0.5 s | 455 | −0.0023 (11) | −0.1073 (19) | −0.1592 (19) | −0.1498 (19) |
| Kraken | 10 s | 1,555 | −0.0269 (20) | −0.0385 (26) | −0.0196 (26) | −0.0209 (26) |
| Kraken | 2 s, disjoint | 924 | −0.0276 (18) | +0.0094 (26) | −0.0778 (26) | −0.0838 (26) |

All eight trade-reversal correlations are negative. Replacing the response with midpoint returns preserves the sign. These are weak descriptive associations with a five-minute response to a retrospectively identified shock. They do not establish how the joint hourly feature predicts future variance.

### Why the paired comparison differs

The following contrasts use the same asset on the same date at both venues, then give each date equal weight. Subtracting the two overall venue means above would retain different observations and weights. For example, the primary trade-reversal means are less than 0.004 apart, while the matched comparison is −0.042. The spread contrast is especially fragile with just five common dates. The last column shows sensitivity to omitting one date, with no confidence level attached.

| Binance minus Kraken | Paired instrument-days | Dates | Difference | Leave-one-date-out range |
|---|---:|---:|---:|---:|
| Prior width | 5 | 5 | +0.0658 | +0.0102 to +0.0942 |
| Prior depth | 26 | 16 | +0.0626 | +0.0389 to +0.0910 |
| Trade reversal | 26 | 16 | −0.0419 | −0.0618 to −0.0050 |
| Midpoint reversal | 26 | 16 | −0.0429 | −0.0613 to −0.0039 |

### What happened to the displayed quote?

These are medians of instrument-day medians, conditional on the primary three-way match. Depth changes use the original opposing side at each time and the pre-shock value as denominator. A small denominator can produce a very large percentage change, particularly on Kraken. The best price can move, so these ratios cannot trace the replenishment of a particular queue. Both venues have absolute median spread changes below 0.00001 basis points at both response times.

| Measurement | Binance | Kraken |
|---|---:|---:|
| Pre-shock age, ms | 82.8 | 240.9 |
| Pre-shock width, basis points | 0.0258 | 0.0294 |
| Pre-shock opposing value | 67,387 USDT | 5,051 USD |
| Change by the end of the shock minute | +2.9% | +59.5% |
| Change five minutes later, relative to pre-shock value | +29.1% | +432.2% |
| Share of move undone, trade price | 16.9% | 11.0% |
| Share of move undone, midpoint | 16.5% | 7.4% |

### Reproduce and challenge the result

Run from the repository root. The offline check reads the aggregate packet and local definitions. It verifies the protocol prefix, code and source-manifest hashes, session identity, coverage, nested selections, metric ranges, daily reductions and paired summaries. A plausible but fabricated daily statistic could survive these checks if summaries and checksums were also changed. The two raw passes address that gap.

```bash
python scripts/tape.py verify
python scripts/tape.py replay --download --check --workers 2
python scripts/tape.py audit --workers 2
python -m pytest -q tests/test_intraday_tape*.py
```

The first raw pass downloads missing gzip files into `data_cache/intraday` (1,103,867,522 compressed bytes for the full sample). Pass `--cache PATH` to both raw commands to reuse a different cache. Only `--download` permits network access. All 128 files must match the pinned hashes. A changed or unavailable source prevents exact replication. To save a new aggregate packet, add `--out artifacts/tape.json` to the replay command. An existing file will never be overwritten.

- **Streaming replay.** Arrow reads blocks of four MiB. Per stream the reducer keeps the previous message, the current batch and a day of minute accumulators. Files are never concatenated. Ties retain arrival order across block boundaries. A second run with one worker and one MiB blocks produced the identical packet.
- **Separate implementation.** The audit uses pandas chunk aggregation and a backward as-of join excluding ties at the boundary. It computes shocks and responses with scalar formulas, checks ranks with SciPy and reconstructs the venue and date summaries through grouped tables. It shares the pinned input manifest and file-hash check with the streaming replay. This is implementation independence within the same project.
- **Numerics.** Counts must match exactly. Daily estimates are stored to ten decimal places. Streaming comparisons allow absolute error 2 × 10⁻¹⁰ or relative error 10⁻¹². The independent calculation uses 10⁻¹⁰ absolute and 10⁻¹² relative tolerance. The response computed by summing five log returns can otherwise split tied ranks through roundoff. When the last trade price exactly equals its shock-minute close the response is zero. If it equals the prior close the response is one. The independent calculation takes the log of the endpoint price ratio directly.
