# Why one AVAX week drives the apparent six-hour gain

[Held-out results](replication.md) · [Diagnostic aggregates](influence/summary.json) · [Replay](../../scripts/influence.py) · [Calculations](../../src/intraday/influence.py)

**Post hoc diagnostic.** We investigated this week after seeing its losses. Across 272,832 held-out six-hour cases, Reversal reduced mean QLIKE by 1.32% relative to Controls. AVAX on 12–18 October 2025 contributed **98.79% of the signed difference**. Both fitted models failed badly that week. Controls averaged 117.050, Reversal 107.954 and the trailing baseline 0.214. These dates rank first in both Controls loss and signed improvement among 1,616 complete Sunday–Saturday market weeks. The highest Controls loss for another market that week was 1.167.

## Six overlapping labels changed the fit

One hour of large AVAX moves on 10 October, 21:00–22:00 UTC, appeared in six overlapping targets. Their starts were 16:00 through 21:00, with final maturity at 03:00 on 11 October. All six were known at the scheduled 12 October 00:00 refit. They provided **76.84% of the sum of the 4,320 training variances**. This share describes the labels. The fitted objective also depends on the predictions.

We refit each model with its original features and penalty. One diagnostic removes those six training rows together. A placebo removes the same six hours exactly one week earlier. Each refit learns its own standardisation. The minute history, forecast dates and all evaluation labels remain identical. The published tests retain every row.

| Model and training rows | Slope on log 168-hour variance | Mean QLIKE over 168 starts | First 142 | Final 26 |
|---|---:|---:|---:|---:|
| Controls, all 4,320 | −1.1580 | 117.0521 | 138.4485 | 0.1954 |
| Controls, omit six event labels | −0.0019 | 0.2588 | 0.2799 | 0.1435 |
| Controls, omit six placebo labels | −1.1530 | 114.6050 | 135.5530 | 0.1964 |
| Reversal, all 4,320 | −1.1381 | 107.9564 | 127.6854 | 0.2058 |
| Reversal, omit six event labels | −0.0017 | 0.2584 | 0.2794 | 0.1437 |
| Reversal, omit six placebo labels | −1.1332 | 105.7791 | 125.1092 | 0.2068 |

The omitted rows diagnose influence. Selecting them after seeing the event gives no evidence that deleting large labels would improve a real forecast. The original full-fit Hessian condition numbers were 44.50 and 44.70, with maximum absolute gradients below 6 × 10⁻¹². [A second solver](independent-audit.md) agreed on the full fits within 2 × 10⁻¹¹ log-variance units.

## Why the error persisted

For Controls the weekly slope in original log-variance units moved from +0.1595 at the preceding refit to −1.1580. By 12 October the shock had left the 24-hour feature but remained in the 168-hour feature. The difference between the two log means, weekly minus daily, had a **training maximum of 1.214**. For the next 142 forecast origins it ranged from **3.149 to 4.308**. The weekly feature alone contributed −5.189 to average fitted log variance relative to its training mean. This is extrapolation into a combination of features absent from training.

At the 17 October 22:00 cutoff, the shock left the weekly window. The forecast variance rose 55.50× for Controls and 44.99× for Reversal from the preceding cutoff, with the coefficients unchanged. Other features also updated. The final 26 forecasts had much smaller losses.

**Why the percentages differ.** The seven UTC dates cover target starts from 12 October 00:00 through 18 October 23:00. Because inputs stop one hour before the target, the table's refit instead covers starts from 12 October 01:00 through 19 October 00:00. Its 142 exposed starts end on 17 October at 22:00. They account for 98.80% of the full signed difference. Both shares divide the subset's sum of Controls minus Reversal losses by the same signed sum across all eight markets. Offsetting losses can put such shares outside 0–100%.

## Did a faulty candle cause the shock?

The [Binance spot trade archive](https://data.binance.vision/?prefix=data/spot/daily/trades/AVAXUSDT/) for 10 October contains 1,222,436 consecutive trade identifiers in nondecreasing exchange time. Rebuilding all 1,440 bars in archive order reproduced the open, high, low, close and trade count exactly. Volumes and taker amounts matched within rounding tolerance. The shock hour contained 399,557 trades, with at least 1,494 each minute.

The last exchange timestamp before 21:25 grouped **3,391 buyer-initiated fills at 953 distinct nondecreasing prices**, about 266,299 USDT in total. The next trade arrived 108.901 ms later at a price 35.97% lower. A shared timestamp cannot identify a parent order or establish how much depth was available. The two archives come from the same provider.

The minute close at that boundary matters. Combining the adjacent log returns into one two-minute return reduces the hour's sum of squares by 37.63%. Using minute volume-weighted average prices throughout the hour gives 58.11% of the close-based variation. These arithmetic checks leave the original inputs untouched. The archive supports a large shock with material sensitivity to sampling.

## Replay

The first command checks source hashes, summary integrity, the signed denominator, calendar alignment and arithmetic without fetching market data. The second explicitly retrieves missing [Binance public archives](https://github.com/binance/binance-public-data) and verifies the daily trade checksum and the 59 monthly AVAX hashes. Omit `--download` to require a prefilled cache. Use `--trades DIR` for a separate daily ZIP and checksum location. Both commands need only NumPy and pandas in the Python environment.

```sh
python scripts/influence.py verify
python scripts/influence.py replay --cache data_cache/replication --download --check
```

The [tests](../../tests/test_intraday_influence.py) exercise label maturity, future-label perturbations, tied timestamps, damaged trade records and inconsistent aggregate summaries. The aggregate JSON SHA-256 is `aa71ffd31311ccfc086695a52aa4a2c3dcd94b3e3915003871246e3a1922b1e3`.
