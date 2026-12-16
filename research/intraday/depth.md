# Is the opposing side unusually thin just before a move?

**The relative-depth comparison met the two planned sign conditions on both venues.** Among large moves in the same direction, stronger pressure tended to coincide with a smaller opposing side relative to the other side of the book. Moving the measurement five minutes earlier largely removed that relationship. The average timing contrasts were −0.0833 on Binance and −0.1267 on Kraken, in rank-correlation units.

[Plan before retrieval](https://github.com/dongos-ai/volatilitylab/blob/9f1cc1518de8e53ac633ab290a73fb21284524ba/research/intraday/depth-plan.md) · [Archive hashes before scoring](https://github.com/dongos-ai/volatilitylab/blob/0fadbb3979d6ef1b4fb5fde1356b018d8c556bdf/research/intraday/depth/ticks.json) · [Daily results](depth/summary.json) · [Estimator](../../src/intraday/depth.py) · [Independent calculation](../../src/intraday/depth_audit.py)

The [original quarter-start comparison](tape.md) found little association with absolute opposing value. It required fresh quotes after a shock and used the full hour to label that shock. We changed the question, clock and sample together for this follow-up. A ratio can fall because the opposing side shrinks, because the other side grows or because both change. These results cannot establish that a specific change to the design explains the difference between studies.

## A prior book and a five-minute placebo

For a price rise the opposing side is the best ask. For a fall it is the best bid. Divide displayed value at that price by value at the other best price and take the log. Both snapshots use the same direction, learned only when the move ends. Match the last quote received strictly before the minute and the last one strictly before the boundary five minutes earlier. Both must be no more than two seconds old. The primary sample has no requirement on subsequent quotes.

We use the [fixed trailing rule](depth-plan.md) for pressure and large moves. The baseline uses only the preceding 60 minute returns and turnovers. Pressure increases with aligned taker flow and return magnitude relative to trading activity. Its value can be zero. Within each instrument, date, venue and direction, rank pressure and the two book measures on identical events. R₀ is the correlation with immediate relative depth, R₅ with the older book and C = R₀ − R₅. C is a difference of Spearman correlations. Close timing and the ratio reduce exposure to slow fluctuations in overall depth. Trends in the two sides can still differ.

| Venue | Qualifying instrument-days | Dates | R₀ | R₅ | C | C when one date is omitted |
|---|---:|---:|---:|---:|---:|---:|
| Binance USDT | 32 | 16 | −0.0856 | −0.0023 | −0.0833 | −0.0997 to −0.0700 |
| Kraken USD | 24 | 16 | −0.1155 | +0.0112 | −0.1267 | −0.1521 to −0.0975 |

Omitting any one date preserves the negative immediate and timing signs. R₀ ranges from −0.0973 to −0.0780 on Binance and −0.1305 to −0.0967 on Kraken. The Binance placebo changes sign under six omissions, spanning −0.0145 to +0.0076. The Kraken placebo ranges from +0.0006 to +0.0221. The ranges measure sensitivity to individual dates. No confidence level is attached.

## Which observations counted?

Each venue contributes 16 first-of-month dates across BTC and ETH from February, May, August and November 2023–26. These trade and quote files were reserved for the follow-up. Binance minute bars for the same dates had already appeared in the broader forecast study. All 128 compressed inputs passed their hashes.

| Measurement | Binance | Kraken |
|---|---:|---:|
| Trades | 83,788,241 | 951,467 |
| Quotes | 18,401,572 | 21,237,483 |
| Minutes without trades | 70 | 2,049 |
| Large moves with complete trailing history | 2,622 | 1,860 |
| Fresh immediate book | 2,617 | 1,717 |
| Both prior books available | 2,612 | 1,533 |
| Events in qualifying instrument-days | 2,612 | 1,451 |

Both directions must have eight or more paired observations and variation in pressure and both relative depths. Of 4,145 matched events, 4,063 enter the summaries. The remaining 82 lie on Kraken ETH days without sufficient two-sided support. All 70 empty Binance trade minutes are on 1 May 2023, 35 per instrument. The files alone do not distinguish quiet trading from a feed gap. No prices are filled across empty minutes.

Give directions equal weight within each instrument-day, instruments equal weight within each date and dates equal weight within each venue. The decision requires at least eight dates on each venue and four dates per instrument there. Both venues meet the coverage rule. Each direction below uses the same qualifying instrument-days as the venue mean. Weekly or event-level sample sizes play no part in the sign rule.

| Venue | Subset | Support | R₀ | R₅ | C |
|---|---|---:|---:|---:|---:|
| Binance | BTC | 16 dates | −0.1052 | −0.0183 | −0.0869 |
| Binance | ETH | 16 dates | −0.0661 | +0.0136 | −0.0797 |
| Binance | Up | 1,308 events | −0.0984 | −0.0020 | −0.0964 |
| Binance | Down | 1,304 events | −0.0728 | −0.0026 | −0.0702 |
| Kraken | BTC | 16 dates | −0.1178 | +0.0095 | −0.1273 |
| Kraken | ETH | 8 dates | −0.0888 | +0.0178 | −0.1066 |
| Kraken | Up | 720 events | −0.1467 | +0.0296 | −0.1763 |
| Kraken | Down | 731 events | −0.0843 | −0.0072 | −0.0770 |

## Two checks on the sign pattern

| Venue | Rule | Matched | Included | Instrument-days | R₀ | R₅ | C |
|---|---|---:|---:|---:|---:|---:|---:|
| Binance | Also require two later quotes | 2,603 | 2,603 | 32 | −0.0849 | −0.0032 | −0.0817 |
| Kraken | Also require two later quotes | 1,364 | 1,294 | 24 | −0.0979 | −0.0109 | −0.0870 |
| Binance | Disjoint windows | 1,764 | 1,764 | 32 | −0.0753 | +0.0039 | −0.0792 |
| Kraken | Disjoint windows | 981 | 886 | 22 | −0.1003 | −0.0019 | −0.0984 |

- **Later quotes.** Also requiring fresh states at the end of the move and five minutes later leaves the same instrument-days but changes which events qualify. Relative to the primary sample, R₀, R₅ and C shift by +0.0008, −0.0009 and +0.0016 on Binance, and by +0.0176, −0.0221 and +0.0397 on Kraken. The Kraken effect is sensitive to this selection.
- **Disjoint windows.** Skipping five minutes after each retained shock, before checking quotes, preserves the venue signs. The pattern is less uniform within assets. Kraken ETH has **positive** immediate correlation +0.0217 on its six remaining dates, with R₅ +0.0585 and C −0.0368. Spacing the shocks does not remove dependence in trailing windows.

On the 24 common instrument-days, subtracting Kraken from Binance before averaging by date gives +0.0079 for R₀, −0.0260 for R₅ and +0.0339 for C. The C difference ranges from −0.0098 to +0.0620 under date omission. Requiring later quotes reduces the paired C difference to −0.0050. Disjoint windows give +0.0052 on 22 common instrument-days. **The ordering of venues is fragile.** Even on the same dates and assets, the underlying shocks can occur at different times.

## Individual dates

Binance includes both assets on each date. Kraken includes BTC on every date and ETH where marked. The primary timing contrast is negative on 12 of 16 Binance dates and 11 of 16 Kraken dates. The date table illustrates the variation behind those means.

| UTC date | Kraken ETH | Binance R₀ | Binance R₅ | Binance C | Kraken R₀ | Kraken R₅ | Kraken C |
|---|---|---:|---:|---:|---:|---:|---:|
| 2023-02-01 | No | −0.0890 | +0.0722 | −0.1612 | +0.0614 | +0.0706 | −0.0092 |
| 2023-05-01 | No | −0.0922 | −0.0067 | −0.0856 | −0.1744 | +0.0242 | −0.1986 |
| 2023-08-01 | No | −0.1054 | −0.0775 | −0.0279 | −0.1112 | −0.0543 | −0.0569 |
| 2023-11-01 | Yes | −0.0516 | −0.0330 | −0.0186 | −0.0792 | −0.1217 | +0.0425 |
| 2024-02-01 | No | −0.1538 | +0.0345 | −0.1883 | −0.3379 | −0.0267 | −0.3113 |
| 2024-05-01 | Yes | −0.0791 | +0.0550 | −0.1341 | +0.1025 | −0.1522 | +0.2547 |
| 2024-08-01 | Yes | −0.0727 | −0.0808 | +0.0081 | −0.2065 | +0.0061 | −0.2127 |
| 2024-11-01 | Yes | +0.0140 | −0.1111 | +0.1251 | −0.3970 | +0.1670 | −0.5640 |
| 2025-02-01 | No | −0.1763 | −0.1510 | −0.0253 | −0.0987 | −0.0268 | −0.0719 |
| 2025-05-01 | No | −0.1757 | −0.0897 | −0.0860 | −0.2738 | +0.0213 | −0.2951 |
| 2025-08-01 | Yes | +0.0898 | −0.0729 | +0.1627 | −0.0348 | +0.0701 | −0.1049 |
| 2025-11-01 | No | −0.0791 | +0.1810 | −0.2601 | −0.1257 | +0.1454 | −0.2711 |
| 2026-02-01 | Yes | −0.1266 | −0.0168 | −0.1098 | −0.1735 | +0.1700 | −0.3435 |
| 2026-05-01 | Yes | +0.0384 | +0.0309 | +0.0075 | −0.0692 | −0.1002 | +0.0310 |
| 2026-08-01 | No | −0.2005 | +0.0827 | −0.2833 | −0.0395 | −0.0901 | +0.0506 |
| 2026-11-01 | Yes | −0.1103 | +0.1459 | −0.2562 | +0.1095 | +0.0761 | +0.0334 |

Only 16 dates contribute to each venue estimate, with the two assets and venues exposed to common conditions. The receiver clock can differ across feeds. A top-of-book snapshot gives no fill guarantee and omits deeper price levels. Conditioning on the direction and size of a subsequent move makes this a retrospective diagnostic. It does not establish which side caused a move, show that the move was predictable, or turn the hourly forecast comparison into a positive result.

## Reproduction

Use the locked Python environment from the repository root. The first command checks the recorded protocol, source and code hashes, complete date coverage, nested selection counts, support requirements, grouped results and sign rule without market data. The remaining data commands read the original files. Only `--download` permits network access.

```bash
python scripts/depth.py verify
python scripts/depth.py replay --download --check --cache data_cache/intraday/depth
python scripts/depth.py audit --cache data_cache/intraday/depth
python -m pytest -q tests/test_intraday_depth*.py
```

The [reserved manifest](depth/ticks.json) covers 1,322,639,327 compressed bytes. Use `--workers 1` to reduce concurrency from two and `--out artifacts/depth.json` with replay to write a new packet. Existing files are protected. A missing or revised source prevents a complete replay.

The streaming pass uses Arrow batches and exact integer products of doubled, centered average ranks. The [second implementation](../../src/intraday/depth_audit.py) reads the pinned files in pandas chunks, joins strict prior quotes, computes the trailing rule minute by minute and checks correlations using SciPy on unlogged opposing-to-own value ratios. Logarithms preserve rank. It also checks daily, selection and paired-venue aggregates using grouped tables. Both implementations agree on all counts and on estimates to 10⁻¹⁰ absolute tolerance. This is a second calculation inside the project, with shared files and definitions.
