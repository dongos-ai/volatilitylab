# Two markets end early. Does the conclusion change?

**No.** Reversal increased six-hour forecast loss by 0.0303% across all twelve markets and by 0.0258% among the ten present at the end. The smaller percentage penalty is easy to misread. Keeping the original weights on dates makes Reversal look slightly worse when the two shorter series drop out.

[Plan](universe-plan.md) · [Data and dates](universe-sources.md) · [Daily scores](universe/daily.csv.gz) · [Estimates](universe/summary.json) · [Interactive comparison](https://dongos-ai.github.io/volatilitylab/#/intraday?section=universe)

## A selection rule that can keep disappearing markets

The first three panels used named survivors. Here we ranked all eligible USDT pairs by November 2022 spot quote volume, excluding the 18 pairs previously studied. We took the first 12 of 314 without replacement. The first two, BUSD and MATIC, have no minute data at the endpoint. We kept their earlier histories and did not follow renamed instruments.

| Public record on 16 December 2026 | UTC time on GitHub | Order |
| --- | --- | --- |
| [Selection and scoring rules](https://github.com/dongos-ai/volatilitylab/commit/cd8fca55a3eb8a95fc6e50d5c871a580db9e3d81) | [08:27:12](https://github.com/dongos-ai/volatilitylab/actions/runs/49753394225) | Before ranking |
| [Directory, candidates and ranking](https://github.com/dongos-ai/volatilitylab/commit/647c4dab54169057c5f2764d1225f0b4f916cedd) | [08:33:09](https://github.com/dongos-ai/volatilitylab/actions/runs/49754402322) | Before fitting |
| [631 minute archives and 77 absent months](https://github.com/dongos-ai/volatilitylab/commit/5569483b76385491c5f42431bbaf0af36d3784cd) | [08:38:25](https://github.com/dongos-ai/volatilitylab/actions/runs/49755303187) | Before fitting |

GitHub times document publication. This is a retrospective sensitivity analysis. The archive we can recover today need not contain the listings visible in 2022. One [November ZIP](universe-sources.md#what-the-dates-can-tell-us), at rank 314, carries a January 2023 modification date. We already knew about the October 2025 shock and selected the method after seeing results on other assets. No new significance claims.

## Keep the forecasts fixed

Each row below gives equal weight to each scored **market-day**. A market needs all 24 starts and all five point forecasts on that UTC date. The filter then keeps tickers with a full bar at 23:59 UTC on 30 November 2026. ALGO, CHZ, MASK and TWT qualify with zero trades in that minute. Only the aggregation uses endpoint status. Loss reduction is 100 times the benchmark-minus-candidate mean gap divided by the mean benchmark loss. Positive favours the candidate.

| Sample | Dates | Market-days | Starts | Reversal vs Controls | Rotated vs Controls | Restricted vs Controls | Restricted vs HAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All 12 | 1,421 | 15,087 | 362,088 | −0.0303% | −0.0485% | +1.7611% | +2.9921% |
| Ten at endpoint | 1,421 | 14,138 | 339,312 | −0.0258% | −0.0472% | +1.8250% | +3.1580% |
| BUSD and MATIC | 609 | 949 | 22,776 | −0.1484% | −0.0832% | +0.0759% | −1.5109% |
| All 12 except 10–18 Oct 2025 | 1,412 | 14,997 | 359,928 | −0.0866% | −0.0543% | +0.3444% | +0.2340% |

Controls averages 0.356672 QLIKE in the full sample and 0.366706 among the ten. This denominator matters. For the Rotated placebo, the absolute gap becomes slightly more negative (−0.000173029 to −0.000173066) while its percentage looks better.

### Market composition and date weights work in opposite directions

A market-day gap is Controls loss minus Reversal loss. On each date with any endpoint scores, replace the daily mean over all available markets with the mean over the endpoint group only. First weight dates by the original number of eligible markets. Then change these weights to the number of eligible endpoint markets.

| Step | Mean QLIKE gap | Change |
| --- | ---: | ---: |
| A. All eligible market-days | −0.000107977 | |
| A on dates shared with the endpoint sample | −0.000107977 | 0 |
| Endpoint tickers at original date weights | −0.000115957 | −0.000007980 |
| B. Endpoint tickers at their own date weights | −0.000094587 | +0.000021369 |

The changes sum to **+0.000013389**. The 812 dates without either short series rise from 53.82% to 57.43% of the weight. Reversal did better on those dates. Applying the filter changes the apparent effect even though no fit, score or date is replaced.

## Market and year sensitivity

| November rank | Market | Scored days | Reversal vs Controls on this market | After omitting this market from all 12 |
| ---: | --- | ---: | ---: | ---: |
| 1 | BUSD | 340 | −0.8380% | −0.0278% |
| 2 | MATIC | 609 | −0.0844% | −0.0284% |
| 3 | CHZ | 1,421 | −0.0637% | −0.0273% |
| 4 | MASK | 1,421 | −0.0630% | −0.0268% |
| 5 | SHIB | 1,413 | +0.0991% | −0.0369% |
| 6 | APT | 1,357 | −0.0117% | −0.0319% |
| 7 | TWT | 1,421 | −0.0784% | −0.0265% |
| 8 | EUR | 1,421 | −0.1466% | −0.0044% |
| 9 | APE | 1,421 | +0.1948% | −0.0598% |
| 10 | DYDX | 1,421 | −0.0470% | −0.0275% |
| 11 | ALGO | 1,421 | −0.0587% | −0.0284% |
| 12 | OP | 1,421 | +0.0300% | −0.0358% |

Only three markets favour Reversal. Every planned single omission leaves a negative gap. BUSD has the worst percentage, but EUR accounts for the largest summed loss increase. APE supplies the largest offsetting improvement. As a further exploratory check, omitting EUR from the ten endpoint markets instead gives +0.0023%. Small changes in which markets count can matter.

| Year | Market-days | Reversal vs Controls | Restricted vs Controls | Restricted vs HAR |
| --- | ---: | ---: | ---: | ---: |
| 2023 | 4,195 | −0.1307% | +0.1185% | −0.8499% |
| 2024 | 3,912 | −0.0940% | +1.0166% | +0.0885% |
| 2025 | 3,650 | +0.0994% | +3.9824% | +7.8281% |
| Jan–Nov 2026 | 3,330 | −0.0897% | +0.0700% | +1.1544% |

[Restricted Controls](constraint.md) improved on Controls in all twelve markets and HAR in seven. Its pooled advantage over both survives the planned October omission. However, 10–18 October alone supplies **85.10%** of the summed improvement against Controls and **94.12%** against HAR. These shares use sums of absolute-unit loss differences with signs intact. DYDX contributes 41.84% of the total improvement over Controls. The very same event already influenced the study design. These results do not overturn the failed pre-shock test.

## Coverage and reproduction

Of 27,543,855 valid minutes, 1,585,648 reported zero trades. Each pair had one abbreviated minute on 24 March 2023, treated as missing. We scheduled 2,472 weekly refits and completed 2,208 with at least 2,880 eligible training rows. Of 17,160 market-days, 2,073 were excluded. In order of first applicable reason, 12 crossed the end boundary, 2,004 lacked features, 56 lacked an eligible fit and one lacked part of its target.

- BUSD’s last minute at 04:59 UTC on 15 December 2023 completes the 23:00 start on the previous day exactly.
- MATIC stops at 02:59 UTC on 10 September 2024. Two starts on 9 September lack outcomes, leaving 8 September as the final scored date.
- APT had 2,770 training rows on 26 February 2023 and 2,938 on 5 March. The new fit serves starts from 01:00 that day. Its first complete date is 6 March.
- SHIB’s missing minute on 15 February 2023 at 20:11 UTC rules out 15–22 February.

A missing observation can hide the outcome we want to predict. We cannot infer a delisting, liquidation price or trading return from an archive gap. Overlapping horizons and common shocks make the starts dependent.

```sh
# Review the frozen ranking, rebuild exclusions from minute gaps and repeat every comparison.
python -I scripts/universe.py verify

# Fetch about 899 MB of inputs into a private cache and refit.
python -I scripts/universe.py replay --download --check

# Repeat from a populated cache with network access disabled.
python -I scripts/universe.py replay --check
```

The [forecast implementation](../../src/intraday/universe_fit.py) and [coverage audit](../../src/intraday/universe_calendar.py) compute eligibility separately. An additional internal reconstruction from the raw clocks matched all 2,472 training counts and 17,160 daily flags. A separate reader of the published losses agreed on all 32 groups and the decomposition to within 4 × 10⁻¹⁴ percentage points on relative comparisons. These checks were performed within this project.
