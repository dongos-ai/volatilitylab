# Could we have seen the AVAX failure coming?

**The inputs looked unusual before the damaging refit. Knowing how to respond was harder.** The weekly-to-daily variance gap crossed its training maximum two hours before the 12 October 2025 refit. Switching to a trailing forecast on such warnings reduced six-hour forecast loss by 17.11% across eight markets. Omit 12–18 October across all eight and the same switch **increased** loss by 0.22%.

[Rules recorded before the replay](https://github.com/dongos-ai/volatilitylab/blob/5751fb8af31b8fa53cdf0f1c5cb7ae8ae5caa7b8/research/intraday/warning-plan.md) · [Failure diagnosis](influence.md) · [Alert spans](warning/episodes.json) · [Summary](warning/summary.json)

We designed this diagnostic after seeing the shock, the previous forecasts and the strong performance of Trailing that week. Only the information used to compute each warning is constrained to its historical cutoff. There is no fresh test sample here. The original models, planned tests and prospective records remain unchanged.

## What would have been visible?

At each cutoff use the same two features as Controls. Write $W$ and $D$ for the natural logs of mean hourly variance over the last 168 and 24 hours respectively. Each market's weekly refit sets three limits from the same rows used for training. For a six-hour target with a one-hour delay, the last eligible training cutoff is seven hours before refit. We never use a later target or update the limits between refits.

- **Gap** warns if $W-D$ exceeds its historical training maximum. Every convex combination of training inputs has a gap no larger than that maximum, because the difference is linear in the two features. A warning certifies extrapolation. Many other kinds of extrapolation can go undetected.
- **Levels** warns if $W$ is above its training maximum or $D$ is below its training minimum. This checks the two individual movements that widen the gap. Even a pair of individually ordinary values can produce an unprecedented difference.

For AVAX the Levels warning began at **22:00 UTC on 10 October**. Gap began at **22:00 UTC on 11 October**, when the shock rolled out of the daily window. Both were active at the first cutoff of the new fit at **00:00 UTC on 12 October** and remained active at all of its first 142 cutoffs. Of the final 26 cutoffs, Gap flagged six and Levels flagged none. The first forecast under that fit targeted 01:00 UTC.

## How often would a warning have helped?

We used the [same eight markets](replication.md), from January 2023 to November 2026. Of 274,560 scheduled starts, 273,200 had complete inputs. The original common calendar retained 272,832 cases for scoring. Forecast availability and alerts are computed before consulting that calendar. Runs are counted separately by market and broken by a missing hour. All warnings happened to fall on scored dates.

On each warning, substitute the existing 24-hour Trailing forecast for Controls. Everywhere else, keep Controls. A win means the substitution lowered QLIKE at that start. Saved and incurred losses are sums of positive and negative magnitudes in QLIKE units. The gain is their net difference divided by total Controls loss over **all** scored cases in the row. It measures forecast accuracy. No trade is simulated here.

| Rule and sample | Alerts | Runs | Wins | Saved | Incurred | Switched mean | Gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Gap, all | 2,041 | 84 | 1,281 | 20,438.19 | 410.30 | 0.355646 | +17.1091% |
| Gap, omit week | 1,188 | 78 | 666 | 154.72 | 367.54 | 0.356353 | −0.2205% |
| Gap, omit AVAX | 1,759 | 70 | 1,078 | 735.03 | 308.61 | 0.315522 | +0.5629% |
| Gap, before | 783 | 53 | 412 | 126.70 | 309.63 | 0.271689 | −0.3533% |
| Gap, later | 403 | 23 | 253 | 27.76 | 57.36 | 0.252639 | −0.1836% |
| Levels, all | 7,659 | 200 | 3,801 | 21,012.99 | 1,616.86 | 0.357962 | +16.5695% |
| Levels, omit week | 6,658 | 200 | 3,081 | 685.64 | 1,564.56 | 0.358806 | −0.9105% |
| Levels, omit AVAX | 6,739 | 178 | 3,296 | 1,243.55 | 1,384.67 | 0.317899 | −0.1863% |
| Levels, before | 4,966 | 135 | 2,378 | 608.81 | 782.03 | 0.271638 | −0.3346% |
| Levels, later | 1,429 | 55 | 675 | 73.17 | 239.70 | 0.254780 | −1.0328% |

The distinction between frequency and severity matters. Outside the suspect week, reacting to Gap helped on **666 of 1,188** warnings. The improvements saved 154.72 loss units, but the worse forecasts added 367.54. The seven dates accounted for 101.06% of the net benefit for Gap and 104.53% for Levels. Values above 100% are possible because losses elsewhere offset some of the savings.

We exclude **target starts** from 12 through 18 October across all eight markets when averaging losses. The shock on 10 October stays in the data and later training windows. A six-hour target that starts late on 11 October can still overlap the omitted dates. This measures how concentrated the gains were. It cannot show what would have happened without the shock.

Before covers January 2023 through September 2025. Later covers January through November 2026. The windows share market histories. The table below compares always using the named forecast on precisely the same cases.

| Sample | Scored | Controls | HAR | Trailing |
| --- | ---: | ---: | ---: | ---: |
| All | 272,832 | 0.429054 | 0.405240 | 0.448730 |
| Omit week | 271,488 | 0.355569 | 0.358048 | 0.449916 |
| Omit AVAX | 238,728 | 0.317308 | 0.317616 | 0.391370 |
| Before | 191,232 | 0.270732 | 0.270964 | 0.336417 |
| Later | 63,936 | 0.252176 | 0.253641 | 0.269061 |

## Why removing one market is insufficient

Gap improved the average in every market. Even leaving AVAX out, the pooled gain was +0.5629%. **A single market-wide episode can produce eight favourable signs.** The last two columns were added after the pooled comparison to show the common-date effect. They repeat the week omission within each market. Only BNB and TRX retained positive gains for Gap. No market retained a gain for Levels.

| Market | Gap | Levels | Gap outside week | Levels outside week |
| --- | ---: | ---: | ---: | ---: |
| ADA | +1.0103% | +0.4769% | −0.1674% | −0.7067% |
| ATOM | +1.2816% | +1.1148% | −0.3695% | −0.5369% |
| AVAX | +47.4505% | +47.2950% | −0.1443% | −0.4443% |
| BNB | +0.1099% | −1.9350% | +0.1108% | −2.3351% |
| DOGE | +0.2194% | −0.4792% | −0.3047% | −1.0050% |
| LINK | +0.7084% | +0.6100% | −0.4648% | −0.5709% |
| LTC | +0.5299% | −0.0069% | −0.4783% | −1.0194% |
| TRX | +0.0497% | −1.3305% | +0.0498% | −1.3336% |

These rules may be useful for identifying forecasts worth inspecting. This episode gives little basis for automatically replacing a forecast when the warning fires. A test on future dates would need to fix the rule and the response before observing those outcomes.

## Reproduce the diagnostic

The [offline check](../../scripts/early_warning.py) reconstructs counts, runs, signed loss arithmetic and denominators from the public warning spans and archived daily scores. Each pair `[a,b)` gives consecutive integer target hours relative to 00:00 UTC on 1 January 2023. Saved losses, incurred losses and win counts use four disjoint groups. They cover the pre-October period, the suspect week, the rest of 2025 from October and the 2026 sample.

Use the [historical replay](README.md#refit-the-historical-studies) with `--extensions` to populate the private cache. The commands with `--cache` read the 472 pinned monthly archives without network access.

```sh
python -I scripts/early_warning.py
python -I scripts/early_warning.py --cache data_cache/replication
python -I scripts/audit_warning.py --cache data_cache/replication
python -I scripts/audit_warning.py --cache data_cache/replication --refit
```

The first raw calculation rebuilds the model inputs, refits the regressions, compares all 68,208 six-hour market-day model losses with their recorded means and checks the fallback arithmetic. The [separate audit](../../scripts/audit_warning.py) uses minute closes, integer hour offsets and explicit maturity windows. It reproduced availability and both warning indicators at every scheduled start without fitting a model.

Add `--refit` for a second pass through the archives using the [profiled solver](independent-audit.md). It rebuilds both horizons, including the quantile histories required to determine eligible dates. On the release host the 17,120 fits produced the same 1,421 dates, 136,416 matching daily losses, and the same 64 win counts. The largest absolute differences were about 1.97 × 10⁻⁷ for daily losses and 1.33 × 10⁻⁷ across 128 sums of savings and costs. The check allows 10⁻⁸ plus 10⁻⁸ times the absolute reference value for each loss or sum. The two calculations share a specification and source data. Agreement cannot establish how a future intervention would perform.
