# A separate historical sensitivity after a failed clock check

The earlier-calendar cohort failed the source validation in the [published plan](https://github.com/dongos-ai/volatilitylab/blob/c557324016688fd709000348cd6e28284d2fa700/research/intraday/replication-plan.md). In each of four pinned files, one minute ends **before it starts**. The original allowance for a short bar explicitly required the closing time to be inside the minute. All four planned decisions for this cohort remain unresolved. The family size stays at eight. A claim of consistent improvement across both cohorts is unavailable, regardless of any result below.

This note follows inspection of timestamps in all 144 earlier-calendar archives. It precedes the calculation of any forecast comparison on this cohort. The source manifest for both cohorts has SHA-256 `086125935f963acfc6cac6f1452ba3bf8428a4b3fd697de67b6a629e877e193c`.

| Symbol | Start on 21 Dec 2020 UTC | Recorded end on the same date UTC |
|---|---|---|
| BTCUSDT | 14:09:00 | 13:47:20.521 |
| ETHUSDT | 14:08:00 | 13:47:20.528 |
| LTCUSDT | 14:08:00 | 13:47:21.253 |
| XRPUSDT | 14:08:00 | 13:47:21.656 |

The next recorded open in each file is 18:00 UTC. No assumption about why the clocks disagree is needed.

## One change for the descriptive rerun

Quarantine exactly the four rows above after validating their identities, ordered starts and remaining fields. Keep these slots as missing in the one-minute grid. Never move a bar to its reported end, invent an end, interpolate a price or carry a return across a gap. The original rules for other abbreviations still apply. Any other validation failure stops this calculation.

Keep every other feature, training window, maturity rule, calendar, horizon and instrument fixed. Publish the excluded dates, matched daily losses, aggregate and leave-one-market-out gains, and rotated comparison. Label all such results **exploratory**. Do not give them formal test decisions, adjust a threshold, discard another date or use this analysis to rescue one of the eight comparisons.
