# Would six start times represent a full day?

**Moving the six starts by one hour reversed the ranking.** At a one-hour horizon in 2023–25, Reversal had lower historical loss at the six UTC starts used in our timing trial. Controls had lower loss at the six starts one hour later. The models, price observations and scoring dates stayed fixed.

[Shift the hours in the explorer](https://dongos-ai.github.io/volatilitylab/#/intraday?section=methods) · [Design recorded before the rotation comparison](https://github.com/dongos-ai/volatilitylab/blob/fd5fa75037158e9ebd6e31f4bef66d2e9dfacad3/research/intraday/schedule-plan.md) · [Public calculations](schedule.json)

We chose this diagnostic after inspecting the historical study and some trial outcomes. All figures below use historical forecasts only. The [December trial](pilot.md) tests publication and settlement. None of its losses enter this comparison.

## Same forecasts, different hours

On each complete UTC date average the variance loss of Controls minus that of Reversal across BTC, ETH, SOL and XRP at each target start. Positive favours Reversal. The full-day result gives each of the 24 starts equal weight.

Take the original six hours, **06, 07, 12, 13, 18 and 19 UTC**. Add the same offset to each, wrapping within the same date. Repeat that choice on every included date. The first period contains 1,079 dates and the second 333. The models still update from all eligible inputs and mature outcomes. Only which predictions we score changes.

| Period | Hours ahead | Full day | Original six | One hour later | Lowest | Highest | Positive shifts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2023–25 | 1 | +0.0008296 | +0.0010110 | −0.0007399 | −0.0020296 | +0.0034508 | 16/24 |
| 2023–25 | 6 | −0.0000650 | −0.0006641 | −0.0004772 | −0.0006641 | +0.0007109 | 12/24 |
| 2026 | 1 | +0.0000317 | +0.0001420 | +0.0003400 | −0.0007664 | +0.0009882 | 14/24 |
| 2026 | 6 | −0.0001565 | −0.0000743 | −0.0002895 | −0.0005665 | +0.0001384 | 4/24 |

All entries except the last column are mean QLIKE differences. The 2026 period ends in November. Every row contains both signs. The original six starts give the **lowest** six-hour difference among the 24 shifts in 2023–25. Shifts share observations, so the counts cannot be treated as independent votes.

## How many days would balance the hours?

With six starts a day it seems that four days might suffice. The shape of the schedule prevents it.

1. On $D$ dates we have $6D$ starts. Giving each of 24 hours the same count requires $D$ to be a multiple of four.
2. Group the 24 hours by their remainder on division by six. For example, 00, 06, 12 and 18 form one group. Each shifted schedule contributes three starts to each of two groups. With equal coverage each group must have exactly $D$ starts, so $D$ must also be a multiple of three.
3. **Twelve dates suffice.** Use each of the twelve even shifts once. Each hour appears three times, since exactly three of the original six starts share its parity. The twelve odd shifts work too.

This balances the clock across a complete cycle. It cannot balance the timing of rare shocks.

## How much can the measurement move?

Hold this history fixed. Suppose we can observe only six starts per date. Compare three ways to choose the shift.

- **Fixed** draws a uniform shift once and reuses it.
- **Independent** draws a fresh uniform shift each date.
- **Balanced** splits the calendar into consecutive 12-day blocks from the start of each period. In each block a fair coin selects even or odd shifts. Assign those twelve shifts to dates in random order without replacement. Gaps consume slots and the last block stops at the period boundary.

All three give the full-day mean in expectation over schedules. For any one date, every hour has a one-in-four chance of inclusion. Even conditional on a block’s chosen parity this probability stays the same. The table reports the root mean squared distance from the full-day result across possible schedules, in QLIKE units.

| Period | Horizon | Fixed | Independent | Balanced |
| --- | ---: | ---: | ---: | ---: |
| 2023–25 | 1 | 0.0013141 | 0.0017648 | 0.0017664 |
| 2023–25 | 6 | 0.0003663 | 0.0003057 | 0.0003064 |
| 2026 | 1 | 0.0004575 | 0.0004344 | 0.0004292 |
| 2026 | 6 | 0.0001611 | 0.0001949 | 0.0001946 |

In every cell that distance exceeds the absolute full-day difference. Balancing can remove a stable hour-of-day effect. When differences on successive dates offset each other, reusing a shift can instead make the errors cancel. No scheme has the lowest error in every row. These numbers measure the choice of hours on this one history. They give no confidence interval for future performance.

## Calculate the errors without simulating schedules

For date $d$ and shift $s$, let $e_{ds}$ be the six-start difference minus the full-day difference on that date. On excluded dates set the **contribution** to zero and leave the date out of the count $N$. From [three arrays](schedule.json) indexed by shift, form

$$
S_s=\sum_d e_{ds}, \qquad Q_s=\sum_d e_{ds}^2,\qquad B_s=\sum_{\text{blocks }b}\left(\sum_{d\in b} e_{ds}\right)^2.
$$

The fixed-shift mean equals the full-day mean plus $S_s/N$. For each design, average the following expression over all 24 shifts, divide by $N^2$, then take a square root.

| Design | Expression to average |
| --- | --- |
| Fixed | $S_s^2$ |
| Independent | $Q_s$ |
| Balanced | $(12 Q_s-B_s)/11$ |

For the last line, take two distinct dates in a block. Given the first shift, the second is equally likely to be any of the other eleven shifts of the same parity. Errors on the second date sum to zero over its twelve possible shifts of that parity. Its conditional expected error is therefore minus one eleventh of its error at the first shift. Expanding the squared block sum gives $Q_s-(B_s-Q_s)/11$ after averaging. Separate blocks are independent.

## Reproduce

```sh
python -I scripts/observation_schedule.py
python -I scripts/observation_schedule.py --panel PATH_TO_RUN/panel
python -I scripts/audit_schedule.py --cache data_cache/intraday
python -m pytest -q tests/test_observation_schedule.py
```

The [first calculation](../../scripts/observation_schedule.py) verifies the released moments and full-day means using NumPy and pandas. The second requires the eight private forecast files from a [historical run](README.md#refit-the-historical-studies). It rebuilds every hour and checks each daily difference. The [separate calculation](../../scripts/audit_schedule.py) starts from 236 pinned ZIPs and reconstructs 8,560 fitted models with the profiled solver. It uses the joint probabilities of pairs of shifts instead of the block formula. On the release host its largest absolute discrepancies were below 2.4 × 10⁻¹¹ for the 96 means and 3.7 × 10⁻¹² for the twelve schedule errors. The tests also enumerate all assignments on small calendars with gaps.
