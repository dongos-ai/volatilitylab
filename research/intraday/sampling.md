# How much did the sampling clock matter?

**The UTC clock amplified an extreme measurement. The model failure survives a large change in that measurement.** In the AVAXUSDT shock hour on 10 October 2025, the ordinary minute calculation gave 1.11045. Averaging over every possible offset gave 0.65793, down 40.75%. With this lower value in both training outcomes and variance predictors, the following week’s mean Controls loss fell from 117.05 to 45.09. Its coefficient on log weekly variance was still −1.05.

This is a diagnostic on a known failure. We [fixed the calculations](https://github.com/dongos-ai/volatilitylab/blob/15fca310a67f18a7fb5b5c2b08d96e51b7ff7101/research/intraday/sampling-plan.md) after seeing the [original case](influence.md) and before examining the offset distribution. Every observation stays in the [eight-market comparison](replication.md).

## Same hour, different partitions

Take 399,557 trades from 21:00 to 22:00 UTC. Hold both endpoints fixed and use the last trade strictly before each cut. A 10-second offset on a minute clock puts the first internal cut at 21:00:10 and the last at 21:59:10. The two short end intervals total one minute. No data from the following hour enter. At a tied microsecond the final exchange print is the observable price just after that time.

The table shows **unannualised sums of squared log returns**. The percentiles weight each result by the length of time for which that offset gives the same prices. An offset is uniformly distributed over one grid step. The final column counts offsets with a result exceeding the ordinary UTC value by more than one part in a billion.

| Step | UTC | Minimum | 5th | Median | 95th | Maximum | Mean | Above UTC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 60 s | 1.11045 | 0.44188 | 0.49648 | 0.60689 | 0.92388 | 1.48765 | 0.65793 | 0.78775% |
| 300 s | 1.46219 | 0.07867 | 0.08823 | 0.39252 | 1.32715 | 1.46222 | 0.57632 | 0.00119% |

The one-minute clock has 137,129 intervals of offsets. A total of 472,651 microseconds out of 60 seconds gives a larger result. The five-minute clock has 137,265 intervals. Just 3,561 microseconds out of 300 seconds gives a larger result. This hour has the smallest upper fraction at either spacing among the 24 hours on this day. For the preceding hour the one-minute fraction was 99.53%. These fractions characterise **one path**. They have no interpretation as p-values. The choice of clock can matter in either direction.

## What enters the refit?

Use the one-minute mean for this hour only. Replace its contribution to the six training outcomes, the rolling variance predictors, or both. Recompute the log means over 1, 6, 24 and 168 hours wherever the observation occurs. Leave jump, pressure, reversal and all other descriptors at their published values. Refit on all 4,320 observations, relearning the standardisation. Keep the 168 six-hour targets fixed, with the first starting on 12 October at 01:00 UTC.

| Changed inputs | Controls slope | Mean Controls QLIKE | First 142 | Final 26 | Reversal | HAR | Restricted Controls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| None | −1.158 | 117.052 | 138.448 | 0.195 | 107.956 | 73.735 | 0.630 |
| Training outcomes | −1.007 | 63.971 | 75.655 | 0.159 | 59.594 | 42.971 | 0.550 |
| Variance predictors | −1.209 | 79.566 | 94.098 | 0.201 | 73.907 | 58.793 | 0.637 |
| Both | −1.050 | 45.089 | 53.315 | 0.162 | 42.247 | 34.766 | 0.556 |
| Both at the 5th percentile | −0.988 | 27.596 | 32.623 | 0.145 | 26.043 | 23.156 | 0.520 |
| Both at the median | −1.033 | 39.106 | 46.238 | 0.157 | 36.720 | 30.944 | 0.545 |
| Both at the 95th percentile | −1.121 | 83.194 | 98.394 | 0.183 | 77.185 | 56.657 | 0.603 |

The slope is for log 168-hour variance in original units. The two partial-period columns split the Controls loss when the shock leaves the weekly predictor. Each of the final three columns averages all 168 losses for its model. Even the low substitution leaves the Controls loss at 27.60, concentrated while the shock remains in the weekly predictor. The effects of changing labels and inputs do not add because every intervention changes the fitted function.

This is a measurement sensitivity. It isolates two channels without moving every minute feature to a new clock. Nonlinearity means loss at the mean measurement generally differs from the mean loss over clocks. Neither the offset mean nor a single grid necessarily recovers latent variance. The [coefficient restriction](constraint.md) was motivated by this particular episode and failed to beat a simpler baseline on six additional markets.

## Two calculations of the same integral

The [distribution algorithm](../../src/intraday/phase.py) starts with the ordinary grid. Let $a,b$ be the log prices at adjacent cuts, and let the intervening price go from $x$ to $y$ as the offset increases past a trade. Only two squared increments change. Their total change is

$$
(y-a)^2 + (b-y)^2 - (x-a)^2 - (b-x)^2 = 2(y-x)(x+y-a-b).
$$

After keeping the final price at each timestamp, sort the updates by time modulo the step. When multiple cuts move at the same offset, process them left to right. The left neighbour includes the trade one step earlier and the right neighbour excludes the trade one step later. Sum the simultaneous changes before assigning any time weight. One full sweep must return to the UTC result. This gives the entire distribution in $O(n\log n)$ time and $O(n)$ space for $n$ trades, without constructing a price series for every microsecond.

An [independent calculation](../../src/intraday/phase_check.py) uses the probability that two jumps land inside the same interval. For transaction log changes $d_i$ at times $t_i$ and step $\Delta$, the mean over offsets is

$$
\mathbb{E}_u[V(u)] = \sum_{i,j} d_i d_j \max\left(1-\frac{|t_i-t_j|}{\Delta},0\right).
$$

The triangular weights equal the overlap lengths of intervals $[t_i-\Delta,t_i)$ divided by $\Delta$. Instead of summing squared jumps and large cancelling cross terms, square the **sum of active log changes** on each interval of constant overlap. The changes telescope to a log price difference. This method uses no offset sorting. The maximum absolute difference between the two means over 48 checks was below $7 \times 10^{-15}$ on the reference machine.

For the connection between subsampling and Bartlett weights see [Barndorff-Nielsen, Hansen, Lunde and Shephard (2004)](https://www.nuffield.ox.ac.uk/economics/Papers/2004/w28/RVkernel10.pdf). The fixed-endpoint identity above follows directly from overlap. This exercise makes no asymptotic efficiency claim.

## Replay

The offline command reconciles the timing, measurement bounds, means, counts and unchanged fits. The raw calculation also verifies all 1,222,436 trades against all 1,440 bars that day, computes 48 distributions and runs all 28 fits. Use the same cache as the [influence check](influence.md#replay). Omit `--download` to require a prefilled cache. A separate daily archive directory can be given with `--trades DIR`.

```bash
python -I scripts/sampling.py verify
python -I scripts/sampling.py replay --cache data_cache/replication --download --check
python -m pytest -q tests/test_intraday_phase*.py tests/test_intraday_sampling.py
```

[Aggregate JSON](sampling/summary.json) SHA-256 `79a11bef698980d530f255dfc1c7e767f53749ff8f346b1be3f83a1b29f4df14`.
