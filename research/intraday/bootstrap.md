# Why compare the models on the same dates?

**Drawing dates separately for Controls and Reversal would multiply the standard deviation of their six-hour loss gap by 352.** The models could then face different market shocks. Our [planned comparison](protocol.md) gives both the same days.

Try the [six-hour comparison](https://dongos-ai.github.io/volatilitylab/#/intraday?h=6&vs=controls) or run this from the repository root with standard Python. No network, data download or third-party installation is needed.

```sh
python -IS scripts/bootstrap_moments.py
python -IS scripts/bootstrap_moments.py --csv
```

The [program](../../scripts/bootstrap_moments.py) uses the published [daily losses](evidence/daily.csv.gz). It counts the possible draws without generating them individually. The means and variances are rational numbers computed from the printed decimals. Standard deviations and correlations below are rounded.

## The four original comparisons

For every draw, take the benchmark mean loss minus the Reversal mean loss. The table shows the standard deviation (SD) of that difference in QLIKE units. The last column divides the independent SD by the paired SD. The sample is 2023–25 with 14-day blocks.

| Horizon | Benchmark | Paired SD, exact | Paired SD, 9,999 draws | Independent SD | Ratio |
| --- | --- | ---: | ---: | ---: | ---: |
| 1h | Controls | 0.000969516 | 0.000982334 | 0.036599534 | 37.75× |
| 1h | Jump | 0.001588240 | 0.001581234 | 0.036362532 | 22.89× |
| 6h | Controls | 0.000140731 | 0.000139341 | 0.049501053 | 351.74× |
| 6h | Jump | 0.000855104 | 0.000861946 | 0.049974596 | 58.44× |

Putting the two estimates on common dates creates positive covariance here. For six-hour Controls and Reversal, the correlation of the **resampled mean losses** is 0.99999192. When a difficult week appears several times, both losses tend to rise. Much of the increase cancels in the paired difference.

$$
\operatorname{Var}(A-B)=\operatorname{Var}(A)+\operatorname{Var}(B)-2\operatorname{Cov}(A,B).
$$

Drawing a separate calendar for each model sets that last term to zero. It preserves each individual distribution. If losses moved in opposite directions, the effect of pairing could go the other way.

The CSV includes both periods, both horizons, five benchmarks and five block lengths. Across these 100 comparisons the largest absolute relative difference between the simulated and exact SDs was **2.2703%**, for six-hour HAR in 2026 with 56-day blocks. These comparisons share data and draws.

**Scope.** This is an arithmetic check added after seeing the results. It leaves the confidence intervals, tail probabilities and decisions from the original simulation intact. Even an exact calculation on this calendar cannot supply missing market regimes or determine if 14 days is the right block length.

## Why the denominator matters

Take four consecutive dates with differences $(0,1,0,\text{gap})$. Draw two circular blocks of length two. Each starts independently on any of the four dates with equal probability. A gap takes a slot and contributes nothing to the total or count.

- Half of the possible blocks have sum 1 and count 2. The others have sum 0 and count 1.
- Combining two blocks gives means of 0, $1/3$ or $1/2$ with probabilities $1/4$, $1/2$ and $1/4$.
- Dividing the expected sum by the expected count gives the original mean of $1/3$. The **expected ratio** is $7/24$. The variance of the ratio is $19/576$.

On real data this distinction is small. For one-hour Controls, the original gap is 0.000829562 and the mean of the resampled gaps is 0.000829454.

## Counting a 241-digit number of draws

There are 1,096 calendar dates, 1,079 with scores. A draw has 78 full blocks and the first four days of one more block. That gives $1096^{79}$ equally likely sequences of starting dates. Even with gaps, each 14-day block supplies at least six observations here.

Call the block loss totals $X_i$ and their included counts $K_i$. Write $K=\sum_i K_i$. To calculate the moments of the mean, expand

$$
\frac{\sum_i X_i}{K}, \qquad
\frac{\sum_i X_i^2 + \sum_{i\ne j} X_i X_j}{K^2}.
$$

1. Group the possible starts of each block length by included count. For each group store its number of starts, sum of block totals and sum of squared block totals.
2. For a single term, set aside the block or ordered pair of blocks named in the numerator. All remaining blocks matter only through their **total count**. To add a block, combine each old count $a$ and new count $b$, multiplying their multiplicities and adding the product to the bin for $a+b$.
3. If the blocks set aside contribute $s$ observations and the others have $M_t$ ways to contribute $t$, weight the term by $\sum_{t:s+t>0} M_t/(s+t)^p$ with $p=1$ or $2$. For two distinct slots multiply their group sums, even when the sampled starts coincide.
4. There are $q$ full blocks, $q(q-1)$ ordered pairs of distinct full blocks and $2q$ ordered full and partial pairs if a partial block exists. Sum all contributions, divide by the number of nonempty draws and subtract the squared mean from the second moment.

All released losses fit in integer units of $10^{-18}$. For the count divisions, the least common multiple of 1 through the calendar length provides an exact denominator. [Tests](../../tests/test_bootstrap_moments.py) enumerate small examples with gaps, ties, a partial final block and large shared offsets.

The calculation conditions on at least one scored date. Empty samples are impossible for the 14-day design. Among the ten period and block-length combinations, only 2023–25 with three or seven days admits an empty sample, with probabilities about $3.64\times10^{-718}$ and $4.69\times10^{-383}$. Neither occurred in the recorded simulations. The [simulation code](../../src/intraday/evaluate.py) stops on an empty sample.
