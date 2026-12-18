# What is the worst a false alarm can cost?

**We can bound the cost of changing the forecast. We could not establish the value of making the change.** This supplement follows the [warning study](warning.md). It keeps the original forecasts, paper and prospective record intact.

When the weekly-to-daily variance gap exceeds its training maximum, a trailing average sometimes looks safer than the fitted Controls forecast. Switching blindly can hurt. We allow only increases, charge for each one before seeing the outcome and let realised savings fund later interventions. The rule limits cumulative additional QLIKE to **log 2 per market** from inception. It cannot limit absolute errors, underprediction or trading losses.

[Try a quiet outcome and a shock](https://dongos-ai.github.io/volatilitylab/#/intraday?section=holdout&outcome=shock) under “How much can a false alarm cost?” · [Original plan](reserve-plan.md) · [Clock failure](reserve-clock.md) · [Source checks](quality.md) · [All loss sums](reserve/summary.json)

## Did it help?

We asked whether the seven-balance rule would beat **both Controls and HAR in each period**. We chose the rule after seeing the AVAX failure and calculated its original result while writing the plan. We [fixed the comparison](https://github.com/dongos-ai/volatilitylab/commit/7a9c01ecf8caa04eb7863da80dae1ce17c026f12) before scoring 2022. That year had already provided warm-up data. Both samples use the same eight surviving pairs.

**The planned 2022 test is unresolved.** Three bars in the 2021 history ran past their minute. We stopped, then [specified a separate calculation](https://github.com/dongos-ai/volatilitylab/commit/d9cc835239339c5f7c504289c7f5bec18e2b5884) leaving four minutes empty. In that calculation the rule beat HAR but lost to Controls. Deleting additional disputed hours [left the ranking unchanged](quality.md).

Mean six-hour QLIKE, with lower values preferred. A positive gain means a reduction relative to Controls. “Switch” uses Trailing on every Gap warning. “Up” switches only when it raises the forecast. The delayed rule waits an additional hour and divides the allowance into eight equal parts.

| Target starts | Scores | Controls | HAR | Switch | Up | Limited, 7h | Limited, 8h | 7h gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2023–Nov 2026 | 273,104 | 0.428762 | 0.404966 | 0.355428 | 0.354417 | 0.356762 | 0.357176 | +16.7926% |
| 12–18 Oct 2025 | 1,344 | 15.272990 | 9.938218 | 0.212940 | 0.215545 | 0.649736 | 0.733161 | +95.7459% |
| All other dates | 271,760 | 0.355350 | 0.357819 | 0.356133 | 0.355104 | 0.355313 | 0.355316 | +0.0102% |
| 2022 sensitivity | 70,040 | 0.188559 | 0.188726 | 0.189104 | 0.188589 | 0.188571 | 0.188570 | −0.0061% |

The October week accounts for **19,653.65 of 19,663.54** saved loss units. AVAX alone accounts for 97.30% of the full-period savings. Removing the week after settlement leaves a gain of only 0.0102%. The unlimited upward switch did better over the full period. The limit reduced the benefit on the very week that motivated the rule.

Of 273,160 original forecasts, 56 lacked an outcome. Of 2,041 warnings, 882 proposed an increase. The limit allowed 673 in full and 209 in part. In the 2022 sensitivity all 70,040 issues had outcomes. Of 538 warnings, 73 proposed an increase, 27 in full and 46 in part. No warning in either sample lacked an outcome. The tests below also cover that case.

<details>
<summary>Loss sums and peak additional loss by market</summary>

Each original market has 34,138 scores. Each earlier market has 8,755. Peak is the greatest excess of the running seven-balance loss over Controls including a zero start. The largest peak was 0.4616 for TRX, below log 2 ≈ 0.6931. An individual LTC issue cost an extra 0.8701. Earlier gains paid for it.

| Sample | Pair vs USDT | Warnings | Full | Partial | Controls | HAR | Limited | Peak |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2023–26 | ADA | 252 | 104 | 20 | 11,901.258 | 11,934.649 | 11,782.161 | 0.0000 |
| 2023–26 | ATOM | 254 | 106 | 29 | 10,388.314 | 10,398.005 | 10,228.311 | 0.0632 |
| 2023–26 | AVAX | 282 | 144 | 9 | 41,313.383 | 34,742.907 | 22,180.148 | 0.0000 |
| 2023–26 | BNB | 194 | 2 | 0 | 9,027.467 | 8,993.365 | 9,027.470 | 0.0032 |
| 2023–26 | DOGE | 208 | 73 | 27 | 13,451.408 | 13,490.204 | 13,398.207 | 0.0000 |
| 2023–26 | LINK | 301 | 99 | 27 | 9,410.999 | 9,442.573 | 9,322.061 | 0.0353 |
| 2023–26 | LTC | 291 | 116 | 30 | 11,739.168 | 11,747.693 | 11,632.487 | 0.0836 |
| 2023–26 | TRX | 259 | 29 | 67 | 9,864.738 | 9,848.486 | 9,862.352 | 0.4616 |
| 2022 sensitivity | ADA | 25 | 1 | 1 | 1,553.225 | 1,548.190 | 1,553.269 | 0.0447 |
| 2022 sensitivity | ATOM | 29 | 2 | 0 | 1,303.738 | 1,309.178 | 1,303.766 | 0.0277 |
| 2022 sensitivity | AVAX | 98 | 4 | 11 | 1,389.826 | 1,394.778 | 1,390.217 | 0.3913 |
| 2022 sensitivity | BNB | 80 | 4 | 2 | 1,675.330 | 1,687.158 | 1,675.266 | 0.0235 |
| 2022 sensitivity | DOGE | 29 | 3 | 2 | 2,507.633 | 2,500.493 | 2,507.631 | 0.0000 |
| 2022 sensitivity | LINK | 71 | 3 | 3 | 1,274.878 | 1,278.440 | 1,274.921 | 0.0479 |
| 2022 sensitivity | LTC | 102 | 1 | 2 | 1,536.501 | 1,528.585 | 1,536.474 | 0.0061 |
| 2022 sensitivity | TRX | 104 | 9 | 25 | 1,965.570 | 1,971.512 | 1,965.967 | 0.3968 |

</details>

## Why an upward change admits a hard limit

Let $C>0$ denote the original forecast, $G>0$ the adjusted forecast and $y>0$ the observed variance. The variance loss is $L(y,f)=y/f-1-\log(y/f)$. When the forecast changes, the loss changes by

$$
L(y,G)-L(y,C)=\underbrace{\log(G/C)}_{\text{charge at issue}}-\underbrace{\frac{y}{C}\frac{G-C}{G}}_{\text{credit at maturity}}.
$$

Suppose an alert suggests doubling the forecast. The extra loss would be $\log 2 - y/(2C)$. If the outcome is only a tenth of the original forecast, the change costs about 0.643. If it is ten times the forecast, the change saves about 4.307. In the worst case over positive outcomes the cost approaches $\log 2$ as the outcome tends to zero.

More generally, for $G\ge C$ the credit is nonnegative. A balance $B$ covers every possible outcome if $\log(G/C)\le B$. For $G<C$ the credit is negative, and as $y$ grows the excess loss becomes arbitrarily large. This explains why the rule can raise a forecast and why it cannot safely lower one under this criterion.

### Carry unused allowance through time

Each market starts with $\log 2$ loss units split equally into seven balances. At cutoff $i$ use balance $i\bmod 7$. Each target begins one hour after the cutoff and lasts six hours. The previous target assigned to that balance has just ended. For an observed target add its credit. A missing target earns none. Refit dates and missing hours never restart a balance.

When the [Gap warning](warning.md) fires and the trailing forecast $T$ exceeds Controls, use the largest permitted forecast up to $T$.

$$
G=\min(T,C\exp B).
$$

Deduct $\log(G/C)$ at issue, even though $y$ is unknown. Otherwise issue $C$ unchanged. At every cutoff, in exact arithmetic,

$$
\underbrace{\sum_j B_j}_{\text{remaining}}
+\underbrace{\sum_{\text{settled}}\big[L(y,G)-L(y,C)\big]}_{\text{cumulative excess}}
+\underbrace{\sum_{\text{pending or missing}}\log(G/C)}_{\text{unreleased charges}}
=\log 2.
$$

Each issue transfers an amount from the first sum to the last. At settlement the charge leaves the last sum, the credit goes back to the balance and their difference enters the middle sum. The two outside sums are nonnegative. Hence **cumulative excess loss cannot exceed $\log 2$ per market** at any point from inception. Pooling eight markets gives an upper bound of $8\log 2$ on the sum. With $N$ settled forecasts, divide by $N$ to bound the mean. This argument needs no independence across hours or markets.

The limit can fail for an arbitrary slice. A model could avoid a large loss in January and use up the savings in February. Reporting February alone would leave out the gain that funded the intervention. Similarly, a future date filter can remove the very outcome that earned a credit. We score every issued forecast with a known outcome, even on an incomplete calendar date. This changes the denominator from the original [warning diagnostic](warning.md).

### A way the protection can fail

Take one balance with $C=1$, $T=2$ and a warning every seven hours. The first issue can raise the forecast to $2^{1/7}\approx1.1041$. If $y=10^{-8}$, the next available allowance is only about $9.43\times10^{-10}$. Repeat that outcome and the allowance is about $9.43\times10^{-18}$ in exact arithmetic. A subsequent shock now has almost no protection. A missing outcome after spending the entire allowance can exhaust the balance permanently. The limit controls how much worse a fallback can do. Merely keeping Controls also meets that limit.

### Numerical checks

The [implementation](../../src/intraday/reserve.py) calculates charges on the actual binary64 forecasts. It rounds charges up, credits and balances down, using local 50-digit decimal arithmetic. If the rounded forecast costs too much, it moves towards Controls by one representable value and checks again. When $G=C$ there is no debit or refund. Crediting a proposed increase that rounded away would invent savings.

The [historical replay](../../src/intraday/reserve_study.py) independently recomputes past differences on the emitted forecasts at 80 digits and checks each change before its own outcome. The [tests](../../tests/test_intraday_reserve.py) also check missing inputs, late credit, changes of unit, adjacent floating-point numbers and ratios too large for binary64 arithmetic.

## Reproduction

The [saved events](reserve/events.json.gz) keep the scheduled index, log proposal ratio, outcome divided by Controls and two issued log ratios on every warning. They also keep issue and score intervals, plus the unaffected Controls and full HAR loss sums. The first command checks accounting from these summaries. It cannot establish that the warning times or baseline sums came from the market archives.

```sh
python -I scripts/reserve.py
python -I scripts/reserve.py --cache data_cache/replication --download
python -I scripts/audit_reserve.py --cache data_cache/replication
```

For native Windows, fetch the [full cache](README.md#refit-the-historical-studies) first and omit `--download` above.

The last two commands use the [full environment](README.md#refit-the-historical-studies) and pinned inputs. Omit `--download` for a populated cache. The [second implementation](../../scripts/audit_reserve.py) reads the archives, reconstructs all forecasts with a profiled intercept, debits each increase and checks 96 market-level loss sums and 16 cumulative peaks. We recorded maximum absolute differences of 0.00000472 or less on those sums and under 0.000000001 on peaks. Both implementations use the same project design and source data. This is an internal check.
