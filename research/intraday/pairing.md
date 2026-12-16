# Does pressure have to match its own reversal?

**The data provide little support for that explanation.** In 2023–25 the one-hour loss reduction came entirely from forecasts whose fitted coefficient pointed in the opposite direction to the hypothesis. A model that ignores which shock had which reversal did slightly better on average in both periods and at both horizons.

[Question and rules](pairing-plan.md) · [Weekly sums](pairing/by-fit.csv.gz) · [All markets and signs](pairing/summary.json) · [Two solvers](#replay)

## Two shocks, one hour

Suppose two shocks each account for 30% of the hour’s variance. Pressure is 0.9 on the first and 0.1 on the second. The first move unwinds by 80% and the second by 20%. The joint feature is $0.3(0.9\times0.8 + 0.1\times0.2)=0.222$. Swap the two unwinds. The joint feature drops to 0.078 even though the average pressure and unwind stay fixed.

Write $W=\sum w$, $P=\sum wp$ and $U=\sum wa$ for the controls already in the model. The [original interaction](protocol.md) contains two pieces.

$$R = \sum wpa = \underbrace{PU/W}_{M} + \underbrace{W\,\mathrm{Cov}_{w/W}(p,a)}_{K}.$$

$M$ is the expected weighted product when drawing the pressure and unwind independently with replacement from the hour’s shocks. In the example it is 0.150 either way. $K$ is the contribution from matching them within a shock, +0.072 or −0.072. Both terms are zero when $W=0$. With one shock, $M=R$ and $K=0$.

The primary sample contains **1,222** market-hours without shocks, **10,054** with one and **92,308** with several. In January–November 2026 the corresponding counts are 195, 2,427 and 29,346. We retain all three groups. The two horizons use the same hours.

## Refit on the original calendar

**Product** adds $M$ to Controls. **Split** adds $M$ and $K$ separately. **Reversal** adds their sum. The first two are new models in this follow-up. Each cell shows 100 times the reduction in summed QLIKE divided by the loss of the second model. Positive favours the first model.

| Period | Horizon | Product vs Controls | Product vs Reversal | Split vs Product |
| --- | ---: | ---: | ---: | ---: |
| 2023–25 | 1h | +0.2334% | +0.0483% | −0.0538% |
| 2023–25 | 6h | −0.0063% | +0.0122% | −0.1073% |
| Jan–Nov 2026 | 1h | +0.0088% | +0.0007% | −0.0557% |
| Jan–Nov 2026 | 6h | −0.0294% | +0.0257% | −0.0025% |

Giving the within-shock covariance its own coefficient raised pooled loss in all four panels. That hides some positive results. The table below reports the **Split vs Product** reduction by market.

| Market | 2023–25 1h | 2023–25 6h | 2026 1h | 2026 6h |
| --- | ---: | ---: | ---: | ---: |
| BTC | −0.1133% | −0.0964% | +0.1619% | +0.0239% |
| ETH | −0.1444% | −0.1468% | −0.2561% | +0.0934% |
| SOL | −0.0355% | −0.0887% | −0.0193% | −0.0121% |
| XRP | +0.0515% | −0.0994% | −0.0879% | −0.1233% |

These are retrospective, exploratory estimates. We selected the comparison after seeing the original results. We [published the refit rules](https://github.com/dongos-ai/volatilitylab/commit/b169a0d8dc80aee257731c7751fadf71c1e431e3) before the two new fits, at [09:19:43 UTC on 16 December 2026](https://github.com/dongos-ai/volatilitylab/actions/runs/49762588920). The ridge penalty acts on standardised slopes, so changing the basis also changes the penalty in raw units. A new regressor can add estimation error. These are small differences on shared data, with no new hypothesis test.

## Which forecasts supplied the gain?

The proposed mechanism predicted a **negative** coefficient on joint reversal. Grouping forecasts by the sign of that week’s slope gives the following decomposition against Controls. A group’s own gain uses Controls loss within that group. Its contribution divides the same signed difference by Controls loss over **all** cases. Only contributions add to the full result, up to rounding.

| Period and horizon | Negative cases | Own gain | Contribution | Other cases | Own gain | Contribution |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2023–25 1h | 42,767 | −0.1873% | −0.0644 pp | 60,817 | +0.3804% | +0.2496 pp |
| 2023–25 6h | 43,250 | −0.0631% | −0.0223 pp | 60,334 | +0.0059% | +0.0038 pp |
| 2026 1h | 16,847 | −0.0050% | −0.0025 pp | 15,121 | +0.0213% | +0.0106 pp |
| 2026 6h | 14,158 | −0.1164% | −0.0479 pp | 17,810 | −0.0123% | −0.0072 pp |

A slope describes a partial derivative holding the remaining regressors fixed. The other coefficients also change at refits. The sign partitions mix markets and weeks with different risks. The counts refer to scored forecasts. For example, 157 scheduled refits occurred in 2023–25 per market and horizon, but 158 distinct fits served those targets. The forecast for 1 January 2023 at midnight used the previous week’s fit.

## Freeze the coefficients

Let $C$ and $F$ be the Controls and Reversal variance forecasts. Write $d=b(R-\mu)/s$ for the contribution to log variance from the joint column, with the training mean, scale and standardised slope. Change one part of a forecast at a time, using original summed Controls loss as the common denominator.

| Change | 2023–25 1h | 2023–25 6h | 2026 1h | 2026 6h |
| --- | ---: | ---: | ---: | ---: |
| Insert first, compare $C$ to $C\exp(d)$ | −0.9363% | −0.4069% | −0.5135% | −0.2074% |
| Insert last, compare $F\exp(-d)$ to $F$ | +1.1797% | +0.0531% | +0.2721% | +0.1059% |
| Keep the actual pairing, compare $F\exp(-bK/s)$ to $F$ | −0.0120% | −0.0598% | −0.0358% | −0.0318% |

The first two rows even disagree in sign. Crediting a gain to one term depends on which other coefficients accompany it. The third row holds the Reversal fit fixed and changes only the matching. Removing the covariance lowered pooled loss in each panel. These hybrid predictions were diagnostic calculations. The original fitted forecasts, accounts, four tests and prospective trial are unchanged.

## Replay

Check the local sums and recompute all reported percentages with NumPy and pandas. The second and third commands need the [full environment and the original minute cache](README.md#refit-the-historical-studies). Neither downloads data.

```sh
python -I scripts/pairing.py verify
python -I scripts/pairing.py replay --cache data_cache/intraday --check
python -I scripts/audit_pairing.py --cache data_cache/intraday
```

The [main fit](../../src/intraday/pairing.py) first checks the daily Controls and Reversal scores. Each public row then holds counts and loss **sums** for one market, horizon, refit and evaluation period. A week that spans the boundary occurs in both periods with disjoint targets. Divide sums by counts before comparing averages.

The [independent computation](../../scripts/audit_pairing.py) shares the public calendar and uses a separate minute reader, feature implementation and profiled-intercept solver. It made 6,592 fits across 206 distinct refit times per market and horizon. During release verification, 3,312 standardised slopes agreed to within $9.4\times10^{-10}$ and 11,592 weekly mean losses to within $1.6\times10^{-9}$ in absolute units. This checks the numerical implementation. It does not supply new market observations.
