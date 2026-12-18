# Can one coefficient restriction help after a shock?

**It improved Controls slightly before the shock. Simpler HAR still won.** Constraining the weekly slope also reduced the large error that prompted this experiment. That observation motivated the design, so only the earlier period on six additional markets supplies formal evidence.

[Plan](constraint-plan.md) · [Model and optimality checks](../../src/intraday/constraint_model.py) · [Results](constraint/summary.json) · [Daily losses](constraint/daily.csv.gz)

## Six-hour forecast results

The candidate is Controls with a nonnegative slope on standardised log 168-hour variance. Higher variance over the trailing week can no longer reduce the forecast through that term alone. Shocks can still move several inputs or change a subsequent fit. The restriction gives no bound on forecast error.

We published the [plan](https://github.com/dongos-ai/volatilitylab/blob/443d8fccc234b1d09677ab6d799c0f4b95175de1/research/intraday/constraint-plan.md) before processing these markets. We fixed the 354 provider hashes locally before fitting and [published the manifest](https://github.com/dongos-ai/volatilitylab/blob/cd7237052018e98c9727cafb24d3ce21f3e32b8d/research/intraday/constraint/minutes.json) just after fitting. The six USDT markets are selected survivors on one venue. This is a retrospective study.

From January 2023 through September 2025, **995 of 1,004 UTC dates** supplied 143,280 matched cases per method. Mean QLIKE was **0.270259 for HAR**, 0.272054 for restricted Controls and 0.272444 for unrestricted Controls. Lower is better. The table subtracts restricted loss from the comparator. Positive favours the restriction.

| Comparator | Relative gain | Loss difference | 97.5% basic interval | Raw p | Holm p |
| --- | ---: | ---: | ---: | ---: | ---: |
| Controls | +0.1434% | +0.000391 | [+0.000114, +0.000619] | 0.00132 | 0.00264 |
| HAR | −0.6640% | −0.001795 | [−0.003383, +0.000467] | 0.03629 | 0.03629 |

The HAR interval includes zero even though the planned test favours HAR. Of 99,999 paired 14-day block draws, 3,265 centred errors reached the negative threshold and 363 reached the positive threshold, both set by the absolute observed difference. The two tails give $(3265+363+1)/100000=0.03629$. Holm compares this second p-value with 0.05 because the first passed 0.025. The fixed 97.5% basic interval assigns 1.25% to each tail, so its wider negative error tail puts the upper bound above zero. The restriction fails the criterion for beating both comparators.

| Market | Pre-shock gain vs Controls | Pre-shock gain vs HAR | Stress gain vs Controls |
| --- | ---: | ---: | ---: |
| BCH | +0.077% | −0.846% | +0.043% |
| DOT | +0.208% | −0.462% | +4.207% |
| ETC | +0.187% | −1.250% | +2.961% |
| FIL | +0.219% | −0.416% | +9.606% |
| NEAR | +0.107% | −0.166% | +0.887% |
| UNI | +0.052% | −0.614% | +15.175% |

Omitting one market at a time kept the primary gain between +0.126% and +0.162% against Controls and between −0.728% and −0.531% against HAR. Omitting the worst complete week for all three methods, beginning 4 June 2023, gave +0.153% and −0.458% respectively.

## Stress period and the motivating failure

October 2025 through November 2026 supplied **425 of 426 dates** and 61,200 cases per method. Restricted Controls averaged 0.474850 versus 0.511831 for Controls and 0.524830 for HAR. The descriptive gains were +7.23% and +9.52%. In the worst week, beginning 5 October 2025, restricted Controls actually had the highest loss, 14.620 versus 14.469 and 14.613. Omitting that week raised the gains to +14.43% and +17.63%.

A post hoc check shows the concentration. The following week, 12–18 October, supplied **104.10%** of the signed stress gain over Controls. Omitting that week turns +7.225% into **−0.325%** across the other 418 dates. Only NEAR retains a positive gain. The six market signs share exposure to the same event.

Separately, the [AVAX diagnosis](influence.md) uses 168 cutoffs from 12 October 2025 00:00 UTC through 18 October 23:00. Its six-hour targets start one hour later. For this specific refit the weekly slope in original log-variance units went from −1.1580 to zero. Mean QLIKE fell from 117.0521 to 0.6304. HAR scored 73.7354. These observations are excluded from both six-market periods.

### How often did the forecasts change?

The restriction changed **17,328 of 143,280** primary Controls forecasts (12.09%). On 609 of 995 dates, all 144 forecasts stayed the same. This post hoc count and the stress omission below are descriptive. Both planned tests retain all eligible dates.

After caching the archives as shown under [Reproduction](#reproduction), run this check from the checkout root. The cutoff for a target starting at midnight is 23:00 UTC on the preceding day.

```python
from pathlib import Path
import pandas as pd
from src.intraday import constraint as c

d = c.read_day(c.PUBLIC).query("included == 1")
days = pd.DatetimeIndex(d.loc[d.date < "2025-10-01", "date"].unique(), tz="UTC")
cutoffs = days.repeat(24) + pd.to_timedelta(list(range(-1, 23)) * len(days), unit="h")
cache, pins = Path("data_cache/constraint"), c.pins(c.PUBLIC / "minutes.json")
changed = pd.DataFrame(index=cutoffs)
for asset in c.ASSETS:
    bars = c.load(c.SAMPLE, asset, cache, pins)
    frame, _ = c.forecast(c.clock(bars), cutoffs[0], cutoffs[-1] + c.HOUR)
    pair = frame.loc[cutoffs, ["controls", "restricted"]]
    assert pair.notna().all().all()
    changed[asset] = pair.controls != pair.restricted
print(changed.to_numpy().sum(), (~changed.to_numpy().reshape(len(days), -1).any(axis=1)).sum())

rest = d[(d.date >= "2025-10-01") & ~d.date.between("2025-10-12", "2025-10-18")]
print(100 * (1 - rest.restricted.sum() / rest.controls.sum()))
print((rest.controls - rest.restricted).groupby(rest.asset).sum().gt(0))
```

## Numerical and data checks

Across 1,236 market refits, 241 needed a boundary solve. The optimiser refits every remaining coefficient when the unrestricted weekly slope is negative. We checked the full gradient at each solution, including the omitted coordinate. The largest Karush–Kuhn–Tucker residual was $9.79\times10^{-10}$ against a $10^{-8}$ tolerance. A [second solver](../../scripts/audit_intraday.py) eliminated the intercept analytically on the selected branch. Maximum in-sample log forecast disagreement was below $1.98\times10^{-8}$. After seeing the results we added a numerical cross-check that rejects disagreement of $10^{-6}$ or more. The original KKT criterion and the results are unchanged.

Of refits serving matched starts, 106 of 870 in the primary period and 136 of 372 in stress required the boundary. The 28 September 2025 refit served starts in both periods, so those counts overlap. The [summary](constraint/summary.json) gives each window’s standardised slopes and gradient checks.

Including 2022 warm-up, 15,508,314 valid minutes contain 365,127 zero-trade observations. Each market lacks 81 full minutes on 24 March 2023, including one shortened bar. History requirements exclude 24–31 March. Each period’s last date cannot supply all six-hour targets. Training continues through the split without resetting.

The offline check bounds each training count using the available minute totals by date. It allows for the prior close needed by each window and the missing history at the beginning of the archive. A gap-free, fully observed window must have 4,320 rows. Where the exact gap times are unknown, the check permits a range. Replaying the original ZIPs determines the exact count.

## Reproduction

The first command checks the summaries, calendar, stored gradients and both tests offline. Recomputing gradients requires the second command, which fetches missing ZIPs against the six-market manifest and the [59 earlier AVAX hashes](replication/minutes.json). Omit `--download` for an existing cache. Tests also repeat all draws by explicit date indexing.

```bash
python scripts/constraint.py verify
python scripts/constraint.py replay --cache data_cache/constraint --download --check
python -m pytest -q tests/test_intraday_constraint*.py
```
