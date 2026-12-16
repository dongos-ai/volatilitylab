# Which forecast would you submit?

You have to send one number. Are you being scored on the absolute error of volatility, or on the cost of understating variance? The same fitted model has two different answers.

For the one-hour Reversal forecast in 2023–25, choosing the **median** instead of the square root of predicted variance reduced absolute volatility error by **18.42%**. Using that median squared as a variance forecast **raised average QLIKE by 44.17%**, even though it won on 62.75% of cases. The losing cases mattered more.

This is a descriptive calculation made after inspecting the historical results and the first prospective outcomes. It uses the [existing forecasts](protocol.md) and leaves the four planned tests, accounts, published issues and settlement scores unchanged.

## Check the first forecast yourself

The first BTC/USDT forecast used observations ending just before 05:00 UTC on 16 December 2026. GitHub recorded the [forecast](https://github.com/dongos-ai/volatilitylab/blob/34933ca6d5b59abc42df8e51352539927c14fc93/research/intraday/forward/000001.json) at [05:21:21](https://github.com/dongos-ai/volatilitylab/actions/runs/49725739565). Its first target ran from 06:00 to 07:00. The [outcome](https://github.com/dongos-ai/volatilitylab/blob/f30b2c7063b7450e686f8dd3d8709569ec95f351/research/intraday/forward/000003.json) arrived in event 3. Event 2 was a different forecast.

From the repository root run this with standard Python. No packages or network connection are needed. The fourth of seven ordered quantiles is the volatility median. The stored point forecast is in variance units.

```python
import json
from math import isclose, log, sqrt
from pathlib import Path

folder = Path("research/intraday/forward")
issue = json.loads((folder / "000001.json").read_bytes())
score = json.loads((folder / "000003.json").read_bytes())["body"]
assert score["issue"] == issue["hash"] and score["horizon"] == 1
forecast, = (r for r in issue["body"]["forecasts"]
             if r["symbol"] == "BTCUSDT" and r["horizon"] == 1)
actual, = (r for r in score["results"] if r["symbol"] == "BTCUSDT")
y = actual["variance"]

print(f"Observed volatility {sqrt(y):.4%}")
print("Model      Root       Median     QLIKE      QLIKE at median squared")
for name in ("controls", "reversal"):
    row = forecast["models"][name]
    f, m = row["variance"], row["quantiles"][3]
    z, w = y / f, y / (m * m)
    loss = z - 1 - log(z)
    assert isclose(loss, actual["qlike"][name], abs_tol=1e-12)
    print(f"{name:10} {sqrt(f):.4%}   {m:.4%}   {loss:.6f}   {w-1-log(w):.6f}")
```

```text
Observed volatility 56.5973%
Model      Root       Median     QLIKE      QLIKE at median squared
controls   65.5477%   52.3847%   0.039184   0.012606
reversal   65.1298%   52.0927%   0.035990   0.014550
```

Both forecasts are expressed as annualised volatility. Reversal came closer using the square root of predicted variance. Controls came closer using its median. The final column is a recalculation. Only the preceding QLIKE column was used to settle these forecasts.

This exercise checks the scoring arithmetic and links one outcome to its issue. The [full replay](forward-replay.md) checks the digests, clocks, public files, raw observations and model fits. A single hour cannot establish a ranking.

## Why the loss changes the answer

Write $y$ for realised variance, $f$ for the direct variance prediction and $m$ for the estimated median of volatility. All are positive. The rolling median uses 1,440 hours of matured variance ratios, with at least 960 valid cases. For a current forecast $f$, multiply the median ratio by $f$ and take the square root.

- **Absolute volatility error.** Moving a prediction up by a small amount helps cases above it and hurts cases below it equally per unit. A conditional median minimises expected absolute error. At probability 0.5 the pinball loss equals half the absolute error. Doubling the [published median pinball loss](evidence/summary.json) gives the median forecast’s MAE on the same cases.
- **Variance QLIKE.** The loss is $L(y,f)=y/f-1-\log(y/f)$. Its expected derivative with respect to $\log f$ is $1-E[y]/f$, conditional on the available information. The optimum targets mean variance. Taking the square root of a forecast for that mean generally gives a different number from a median of volatility. A fitted model can miss either target.

To see which cases change the result, put $z=y/f$ and $b=m^2/f$. Subtract the two losses.

$$
L(y,m^2)-L(y,f)=z(1/b-1)+\log b.
$$

When $b<1$, the squared median wins for $z<-b\log(b)/(1-b)$. Its saving is bounded by $-\log b$ for fixed $b$. Its additional loss grows without bound as $z$ increases. The implementation checks this identity on each forecast, including cases where the median wins.

## How large were the misses?

The table holds the Reversal forecasts, dates and observations fixed. Both MAE columns are annualised volatility percentage points. Direct MAE uses $\sqrt f$. Median MAE uses $m$. The QLIKE columns use $f$ and $m^2$. Wins, total loss saved and total loss added compare the squared median with the direct prediction under QLIKE. Lower losses are better.

| Period | Hours | Direct MAE | Median MAE | Direct QLIKE | QLIKE at median² | Wins | Saved | Added |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2023–25 | 1 | 21.325 | 17.396 | 0.447103 | 0.644570 | 62.75% | 13,163.06 | 33,617.49 |
| 2023–25 | 6 | 19.022 | 16.465 | 0.352812 | 0.474552 | 60.38% | 8,589.94 | 21,200.24 |
| 2026 | 1 | 17.600 | 14.887 | 0.393234 | 0.532765 | 62.02% | 3,652.77 | 8,113.29 |
| 2026 | 6 | 15.633 | 14.311 | 0.284109 | 0.349783 | 57.85% | 2,167.69 | 4,267.15 |

At one hour in 2023–25, the 65,002 wins saved 0.203 on average. The 38,582 losses added 0.871 each on average. One average loss outweighed four average wins. The mean difference is the total added minus the total saved, divided by 103,584. The 2026 rows cover January through November, with 31,968 cases per horizon.

Across [all 24 combinations](point-loss.csv) of six models, two periods and two horizons, median MAE was lower by 4.65% to 18.88%. Squared medians won 54.45% to 63.10% of QLIKE comparisons but increased mean loss by 18.17% to 44.59%. Every estimated median was below the square root of its model’s variance forecast. The models reuse targets, markets share shocks and six-hour windows overlap. These are descriptive ranges across related calculations.

## Reproduce the comparison

```sh
python -I scripts/point_loss.py
python -I scripts/point_loss.py --panel PATH_TO_RUN/panel
```

The first command uses only NumPy and pandas. It verifies the table digest, matches counts, both MAEs and original QLIKE to the study and reconciles the sums of losses. It cannot identify individual winning cases. The second requires a [private historical run](README.md#refit-the-historical-studies) and the full environment. It maps the complete UTC target dates back to cutoffs one hour earlier, then recomputes the [scores](../../scripts/point_loss.py) from all eight forecast files. The base reproduction command includes this step. No commands change the published record.
