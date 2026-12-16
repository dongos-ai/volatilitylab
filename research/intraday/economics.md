# What would the forecasts cost to use?

The [main design](protocol.md) fixes the forecast timing, risk budget and cost grid. This note specifies the calculation and descriptive checks before computing the results. The experiment controls exposure. There is no signal for the direction of returns.

## Clock, scope and missing data

Each of the four markets has an independent account, initially one unit of quote currency in cash. Each forecast method gets its own account. Cash earns zero. The unit comparator invests all available capital at the first tradable open, holds through the sample and exits. A separate comparator stays in cash. No strategy borrows or shorts.

At UTC hour S, use only the annualised **variance** forecast for that target, with exclusive data cutoff T = S − 1 hour. Its requested risky weight is the smaller of one and 0.30 divided by the square root of the forecast. An unavailable signal requests cash. The risk state is also measured at T. No future outcome or score enters this calculation. The projections can be available even when a future return is missing.

A tradable open is the first reported trade in the minute starting at S. A missing opening minute or one with zero trades gives no fill and no new mark. Carry the existing inventory until an observable opening minute, when the **current** signal applies. The move since the previous successful mark belongs to the inventory held through the gap. Marking only these opens can miss interim drawdowns. No unobserved return is inserted as zero.

The test and transport accounts start separately at 00:00 UTC on 1 January 2023 and 1 January 2026. Liquidate at a preselected 23:00 UTC open on 31 December 2025 and 30 November 2026 respectively. Reserve the final hour for liquidation to avoid using a price from the following period. An unavailable terminal execution invalidates the result. No fallback chooses a convenient earlier exit.

## Exact proportional fees

At each observed opening, mark the existing risky and cash holdings. Write $u$ for the risky weight immediately before trading, $w$ for the requested weight **after** fees, and $c$ for the one-way cost rate. The signed trade as a fraction of pre-trade equity is

$$
d = \frac{w-u}{1+c w\,\operatorname{sign}(w-u)}.
$$

Indeed, the new fraction invested is $(u+d)/(1-c|d|)=w$. The trade cannot finance fees through borrowing at a 100% target. One-way turnover is the sum of $|d|$, including entry and liquidation. If the current and next executable prices have ratio $R=P_{\mathrm{next}}/P$, the gross holding factor is $G=1-w+wR$. The weight at the next mark is $wR/G$. Even a constant interior target therefore needs trading.

Compound the holding factors times their trading factors $1-c|d|$ and charge liquidation once. As an independent check, reconstruct the units and cash at every open. Changes in units times the execution price must explain the signed notional. Cash must cover each trade plus its fee. The final account must contain cash only. A slow inventory ledger in the tests uses a separate accounting method.

The 0, 1, 5, 10 and 25 basis point grid is a sensitivity analysis. Each value covers all assumed one-way frictions together. It does not estimate actual exchange fees, spread, market impact or slippage. Opening prints can differ from available fills. Limited depth, trading constraints, venue disruptions and stablecoin risk limit interpretation. Comparisons across coins share market shocks.

## Reading the results

- **Return** is net cumulative percentage change in wealth. Fee drag compares the same rule’s zero-cost and paid terminal returns in percentage points. Actual fees paid are a different quantity because earlier fees change subsequent invested capital.
- **Risk** is the square root of the sum of squared simple net interval returns times 8,760 divided by elapsed calendar hours. Entry or rebalancing fees belong to the interval starting at the trade. Terminal liquidation belongs to the last interval. A gap contributes one observed move over the whole elapsed time. Drawdown is the greatest percentage loss from a running peak using both pre-trade and post-trade marks, including the initial capital.
- **Target error** is the absolute distance of each account’s realised risk from 30%, in percentage points. Compute errors before averaging across markets. Monthly errors reveal offsetting misses across months. **Growth per risk** divides annualised log growth by realised risk. It is undefined for zero risk and does not adjust for serial dependence or tail risk.
- **Timing checks** attribute interval returns by UTC month, year and observable state at the start of each interval. Calendar breakdowns preserve previous holdings. Positions do not reset at month or year boundaries.
- **Turnover sensitivity** repeats the 5 bp experiment with a preselected 5 percentage point no-trade band. A target within the band of the current, drifted weight keeps the existing units. Initial trades, exits for missing signals and terminal liquidation remain mandatory. This is a separate sensitivity fixed before scoring. It does not select an optimal threshold.

All economic results are descriptive and separate from the four forecast hypotheses. Lower forecast loss alone cannot establish profitable or cost-effective trading.

## Results

The rules above were [recorded before scoring](https://github.com/dongos-ai/volatilitylab/blob/99e7f77ddafa576ef03fffae2ba685493c198ecc/research/intraday/economics.md). The [public results](evidence/economics.json) include all 92 period, model, fee and band settings. Each cell below averages **four independent accounts**. Returns are cumulative. Risk is annualised. Turnover is the sum of one-way trades as fractions of then-current capital, scaled to one year. Drawdown is the mean of the accounts’ maximum drawdowns. Pooling the balances and measuring the risk or drawdown of that combined path would answer a different question.

### January 2023 through December 2025

All columns after gross return use **5 bp one way**. The last row changes only the trading rule. Its gross return uses the same band as its paid account.

| Method | Gross return % | Net return % | Turnover ×/year | Risk % | Monthly absolute error, pp | Drawdown % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Trailing | +101.34 | +78.16 | 82.6 | 32.06 | 2.58 | 33.62 |
| HAR | +86.60 | +6.77 | 375.4 | 29.58 | 2.46 | 39.88 |
| Jump | +85.98 | +1.44 | 409.3 | 29.66 | 2.48 | 42.13 |
| Controls | +86.38 | −3.28 | 448.2 | 29.69 | 2.45 | 44.57 |
| Rotated | +86.52 | −3.80 | 452.3 | 29.72 | 2.46 | 44.69 |
| Reversal | +87.02 | −4.29 | 461.1 | 29.67 | 2.42 | 45.18 |
| Unit | +543.71 | +543.07 | 0.7 | 70.83 | 38.12 | 54.73 |
| Cash | 0.00 | 0.00 | 0.0 | 0.00 | 30.00 | 0.00 |
| Reversal, 5 pp band | +85.03 | +7.32 | 377.1 | 29.63 | 2.43 | 41.96 |

Reversal earned 0.64 percentage points more than Controls before costs and 1.01 points less after costs. Reversal paid 76.75% of initial capital in fees. Lost terminal wealth was larger at 91.31 points because each fee changed subsequent capital. Trading less with the fixed band cut annual turnover by 18.22% and improved the net result. The band also changed the return path. Applying a discount to the original fee total would miss that change.

**Risk control varied sharply within the period.** For Reversal at 5 bp the mean account-level absolute miss was 0.71 points for the whole period, 2.42 points at monthly frequency and 14.12 points in July 2023. The latter is the largest monthly average across the four markets. The mean of each market’s own worst month was 15.57 points. In July the mean risk was 35.88%, so taking the difference after averaging would hide substantial dispersion.

Every market missed one opening minute. SOL also had two opening minutes without trades, the other three markets one each. The longest interval between marks was three hours. SOL had 338 opens with missing forecasts and the other accounts 170 each. These intervals remain in the accounting even when the corresponding date cannot enter the balanced forecast comparison.

### January through November 2026

All four Reversal accounts lost money before costs. Reversal averaged **−28.64% gross** and **−44.25% net** at 5 bp. Paid returns were −44.12% for Controls, −43.39% for HAR, −27.64% for Trailing and −41.96% for Unit. The band cut Reversal turnover by 13.49% and moved net return to −42.39%. All 8,015 holding intervals in each market had an observable opening trade and a forecast. These eleven months start with reset capital and have a different length from the first experiment.

## A check using gross results alone

The following bound was derived during the audit. It uses only the zero-cost accounts. It gives a way to check the sign of the net result without possession of the source data or a second simulation.

The drifted weight at the next mark depends on the current target and price change alone. Thus changing the fee leaves all the pre-trade weights $u$ and targets $w$ unchanged for a fixed rule. For $s$ equal to the sign of $w-u$, the funding factor of a single trade is

$$
1-c|d| = \frac{1+s c u}{1+s c w},
\qquad
\log(1-c|d|) = -c\int_{\min(u,w)}^{\max(u,w)} \frac{dx}{1+s c x}.
$$

Since $x$ is between zero and one, the integrand lies between $1/(1+c)$ and $1/(1-c)$. Sum over trades, including entry and exit. Write $V_0$ for total **zero-cost** turnover $\sum |w-u|$ and $W(c)$ for terminal wealth at cost $c$. Gross holding factors cancel, giving a bound for each account.

$$
W(0)\exp\left(-\frac{cV_0}{1-c}\right)
\le W(c) \le
W(0)\exp\left(-\frac{cV_0}{1+c}\right).
$$

Average these four pairs of bounds after exponentiating. A single exponent built from mean turnover would lose the association between gross wealth and trading. At 5 bp the 2023–25 Reversal mean return must fall between **−4.321% and −4.256%**, consistent with the simulated −4.289%. The lower bound is positive at 4.668 bp and the upper bound is negative at 4.673 bp. Every nonzero trade has a strictly decreasing funding factor, so the historical break-even against cash is between **4.668 and 4.673 bp**. This narrow interval describes a mathematical constraint on a fixed sample. It carries no statistical confidence level and does not predict future trading costs or profitability.

Run this from the repository root to check using only the public accounts.

```python
import json
from src.intraday import STUDY
from src.intraday.economics_audit import cost_bounds, verify

packet = json.loads((STUDY / "evidence" / "economics.json").read_bytes())
verify(packet)
rows = packet["periods"]["primary"]["results"]
gross = next(row for row in rows if row["model"] == "reversal" and row["bps"] == 0)
for bps in (4.668, 4.673, 5):
    print(bps, cost_bounds(gross, bps))
```

The [public verifier](../../src/intraday/economics_audit.py) also checks calendar coverage, averages, drift costs, passive returns and fee bounds. These checks can reject inconsistent summaries but cannot reconstruct a price history. Given the raw opening minutes and complete one-hour forecasts, its separate replay solves for affordable holdings directly, retains cash and units, and reconciles all 368 account paths to the reported statistics. The [primary evaluator](../../src/intraday/economics.py) instead works with weight changes. Both implementations use the same study settings and inputs. This is a second calculation within the same project.
