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
