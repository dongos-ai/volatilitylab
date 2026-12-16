# Could the hourly adjustments fit on the displayed book?

The [cost study](economics.md) uses the opening print as a reference execution price. A print does not tell us how much could have traded. This follow-up checks how often the first displayed level alone was too small to cover the model’s requested adjustment, and what a one-minute delay would have changed. We have seen the hourly forecasts, hypothetical accounts and the two previous event studies. We have not inspected the new quote files. This is a descriptive diagnostic with no hypothesis tests and no change to the original forecasts or returns.

## Quote sample

Use the [Tardis Binance spot archive](https://docs.tardis.dev/historical-data-details/binance) for BTCUSDT, ETHUSDT, SOLUSDT and XRPUSDT. Sample the first UTC day of March, June, September and December 2023–25 and of March, June and September 2026. These 15 dates cover the remaining quarter months through November 2026. None were used for either earlier quote study. The four-market minute archives contain the same dates. Freeze hashes for all 60 quote files before scoring. Withhold a complete result if a required file cannot be obtained and validated. No substitutions.

For each asset and date use all 23 whole hours S from 01:00 through 23:00 UTC. Midnight has no prior quote in that day’s file. Select the last top-of-book message with local arrival strictly before S. Require age at most two seconds, finite positive sizes and prices, and bid below ask. A later invalid update replaces any earlier valid one. Count every unusable observation separately. Follow the [original reconstruction](tape.md) on ties and arrival times.

## Size the change before observing an opening trade

Use only Reversal’s one-hour risk target from the [fixed design](protocol.md), with no minimum trade band. Use the same historical schedule of opening marks through the preceding tradable hour, including its missing-signal rule. Let P and v denote that last observed opening price and its post-trade risky weight. The current desired weight w is known from the forecast at S − 1 hour. The current opening price, its availability, and all later quotes are excluded from sizing.

At prior midpoint M the drifted weight is

$$
u=\frac{vM}{(1-v)P+vM}.
$$

Treat $|w-u|\leq 10^{-12}$ as no request. Otherwise use the best ask A for an increase or best bid B for a decrease. Write X for that side price, D for its displayed base-asset quantity, and C for hypothetical account equity in USDT immediately before this adjustment. Under midpoint marking and no additional fee, a signed change of q base units would leave cash $(1-u)C-qX$ and marked wealth $C+q(M-X)$. The target therefore requires

$$
q=\frac{C(w-u)}{M+w(X-M)}.
$$

Check the identity and cash and unit feasibility independently. A request fits when $|q|\leq D$. Size each observation separately at C = 10,000, 100,000 and 1,000,000 USDT. Capital is reset for this comparison. The underlying historical inventory weights remain hypothetical. Neither the calculation nor a displayed size establishes a fill.

## Latency sensitivity and interpretation

Keep q and its direction fixed. Repeat the size check at the latest strictly prior quote at S + 60 seconds, with the same age limit. Report missing delayed quotes separately. On paired observations count fits at each clock and transitions in both directions. Report the signed difference between the selected side and the decision midpoint, in basis points of that midpoint, positive for an adverse price. Also compare the decision side with the first trade price in the opening minute, strictly as an ex post reference, when available. Compare prices even for requests that exceed displayed size. These are marginal quotes, never volume-weighted fill estimates.

Report denominators, direction counts, fit fractions, counts of missing observations, and the distribution of marginal price differences. Separate assets and the two original calendar periods. Pool requests with equal weight within each table. Publish only aggregates and file fingerprints. No order placement, simulated profit extrapolation, claims about deeper levels, or recommendation about trade size follow from these sparse snapshots.
