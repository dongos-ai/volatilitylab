# Does a nonnegative weekly variance slope improve six-hour forecasts?

We chose this follow-up after observing large errors on AVAX in October 2025, before inspecting the six new markets. A negative weekly slope can lower a forecast when recent weekly variance rises sharply. We will test one restriction on the [Controls model](protocol.md). The question is whether it improves six-hour variance QLIKE against both ordinary Controls and the simpler HAR forecast. No other coefficient, penalty, horizon, threshold or model will be selected.

## Fixed samples

Use Binance spot BCHUSDT, DOTUSDT, ETCUSDT, FILUSDT, NEARUSDT and UNIUSDT with history from 1 January 2022. Retain every market. These are selected survivors on the same venue. Dates are UTC target starts, inclusive.

| Period | Dates | Use |
| --- | --- | --- |
| Before the October shock | 1 January 2023 – 30 September 2025 | Two primary comparisons |
| Stress and aftermath | 1 October 2025 – 30 November 2026 | Descriptive only because the shock was already observed elsewhere |

Pin all monthly one-minute ZIPs against provider SHA-256 before fitting. Use the [replication source rules](replication-plan.md). Keep zero-trade bars. Quarantine otherwise valid minute-aligned bars ending within their minute but before its last tick. Keep missing slots on the grid. No interpolation, return across a gap, clock repair or substitute source. Report gaps and exclusions. If a required archive, validation, fit or balanced comparison fails, report the affected result as unresolved. Retry only the same source.

Keep the [original settings](design.json), features, annualised one-minute variance target, floor and refit grid anchored at 1 January 2023 00:00 UTC. At cutoff $T$ forecast the six hours starting at $S=T+1$ hour. Refit every 168 hours per asset using only mature outcomes in the preceding 4,320 hours, with at least 2,880 valid training rows. Continue the rolling fit through the stress period. Within each period require all 24 starts, all six assets, all three forecasts and the target on every scored date. Targets must end by the exclusive period boundary. No quantile or alternate-target filter.

## One inequality and its certificate

Use the original training-window standardisation. For row $i$ let $\eta_i=a+z_i^\top b$ and $y_i>0$ be realised variance. Minimise

$$
\frac{1}{n}\sum_i\left(\eta_i+y_i e^{-\eta_i}\right)
+\frac{0.01}{2}\lVert b\rVert^2,
\qquad b_{\text{log\_168}}\ge 0.
$$

Every nonzero slope direction has positive curvature from the penalty. A pure intercept direction has positive curvature from the mean of $y_i e^{-\eta_i}$. The objective is strictly convex. Its sublevel sets are bounded because each data term has a finite minimum, the penalty bounds slopes and either intercept tail sends the loss to infinity for bounded slopes. A unique optimum exists on the closed feasible half-space.

Keep the unrestricted Controls fit if its weekly slope is nonnegative. Otherwise the restricted optimum lies on the boundary, since an interior optimum would be the unrestricted solution. Remove just `log_168`, refit the intercept and every other slope on identical rows, then reinsert a zero. For **every window**, recompute the full penalised gradient at the solution. Require feasibility, absolute intercept and free-slope gradients at most $10^{-8}$, and weekly gradient at least $-10^{-8}$ at zero or absolute value at most $10^{-8}$ when positive. Report maximum residuals and counts of refits requiring the boundary solution.

This controls only the partial derivative of log predicted variance with respect to `log_168` at fixed remaining features. A price shock can move several overlapping windows, affect other features and enter later training sets. Forecast errors remain unbounded.

## Decisions and failure analysis

For each primary date average comparator minus restricted QLIKE equally over markets and starts. Positive favours the restriction. Give each complete date equal weight. Publish daily market losses with inclusion flags. Resample both differences and the inclusion flag together in 99,999 draws of circular 14-day blocks using NumPy’s default generator seeded 197407. Sample uniform independent starts, wrap on the full period calendar and truncate to its length. Retain gaps as zero-weight dates and divide by each draw’s included count. A draw with none invalidates inference.

Use two-sided centred plus-one p-values, counting absolute bootstrap errors at least as large as the absolute observed difference. Apply Holm at 5% to the two tests. Report 97.5% basic intervals by subtracting the 0.9875 and 0.0125 quantiles of the centred draws from each estimate, using linear interpolation. Claim improvement over a comparator only with positive mean and Holm rejection. Claim improvement over both only if both pass. Keep all outcomes, including losses and unresolved comparisons.

For each period report changes by asset, each omission of one market on the same dates, and worst-week sensitivity. Group dates into seven-day buckets anchored at 1 January 2023 UTC. For each method identify its largest mean loss among complete seven-date buckets, breaking ties by earliest date. Report both contrasts with each such week omitted separately. The full comparison retains every eligible date. Report boundary counts for distinct refits serving scored starts.

Separately replay the **AVAXUSDT refit of 12 October 2025 00:00 UTC** using the already pinned [replication archives](replication/minutes.json). Compare weekly slopes and matched losses for cutoffs from that refit up to, but excluding, the next refit. This diagnosis revisits the motivating failure. It contributes no observations to either sample. No inference on the stress period, individual assets, omissions, weeks or AVAX.
