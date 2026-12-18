# Could we have seen the extrapolation before scoring the forecast?

This is a retrospective diagnostic. We have already seen the [AVAX failure](influence.md), the previous market comparisons and the success of a simple trailing forecast in that week. We chose the checks below with that knowledge, before counting alerts on the full history. They do not change the forecast models, the decision family or any live issue.

## What information is available?

Use the [eight-market extension](replication.md), six-hour horizon only. The scheduled UTC starts run from 1 January 2023 through 30 November 2026. At a cutoff T one hour before each start, take the same weekly fit F as Controls. The most recent eligible training cutoff is F minus seven hours. Include exactly the complete training rows whose target ends in (F − 4,320 hours, F]. Keep gaps in calendar time. Use the original logged 24-hour and 168-hour mean variances, including the original hourly variance floor. The current row needs complete features. It need not have a known target.

Check two rules separately, with strict inequalities. Set their limits at each refit using that market’s eligible training rows. Do not update a limit between refits.

- **Gap.** Warn if log weekly variance minus log daily variance exceeds its training maximum. Exceeding the maximum of this linear combination puts the input outside the convex hull of the training features. A value inside the range gives no assurance that the point is inside the hull.
- **Levels.** Warn if log weekly variance exceeds its own training maximum or log daily variance falls below its own training minimum. These are the two individual movements that can widen the gap.

Count warnings among all available forecasts. Also count consecutive runs within each market, breaking on a missing hour. Check the first 142 cutoffs of the AVAX fit beginning at 00:00 UTC on 12 October 2025 separately from the final 26. The six training labels from the shock were already mature at this refit. Its first forecast target starts at 01:00 UTC. Report the first warning of each kind in that fit, if any.

## What would reacting have cost?

For each rule substitute **Trailing** for **Controls** only when that rule warns. Use each existing point forecast unchanged. Check the six original model losses against the published market-day means on the 1,421 balanced dates. Only these dates enter loss comparisons. The inclusion decision never enters a warning. Quantify the number of scored warnings, how often the substitution lowers QLIKE, total loss saved and incurred, mean QLIKE and relative change against Controls. Report always using Trailing and always using HAR alongside the alternatives.

Report the full sample, individual markets, all markets without AVAX, and all markets excluding 12–18 October 2025 by target date. Also show January 2023 through September 2025 and January–November 2026 separately. These intervals overlap and share fitted histories. Do not add a fitted threshold, select a rule by its result, use later prices to label a current warning or infer independent trials from runs of consecutive hours.

An alert tells us that an input crosses a particular historical limit. It does not tell us which forecast will win. Both the rule and the fallback were motivated by the same event. Any change in loss is a counterfactual description. It establishes neither prospective efficacy nor trading profit.
