# Which part of joint reversal is new?

This is an exploratory decomposition of the [original study](protocol.md). We already know the primary and later results. During review, before these additional fits, we saw that the one-hour gain came from weeks with a positive coefficient. Replacing the joint term by a function of the existing controls, while leaving the old coefficients in place, lowered loss in each period and horizon. This note fixes the **refit** comparisons before running them. It cannot make these observations a new test sample.

## Split the feature

For shocks inside one hour let $W=\sum_i w_i$, $P=\sum_i w_i p_i$, $U=\sum_i w_i a_i$ and $R=\sum_i w_i p_i a_i$. Controls already sees $W,P,U$. Write

$$M = PU/W,\qquad K=R-M=W\,\mathrm{Cov}_{w/W}(p,a).$$

Use zero for both when there are no shocks. $M$ is a nonlinear function of three marginal statistics. Equivalently, draw a pressure and an unwind independently with replacement using probabilities $w_i/W$ and multiply the expected product by $W$. $K$ measures what changes if the two draws must refer to the same shock. It vanishes in an hour with just one shock. It can be positive or negative. This is a deterministic identity. Neither term establishes why the price moved.

## Comparisons

Use the original minute archives, eligibility rule, one-hour information gap, target, calibration cutoffs, seven-day refits, 4,320-hour training window, penalty, scaling and two evaluation periods. Score each forecast on the original balanced calendar. All four markets and both horizons stay in. Preserve eligible hours with no shock or just one shock.

1. **Direction.** Partition the original Reversal losses by the sign of the fitted coefficient on $R$ known at the forecast cutoff. Use negative and nonnegative groups. Report gain within each group and its contribution using total Controls loss as the denominator. This grouping cannot be interpreted as a trading rule.
2. **Fixed coefficients.** Replace $R$ with $M$ at prediction only using the original centre, scale and coefficient. Compare with Reversal. Also remove the standardised $R$ term from Reversal or add it to Controls, leaving every other term in place. These hybrid predictions illustrate the dependence on what is held fixed. They are never used as trained competitors.
3. **Refit.** Compare Controls plus $M$ (**Product**) with Controls plus $M$ and $K$ (**Split**). The quantity of interest is the reduction in mean QLIKE from Product to Split. Also compare Product with Reversal (one extra variable each) and with Controls. No tuning or filtering by coefficient sign. Refitting can change all coefficients. Standardising before ridge penalisation means the result can depend on this choice of basis.

For each comparison use 100 times the summed benchmark-minus-candidate loss divided by summed benchmark loss. For the two hybrids and the fixed substitution, express changes relative to total Controls loss. Report the counts of hours with zero, one or several shocks, the two horizons, both periods and individual markets. Use signed point estimates only. Do not alter the original four decisions, pilot predictions, economic accounts or study design.
