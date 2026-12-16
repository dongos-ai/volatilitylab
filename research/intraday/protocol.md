# Does a rapid reversal identify less persistent volatility?

Recorded before scoring these markets. Archive headers, data availability and API schemas were inspected first. This is a retrospective, internally designed study. The Git record distinguishes the original tests from follow-up analysis. No claim of independent registration, discovery priority or real-time availability of revised bars is implied.

## Mechanism and identifying limits

A large move that follows aggressive order flow and promptly unwinds could reflect temporary pressure. A move of the same magnitude that persists could convey more information about future volatility. The prediction is a negative incremental effect of the rapidly reversed component and lower forecast loss after accounting for shock size, trading activity and unconditional reversal. A thin book can produce price impact, but so can news. A price and volume proxy alone cannot identify a liquidity shock.

Use [Binance's public spot archive](https://github.com/binance/binance-public-data) and the fixed [settings](design.json). Four liquid survivors quoted against USDT define a convenience sample. There is no claim to represent the full market. The first year supplies history. Test on 2023–25. Repeat the frozen rules in January–November 2026 as a separate temporal check. No tuning on either set. Periods share markets and rolling training data.

## Clock and target

Index each observation by target start S (UTC hour). The information cutoff T = S − 1 hour is exclusive. The most recent return ends immediately before T. No bar in [T,S) enters the features. Score the mean hourly sum of squared one-minute close-to-close log returns over [S,S+h), h = 1,6. Annualise by 8,760 and floor the variance at 1e−8. A secondary proxy uses five-minute closes on the same clock. A missing bar invalidates the affected return. Keep the wall clock and require full feature windows. Never bridge a missing hour or replace a gap with a zero return. Report exclusions. Provider bars with explicitly zero trades are observations, flagged separately.

Fit per symbol and horizon at 00:00 UTC on 1 January 2023 and every 168 hours in cutoff time, extending the same grid back through warm-up and forward for live use. At refit F take only targets ending in (F − 4320 hours, F], with complete inputs and at least 2,880 training rows. No labels from the forecast block can alter a fit. During the week update features with new completed hours. Rolling evaluation can use matured earlier test labels.

## A deliberately nested comparison

Let r be a minute return, V its traded quote value, b twice taker-buy quote value divided by V minus one (zero for zero volume), and v the hour's raw sum of squared returns. Define a shock if r² exceeds 4v/60. Use the first 55 minutes only so each has a full five-minute response inside the hour. For each shock define

- w = r²/v, with zero contribution for a flat hour.
- a = min(1,max(0,−sum of the next five returns / r)).
- p = max(0,sign(r)b) · |r| / (|r| + sqrt(v/60) · V / mean(V)). The mean is over the hour. Assign zero pressure when V is zero.

The candidate R = sum(w p a) measures **joint** reversal and directional pressure. Its controls already include sum(w), sum(w p) and sum(w a). These are bounded, backward-looking summaries at the cutoff. The response cannot see the target. Overlapping events may share response minutes.

1. **Trailing** uses the last 24 hours of variance.
2. **HAR** uses log mean variance over 1, 6, 24 and 168 hours, plus sine and cosine of target hour and weekday.
3. **Jump** adds the positive share of v above finite-sample bipower variation, downside share and the signed hourly log return divided by sqrt(v). Bipower uses π/2 times 60/59 times adjacent absolute products. The share is a proxy, not a test for an individual jump.
4. **Controls** also includes the log ratio of hourly to trailing 24-hour mean quote volume, the absolute net taker imbalance and the three marginal summaries above.
5. **Rotated** adds a negative control, replacing a in the joint feature with its circular shift by 27 places over all 55 eligible minutes (including non-shocks, with zero response for a flat minute).
6. **Reversal** adds R to Controls. No rotated term enters this fit.

All fitted forecasts minimise average variance QLIKE with a log link, unpenalised intercept, window-local standardisation and L2 slope penalty 0.01/2 times the squared norm. Retain every result even if a simpler model wins. Report coefficient direction and variation. Inspect high versus ordinary trailing volatility, with a threshold determined solely from trailing history.

## Decision rule

The family has four two-sided tests. Compare Reversal with Controls and Jump at each horizon in 2023–25. For each UTC date average comparator minus candidate loss across assets and target hours. All methods must share the same complete calendar days across both horizons and four assets. Positive favours Reversal. Resample whole date vectors in 14-day circular blocks for 9,999 draws with the same sampled dates in each comparison. Preserve gaps on the original calendar by resampling numerators and inclusion indicators jointly. Use centred plus-one p-values, basic pointwise 95% intervals and Holm adjustment across four tests at 5%. Vary blocks as specified. Report by year, symbol, non-overlapping six-hour offsets, alternative proxy and leave-one-year-out. Treat all other analyses as descriptive. Do not promote gains against a weaker model to evidence of an incremental effect.

## Distribution and decision checks

At T use only matured forecast errors with outcomes ending in (T − 1440 hours, T]. Require at least 960. Estimate seven quantiles using empirical realised-to-predicted variance ratios for each model, symbol and horizon. Report pinball loss, interval coverage and width in volatility units. Compare to a rolling unconditional distribution. Overlap and shifts preclude distribution-free coverage guarantees.

For a separate hypothetical risk budget, target 30% annualised volatility per market using 1-hour forecasts, clipped long-only to [0,1]. Compare with constant unit exposure and cash. Use next available hour-open prices after the one-hour information gap. Include allocation drift and initial and terminal trading costs. Trade only when an open is observable, carry through unavailable execution prices, and move to cash on missing signals at available opens. Never filter this calculation by future target completeness. Report turnover, drawdown, realised risk, compounded performance and sensitivity to one-way proportional costs. No shorting, lending income, leverage or order submission. Open prints are hypothetical fills.

## Direct observations and prospective separation

On the first UTC day of each quarter from 2023–26, inspect [public trade and top-of-book samples](https://docs.tardis.dev/downloadable-csv-files/data-types) for BTC and ETH on Binance spot and Kraken USD. Use local arrival clocks, strict prior quotes and report staleness. Compare shock pressure with pre-event spreads and displayed depth within market-day. This separate diagnostic probes the mechanism, with a different sample and no causal claim. Record coverage and source fingerprints. Keep raw files local.

Live forecasts use the same clock and parameters. Commit forecasts before their target starts. Keep matured outcomes in separate append-only records. Public commits anchor the local hash chain. Suppress late issuance and separate retrospective examples from the prospective record. A short live sample tests the procedure only.
