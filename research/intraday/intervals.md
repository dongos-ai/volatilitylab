# Does matching the calibration history change the interval result?

**Post hoc sensitivity.** We examined the original coverage results and a preliminary matched-history calculation before choosing this comparison. The [forecast study](protocol.md) and its four primary decisions stay unchanged.

Matching the history barely moves the unconditional benchmark. **The simpler HAR model is the more demanding comparison.** In 2023–25 the mean 80% interval score favoured HAR over Reversal by 0.288 percentage points at one hour and 0.177 at six hours. In January–November 2026 the overall HAR gaps are small and both uncertainty intervals include zero. There is little here to justify the extra pressure features for this task.

[Daily sufficient statistics](intervals/daily.csv.gz) · [All estimates and intervals](intervals/summary.json) · [Standalone calculation](../../scripts/interval_audit.py) · [Tests](../../tests/test_interval_audit.py)

## One maturity rule, two histories

At cutoff T, targets ending in the past 1,440 hours through T are eligible. A target from cutoff t matures at t + 1 + h hours, including the information gap. Missing observations stay in their original hourly slots. Each method needs at least 960 valid observations. All methods use the same [complete target dates](evidence/daily.csv.gz) for evaluation.

- **Reversal and HAR** each estimate the 10th and 90th percentiles of realised variance divided by that model's prediction. Multiply these ratios by the current variance prediction, take square roots and multiply by 100.
- **Unconditional** uses the same transformation of the two direct variance quantiles without forecast scaling. A realised variance can be valid even when a missing feature blocked a forecast.
- **Matched** keeps exactly the mature rows with a valid Reversal prediction and outcome when computing the direct variance quantiles. HAR has the same forecast availability. Matching neither extends the window nor changes which forecasts are scored.

The unmatched history has additional observations for 6,452 of 103,584 one-hour cases and 6,472 of 103,584 six-hour cases in 2023–25. The largest difference is 337 hours at either horizon. Matching increases 80% coverage by 0.054 and 0.056 percentage points respectively. In 2026 all 31,968 cases at each horizon already use identical histories.

## Score the misses as well as the width

For observed annualised volatility y and bounds L and U in percentage points, the proper interval score is

```text
score = (U − L) + 10 × max(L − y, 0) + 10 × max(y − U, 0).
```

Lower is better. The two penalties charge for the distance of each miss. Endpoints count as covered. This score equals ten times the sum of the 0.10 and 0.90 pinball losses. The script checks that identity on every case in a panel rebuild and on every daily total offline. It also reconciles coverage, width and both endpoint losses with the [original report](evidence/summary.json) for each existing model and volatility state.

Coverage is a percent. Width, mean penalties, score and gaps use annualised volatility percentage points. The gap is benchmark score minus Reversal score, so a positive gap favours Reversal. Brackets show pointwise 95% basic intervals. Displayed components are independently rounded.

| Period | Hours | Model | Coverage [95%] | Width | Below | Above | Score | Gap [95%] |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| 2023–25 | 1 | Reversal | 79.58 [78.90, 80.29] | 51.35 | 4.96 | 35.50 | 91.81 | — |
| 2023–25 | 1 | HAR | 79.50 [78.78, 80.25] | 50.98 | 4.86 | 35.68 | 91.52 | −0.288 [−0.458, −0.115] |
| 2023–25 | 1 | Unconditional | 77.32 [75.94, 78.77] | 69.78 | 6.02 | 48.05 | 123.84 | +32.034 [+27.205, +36.380] |
| 2023–25 | 1 | Matched | 77.38 [75.99, 78.83] | 69.69 | 5.97 | 48.10 | 123.76 | +31.950 [+27.113, +36.324] |
| 2023–25 | 6 | Reversal | 79.28 [78.32, 80.24] | 49.20 | 5.26 | 30.90 | 85.36 | — |
| 2023–25 | 6 | HAR | 79.41 [78.43, 80.39] | 48.93 | 5.26 | 30.99 | 85.19 | −0.177 [−0.351, −0.006] |
| 2023–25 | 6 | Unconditional | 76.66 [74.95, 78.43] | 67.23 | 6.85 | 41.60 | 115.68 | +30.318 [+24.920, +35.075] |
| 2023–25 | 6 | Matched | 76.72 [75.00, 78.50] | 67.18 | 6.79 | 41.67 | 115.65 | +30.282 [+24.881, +35.041] |
| 2026 | 1 | Reversal | 79.85 [78.81, 80.85] | 45.65 | 3.77 | 26.66 | 76.09 | — |
| 2026 | 1 | HAR | 79.82 [78.68, 80.93] | 45.60 | 3.76 | 26.66 | 76.02 | −0.069 [−0.300, +0.180] |
| 2026 | 1 | Both unconditional | 77.52 [74.22, 81.02] | 62.89 | 5.73 | 38.36 | 106.98 | +30.894 [+18.690, +40.000] |
| 2026 | 6 | Reversal | 79.67 [77.99, 81.48] | 44.06 | 3.91 | 20.49 | 68.46 | — |
| 2026 | 6 | HAR | 79.60 [77.87, 81.47] | 44.03 | 3.98 | 20.55 | 68.56 | +0.107 [−0.109, +0.324] |
| 2026 | 6 | Both unconditional | 77.50 [73.21, 82.11] | 58.38 | 6.60 | 32.65 | 97.64 | +29.186 [+15.964, +39.122] |

## Conditions known at the cutoff

A high state means that the market's trailing 24-hour log mean variance exceeded its prior 75th percentile over 720 hours, with at least 480 valid values. All other scored cases are ordinary. The table reports coverage for each model, the number of cases where the unconditional method has extra history, and selected paired score gaps. The JSON includes state-specific widths, penalties, scores and intervals for every model.

| Period | Hours | State | Cases | Extra | Reversal % | HAR % | Unconditional % | Matched % | HAR gap [95%] | Matched gap [95%] |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2023–25 | 1 | High | 26,679 | 1,025 | 79.83 | 79.56 | 72.84 | 72.84 | −0.015 [−0.489, +0.445] | +60.023 [+45.967, +73.464] |
| 2023–25 | 1 | Ordinary | 76,905 | 5,427 | 79.49 | 79.48 | 78.88 | 78.95 | −0.382 [−0.540, −0.228] | +22.211 [+19.497, +24.799] |
| 2023–25 | 6 | High | 26,679 | 1,030 | 79.29 | 79.29 | 71.08 | 71.12 | +0.024 [−0.389, +0.425] | +55.728 [+39.427, +70.817] |
| 2023–25 | 6 | Ordinary | 76,905 | 5,442 | 79.28 | 79.45 | 78.60 | 78.66 | −0.246 [−0.411, −0.081] | +21.455 [+18.188, +24.676] |
| 2026 | 1 | High | 7,354 | 0 | 80.81 | 80.76 | 70.90 | 70.90 | −0.462 [−1.151, +0.342] | +65.274 [+30.008, +99.570] |
| 2026 | 1 | Ordinary | 24,614 | 0 | 79.56 | 79.54 | 79.50 | 79.50 | +0.048 [−0.205, +0.291] | +20.622 [+17.143, +24.129] |
| 2026 | 6 | High | 7,354 | 0 | 77.09 | 76.99 | 67.28 | 67.28 | +0.492 [+0.019, +1.085] | +63.702 [+23.713, +102.966] |
| 2026 | 6 | Ordinary | 24,614 | 0 | 80.45 | 80.38 | 80.56 | 80.56 | −0.009 [−0.202, +0.192] | +18.874 [+14.095, +23.644] |

At six hours in the 2026 high state, Reversal covered 77.09% [72.96, 80.86] and the matched benchmark covered 67.28% [55.74, 76.40]. Reversal was slightly wider, 57.17 versus 54.93 points. Averaged over all 7,354 cases, its upper-tail penalty was 43.04 versus 112.58. HAR also reduced this penalty to 43.18. A model that adapts to recent volatility can help in these conditions without requiring the proposed reversal mechanism.

## Uncertainty and reproduction

For each period draw 9,999 samples of whole UTC dates in circular 14-day blocks, with seed 197407. All markets, horizons, models and states share each draw within a period. Keep dates without observations at zero weight. Divide each resampled sum of hits or paired score differences by the corresponding resampled case count. This weights cases equally within a state even when one date contains many more high-state observations. Reflect the bootstrap percentiles about the observed estimate to form basic intervals.

These intervals describe sampling variation under one dependence assumption, conditional on the fitted forecasts. They do not adjust for inspecting multiple states or choosing this analysis after observing results. Calendar blocks cannot guarantee protection against persistent changes in volatility. The nominal 80% forecast band and uncertainty about its empirical coverage answer different questions.

```sh
python -I scripts/interval_audit.py
python -I scripts/interval_audit.py --panel "$RUN/panel"
python -m pytest -q tests/test_interval_audit.py
```

The first command uses only NumPy, pandas and the Python standard library. It checks the packet and reconstructs the summaries from 5,720 rows, one per calendar date, state and horizon. Each row gives counts, the maximum extra history, and model-specific totals for covered cases, width, the two distance penalties and both endpoint losses. Empty groups remain zero. An offline check cannot independently establish how the matched subset was formed.

For a full reconstruction set `RUN` to the fresh folder printed by `python scripts/run_intraday.py run --check`. The second command also requires PyArrow. It checks the private panel manifest, recalculates bounds on the full hourly clock and compares the daily totals. Both the NumPy and native-engine panels reproduced this packet. Add `--out artifacts/interval-check` to write a separate copy to a new folder. The interval script makes no network requests.
