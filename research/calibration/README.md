# Correcting the level of a variance forecast

[Follow-up design](design.md) · [Earlier test scores](evidence/earlier/summary.json) · [Recent diagnostic](evidence/recent/summary.json) · [Original study](../industry/README.md)

**Can a forecast improve on variance loss and get worse at predicting volatility?** In these data it can. HAR ridge led on absolute volatility error in the [first study](../industry/README.md#nine-forecasts-on-identical-dates), yet its five-day realised variance averaged 1.50 times its predicted variance on value-weighted portfolios. A correction based on completed forecast errors reduced five-day variance loss in a different era. It also raised the absolute error a user would see in volatility units.

## From an observation to a test

The first experiment used 1990–2024 data and scored 2005–2024. That period had already suggested the question. The [local design commit](https://github.com/dongos-ai/volatilitylab/commit/55bb9223e5e7797580199777eb75caa047803f84) fixed an earlier test and its comparison family before fitting either correction. Only the two **earlier** rows receive Holm adjustment. Recent rows describe the original sample and cannot serve as a fresh test.

| Sample | Horizon | Scored origins | Final outcome | Dates | Industry forecasts |
|---|---|---|---|---:|---:|
| Earlier | 5 | 3 Jan 1967 – 21 Dec 1989 | 29 Dec 1989 | 5,776 | 57,760 |
| Earlier | 20 | 3 Jan 1967 – 30 Nov 1989 | 29 Dec 1989 | 5,761 | 57,610 |
| Recent | 5 | 3 Jan 2005 – 23 Dec 2024 | 31 Dec 2024 | 5,028 | 50,280 |
| Recent | 20 | 3 Jan 2005 – 2 Dec 2024 | 31 Dec 2024 | 5,013 | 50,130 |

Both eras use the same ten value-weighted industry portfolios from the [December 2024 archive](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library_202412_archive.html). Each starts from scratch, in 1953 and 1990 respectively. The test period runs **backward in historical time** relative to the motivating study. This removes shared observations between eras but preserves the same country, data construction, and knowledge of economic history. Future performance remains unknown.

### Why the loss functions disagree

HAR ridge fits squared error in log volatility. In an idealised population fit, exponentiating its prediction gives the conditional geometric mean of volatility. Absolute error in volatility favours the conditional median. Variance QLIKE favours the conditional arithmetic mean of squared volatility. These three functionals can differ substantially when the upper tail is long. Good absolute-error performance does not imply good variance calibration.

Let $v_s$ and $q_s$ denote realised and forecast variance at origin $s$, both floored at $10^{-12}$ for the loss. Form the ratio $r_s=v_s/q_s$ from the **raw** forecast. Suppose we multiply every forecast by a positive constant $c$. Provided no scaled forecast hits the numerical floor, the average change in QLIKE equals

$$
\overline{L(v,cq)-L(v,q)} = \bar r (1/c-1) + \log c.
$$

The derivative $(c-\bar r)/c^2$ changes sign at $c^\star=\bar r$. The reduction in loss is $c^\star-1-\log c^\star$. This uses the **mean of the ratios**. The ratio of the means shown in the dashboard is a separate diagnostic that gives higher weight to dates with larger forecasts. For example, if $q=(1,4)$ and $v=(2,4)$, the QLIKE-optimal factor is 1.5 while the aggregate variance ratio is 1.2.

### A feasible rule with delayed feedback

At close $t$ take the last 504 raw forecasts for that industry, horizon and model whose outcomes mature **by** $t$. In a complete panel the corrected forecast is

$$
\widetilde q_t=q_t\left(\frac{1}{504}\sum_{j=0}^{503} r_{t-h-j}\right).
$$

At five days the latest eligible ratio is from $t-5$, even if $t-1$ had an exceptional move. New ratios always use uncorrected predictions. A 525-session warm-up supplies enough completed forecasts for both horizons and preserves the phase of the 21-session refit clock. A separate check reconciles each recent raw loss with the original study. The [production estimator](../../src/evaluation/calibration.py) searches sorted maturity dates. The [independent verifier](../../scripts/check_inference.py) uses a queue indexed by trading session.

## Results

Define $D$ as mean raw HAR QLIKE minus corrected HAR QLIKE. Positive values favour correction. The other conventions match the [original inference](../industry/README.md#dependence-asymmetry-and-sensitivity), including averaging across industries before sampling 63-session blocks, 9,999 draws and pointwise basic intervals.

| Sample | Days | D | Reduction | 95% interval for D | Raw p | Holm p |
|---|---:|---:|---:|---:|---:|---:|
| Earlier | 5 | +0.11853 | 21.60% | [+0.04222, +0.17334] | 0.0031 | **0.0062** |
| Earlier | 20 | +0.03127 | 9.91% | [−0.03253, +0.07912] | 0.2763 | 0.2763 |
| Recent | 5 | +0.07728 | 16.64% | [+0.03787, +0.10922] | 0.0003 | — |
| Recent | 20 | +0.01809 | 5.07% | [−0.04294, +0.06166] | 0.5171 | — |

### What does it cost?

| Sample | Days | Volatility MAE before → after (pp) | Mean realised variance / mean forecast variance before → after |
|---|---:|---:|---:|
| Earlier | 5 | 4.273 → 4.982 | 1.553 → 0.936 |
| Earlier | 20 | 3.265 → 4.038 | 1.341 → 0.926 |
| Recent | 5 | 5.741 → 6.366 | 1.504 → 0.965 |
| Recent | 20 | 4.858 → 5.949 | 1.369 → 0.913 |

The correction moved all four aggregate variance ratios closer to one and overshot in each case. It increased volatility MAE every time. Applying it to GJR worsened QLIKE in every panel. This is why the rule is kept in the study and never applied automatically to a user's risk calculation.

### What survives a different choice?

The full 504-session window was fixed in advance. Columns for 252 and 126 sessions show sensitivity. Each entry is mean QLIKE, with lower values preferred.

| Sample | Days | Model | Raw | 504 | 252 | 126 |
|---|---:|---|---:|---:|---:|---:|
| Earlier | 5 | HAR | 0.54887 | 0.43033 | 0.43948 | 0.44866 |
| Earlier | 5 | GJR | 0.40894 | 0.41284 | 0.41951 | 0.42736 |
| Earlier | 20 | HAR | 0.31555 | 0.28428 | 0.29460 | 0.29480 |
| Earlier | 20 | GJR | 0.25812 | 0.27535 | 0.28156 | 0.27773 |
| Recent | 5 | HAR | 0.46434 | 0.38706 | 0.39356 | 0.40914 |
| Recent | 5 | GJR | 0.35574 | 0.35670 | 0.35935 | 0.36860 |
| Recent | 20 | HAR | 0.35688 | 0.33879 | 0.37540 | 0.39335 |
| Recent | 20 | GJR | 0.28239 | 0.30052 | 0.32327 | 0.34076 |

- At five days in the earlier sample, all ten industries, 21 of 23 years and all five non-overlapping starting offsets favoured correction. Removing each year in turn left $D$ between 0.08726 and 0.13205. Across block lengths 21, 63, 126 and 252, raw p ranged from 0.0013 to 0.0043.
- At twenty days, nine industries, 14 of 23 years and all twenty offsets favoured correction. Dropping 1987 reduced $D$ to 0.00383. Raw p ranged from 0.2074 to 0.2955. The apparent consistency across offsets is less persuasive once their shared outcomes are considered.
- In the recent twenty-day sample, both shorter correction windows worsened QLIKE. Even the fixed 504-day improvement reversed when 2020 was omitted. The loss difference fell to −0.00374. These diagnostics leave the original estimates unchanged.

## How much of the benchmark gap was scale?

Fit one **hindsight** constant per industry and model using all scored outcomes. Subtract the implied constant gain for GJR from that for HAR, then average across industries. This exact accounting exercise describes the raw QLIKE gap. It uses future outcomes and supplies no tradable forecast or bound on the feasible rule.

| Sample | Days | Raw HAR − GJR | Difference in constant gains | Residual gap |
|---|---:|---:|---:|---:|
| Earlier | 5 | 0.13992 | 0.12373 | 0.01620 |
| Earlier | 20 | 0.05743 | 0.05140 | 0.00603 |
| Recent | 5 | 0.10860 | 0.08255 | 0.02604 |
| Recent | 20 | 0.07449 | 0.05204 | 0.02246 |

For example, the earlier five-day constant gains were 0.13030 for HAR and 0.00657 for GJR. Their difference accounts for 88.4% of the original gap under this decomposition. The remaining gap is positive in every row. Table entries are rounded independently.

## Reproduce

From the repository root with the [full environment](../../README.md#reproduce-results), run

```bash
python scripts/run_industry.py calibrate --download --jobs 4 --check
python scripts/check_inference.py --run RUN_DIR
```

Replace `RUN_DIR` with the directory printed by the first command. It contains separate `earlier/` and `recent/` ledgers. The independent pass checks membership, maturities, all raw and corrected daily losses, aggregate MAE and variance ratios for each window. To avoid the source download, `python scripts/run_industry.py verify` replays the public loss and inference calculations for both studies.
