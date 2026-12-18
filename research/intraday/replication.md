# Does the joint term travel to other markets?

**No consistent improvement emerged.** On eight held-out assets, the one-hour result falls short of the specified 1% reduction in QLIKE. The six-hour estimate is larger, but almost its entire signed advantage comes from one market in one week. Four planned tests on an earlier calendar remain unresolved because four source bars end before they start.

We wrote the [replication plan](https://github.com/dongos-ai/volatilitylab/blob/c557324016688fd709000348cd6e28284d2fa700/research/intraday/replication-plan.md) after seeing the main study and before inspecting the new panels. Both samples use the [frozen forecast rule](protocol.md), the same UTC refit anchor, one-hour information gap and matched dates. The markets share a venue and were selected with knowledge of their survival. This is a retrospective extension by the same project.

## Eight held-out assets

ADA, BNB, DOGE, LTC, LINK, AVAX, ATOM and TRX against USDT contribute **1,421 of 1,430 dates** from January 2023 through November 2026. Each horizon has 272,832 market-hour forecasts per model. The March 2023 interruption and subsequent history requirements exclude 24–31 March. The last date cannot supply every six-hour outcome. With 2022 warm-up, 20,677,752 valid minutes include 93,435 zero-trade observations. The 648 missing minutes include eight abbreviated bars.

| Horizon | Controls QLIKE | Reversal QLIKE | Relative gain | Rotated gain | Gain omitting one market at a time |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 hour | 0.426602 | 0.426047 | +0.1300% | +0.0423% | −0.0907% to +0.2158% |
| 6 hours | 0.429054 | 0.423384 | +1.3214% | +0.1131% | −0.0477% to +1.4925% |

Positive gains mean lower mean loss than Controls. Rotated is the negative control. Removing AVAX reverses both signs. All omissions keep the original matched dates. Jump alone has lower six-hour loss than Reversal at 0.395146.

### Which effects can the data distinguish?

Let $C$ and $R$ be mean losses for Controls and Reversal. Both contrasts are in **QLIKE units**. A 1% relative gain requires $0.99C-R$ to be positive. Testing this contrast retains the uncertainty in both means.

| Horizon | Contrast | Estimate | 99.375% basic interval | Decision |
| --- | --- | ---: | ---: | --- |
| 1 hour | $C-R$ | +0.000555 | [−0.002239, +0.002173] | Sign unresolved |
| 1 hour | $0.99C-R$ | −0.003711 | [−0.004722, −0.002470] | Below 1% |
| 6 hours | $C-R$ | +0.005670 | [−0.013659, +0.011620] | Sign unresolved |
| 6 hours | $0.99C-R$ | +0.001379 | [−0.013352, +0.006683] | 1% unresolved |

All four intervals use the same 99,999 draws of 14-day circular calendar blocks, including gaps. Bonferroni retains all eight planned comparisons, including the four that failed validation. The nominal family error rate is 5%. With rare, influential observations, the block approximation may be unreliable.

### A concentration check after seeing the results

On **12–18 October 2025 UTC**, AVAX alone contributed **98.79%** of the full six-hour signed difference. Contributions can exceed 100% when losses offset elsewhere. Over those seven dates, mean QLIKE was 117.050 for Controls, 107.954 for Reversal and 0.214 for Trailing. Reversal reduced an unusually large error shared by both fitted models. This diagnostic leaves every observation in the original test.

```python
import pandas as pd

d = pd.read_csv("research/intraday/replication/daily.csv.gz")
six = d.query("cohort == 'assets' and included == 1 and horizon == 6")
week = (six.asset == "AVAXUSDT") & six.date.between("2025-10-12", "2025-10-18")
delta = six.controls - six.reversal
print(100 * delta[week].sum() / delta.sum())
```

## Earlier calendar

**The original cohort failed the clock check.** On 21 December 2020, each of BTC, ETH, XRP and LTC has a bar whose reported end precedes its start. None qualifies for the plan’s allowance for a bar ending early within its own minute. Both thresholds at both horizons remain unresolved.

A [separate rule recorded before scoring the earlier panel](https://github.com/dongos-ai/volatilitylab/blob/8399310ad9abee219ae4cfca2017991bd012823b/research/intraday/clock-sensitivity.md) quarantines exactly those four rows. This exploratory sensitivity retains 579 of 731 dates in 2020–21, or 55,584 cases per horizon. With 2019 warm-up, the grid contains 6,296,892 valid minutes. Of 16,068 gaps, 27 are abbreviated bars and four have reversed clocks. Missing inputs can affect multiple days through the 168-hour feature window.

| Horizon | Reversal gain | Rotated gain | Gain omitting one market at a time |
| --- | ---: | ---: | ---: |
| 1 hour | −0.1226% | −0.0699% | −0.2669% to +0.0259% |
| 6 hours | −0.0377% | −0.1080% | −0.0474% to −0.0205% |

These descriptive results have no formal test decisions. They cannot replace any of the four missing comparisons.

## Reproduce

From the repository root with the locked dependencies, run the first command offline. The second explicitly downloads missing archives and recomputes both reported samples. The third includes an independent calculation of the four intervals by indexing dates directly.

```bash
python scripts/replication.py verify
python scripts/replication.py replay --cache data_cache/replication --download --check
python -m pytest -q tests/test_intraday_replication*.py
```

The eight-market sample also has a [second raw implementation](warning.md#reproduce-the-diagnostic). Run `python -I scripts/audit_warning.py --cache data_cache/replication --refit` to reconstruct the common calendar and check all six daily model losses at both horizons. This extra check covers the eight assets only. It leaves the earlier clock problem open.

The [summary](replication/summary.json) records the design, source hashes, exclusions, all six models and decisions. Each [daily row](replication/daily.csv.gz) averages 24 target starts for one market and horizon. Excluded rows retain their keys and have blank losses. Only the raw replay can check inputs against the [616 provider hashes](replication/minutes.json). It uses no forecast files from the original study. Omit `--download` to require an existing cache. Use `--out` with a new directory to save another aggregate packet.
