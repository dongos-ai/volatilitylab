# Did every forecast arrive before the outcome?

**Yes.** All six scheduled batches appeared on GitHub at least 38m 38s before their targets began. All 48 market and horizon cases were scored after maturity. Each includes six point forecasts and 42 predictive quantiles. These are observations from a single short trial.

[Inspect the timeline](https://dongos-ai.github.io/volatilitylab/#/intraday?section=record) · [Download the receipts](pilot.json) · [Reproduce the record](forward-replay.md)

## Publication and settlement

Times are UTC on 16 December 2026. A suffix of +1 denotes 17 December. Select a start to open the exact forecast commit. The time links show GitHub’s workflow creation records. Each lead subtracts one second for timestamp precision. The last two columns show when the outcomes became public.

| Target start | Data cutoff | Forecast public | Lead at least | 1h score public | 6h score public |
| --- | --- | --- | --- | --- | --- |
| [06:00](https://github.com/dongos-ai/volatilitylab/blob/34933ca6d5b59abc42df8e51352539927c14fc93/research/intraday/forward/000001.json) | 05:00 | [05:21:21](https://github.com/dongos-ai/volatilitylab/actions/runs/49725739565) | 38m 38s | [07:01:17](https://github.com/dongos-ai/volatilitylab/actions/runs/49739918847) | [12:02:29](https://github.com/dongos-ai/volatilitylab/actions/runs/49791923756) |
| [07:00](https://github.com/dongos-ai/volatilitylab/blob/045ca95367e024fc791cd8eff379a5fef02cde28/research/intraday/forward/000002.json) | 06:00 | [06:13:44](https://github.com/dongos-ai/volatilitylab/actions/runs/49732998028) | 46m 15s | [08:02:08](https://github.com/dongos-ai/volatilitylab/actions/runs/49749246324) | [13:02:28](https://github.com/dongos-ai/volatilitylab/actions/runs/49802872330) |
| [12:00](https://github.com/dongos-ai/volatilitylab/blob/1ec860df94a186b8714dc682ef130707390cca0f/research/intraday/forward/000005.json) | 11:00 | [11:02:30](https://github.com/dongos-ai/volatilitylab/actions/runs/49781331459) | 57m 29s | [13:02:28](https://github.com/dongos-ai/volatilitylab/actions/runs/49802872330) | [18:02:36](https://github.com/dongos-ai/volatilitylab/actions/runs/49866688968) |
| [13:00](https://github.com/dongos-ai/volatilitylab/blob/7a70f16fa0ec32f714dbd5e598b6ddd9efe285ec/research/intraday/forward/000007.json) | 12:00 | [12:02:29](https://github.com/dongos-ai/volatilitylab/actions/runs/49791923756) | 57m 30s | [14:02:16](https://github.com/dongos-ai/volatilitylab/actions/runs/49814467167) | [19:02:27](https://github.com/dongos-ai/volatilitylab/actions/runs/49879309400) |
| [18:00](https://github.com/dongos-ai/volatilitylab/blob/78948be06bb7c018c011a2fd7fa8883631045425/research/intraday/forward/000011.json) | 17:00 | [17:02:28](https://github.com/dongos-ai/volatilitylab/actions/runs/49853822009) | 57m 31s | [19:02:27](https://github.com/dongos-ai/volatilitylab/actions/runs/49879309400) | [00:02:21 +1](https://github.com/dongos-ai/volatilitylab/actions/runs/49937390055) |
| [19:00](https://github.com/dongos-ai/volatilitylab/blob/4e3d9e56574bd4d267259c6cb33c03d64847b319/research/intraday/forward/000013.json) | 18:00 | [18:02:36](https://github.com/dongos-ai/volatilitylab/actions/runs/49866688968) | 57m 23s | [20:04:41](https://github.com/dongos-ai/volatilitylab/actions/runs/49892337192) | [01:02:18 +1](https://github.com/dongos-ai/volatilitylab/actions/runs/49946938054) |

The [schedule](pilot.md) went public at [05:23:19](https://github.com/dongos-ai/volatilitylab/actions/runs/49726017678) after the first forecast but before its target. Each issue uses the [frozen estimator](https://github.com/dongos-ai/volatilitylab/tree/818758c064b11ec841c4c2df6cec938d4e07512e/src/intraday) and an exclusive data cutoff one hour before the target. Each score waits at least one minute after the full target window. The [event files](forward/) retain the original predictions, realised variance and per-model scores. [Seven GitHub signatures](forward-replay.md#verify-the-signed-forecast-times-offline) corroborate when the schedule and each forecast tree existed. Both time sources rely on GitHub.

Why do the last two score links show failed checks? Each score had to be public before GitHub could assign its run ID. The new signature check rejected the temporary mismatch between the added event and the previous receipt list. The [midnight receipt](https://github.com/dongos-ai/volatilitylab/commit/c8c7be3c58cf372b0fc1a9f19dcf9591b0804e13) and [final receipt](https://github.com/dongos-ai/volatilitylab/commit/d8c4f98ea4183d1b09709bb61f5709b760dac2e8) brought the lists into agreement. Neither update changed a forecast or score.

## Descriptive losses

Lower mean QLIKE is better. Each row weights four markets and six starts equally. The six planned six-hour windows cover only **19 distinct hours**. Every one-hour target is inside one of those longer windows. Shared events and a common refit date limit inference. There is no significance test or model selection. [Recalculate the first loss](point-loss.md#check-the-first-forecast-yourself) with standard Python.

| Horizon | Cases | Trailing | HAR | Jump | Controls | Rotated | Reversal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1h | 24 | 0.077169 | 0.085353 | 0.078988 | 0.084468 | 0.087743 | 0.084208 |
| 6h | 24 | 0.054032 | 0.045169 | 0.046382 | 0.051488 | 0.052931 | 0.051637 |

## The two sequences disagree

Seventeen of the 19 target hours enter two six-hour windows each. Only the first and last hours occur once. All fitted models use the same weekly refit date, 13 December. Even with 288 losses, this trial contains very little independent information.

Split the starts into the two sequences listed in the [schedule](pilot.md). For each horizon, subtract Reversal loss from Controls loss and average over all four markets and the starts shown. Positive favours Reversal. This breakdown was chosen after seeing the outcomes.

| Starts in UTC | Cases per horizon | 1h mean gap | 6h mean gap |
| --- | ---: | ---: | ---: |
| 06:00, 12:00, 18:00 | 12 | +0.00229983 | −0.00039914 |
| 07:00, 13:00, 19:00 | 12 | −0.00177888 | +0.00009963 |
| All six | 24 | +0.00026048 | −0.00014976 |

The sign flips between the two sequences at both horizons. Within each sequence the six-hour windows are disjoint. Across the sequences they share 17 hours. Neither sequence supplies an independent replication of the other.

## What if we repeated the same hours?

The [historical timing comparison](schedule.md) holds the forecasts fixed and shifts the six starts through all 24 hours. In 2023–25, moving the starts an hour later reversed the one-hour ranking. Those calculations use no outcomes from this pilot.

## Replaying the raw observations

The original cache and a new retrieval of the REST observations gave the same replay results with the pinned monthly archives. All 24 forecast input fingerprints and 48 price fingerprints agreed. A [separate solver](../../scripts/audit_pilot.py) reconstructed the forecasts and outcomes. We counted repeated training windows at each issue. These figures describe agreement with the ledger on the release host.

| Quantity | Values checked | Largest absolute discrepancy |
| --- | ---: | ---: |
| Predicted variance | 288 | 3.581e-10 |
| Volatility quantiles | 2,016 | 1.316e-09 |
| Realised variance | 48 | 2.22e-16 |
| QLIKE | 288 | 9.165e-11 |

<details>
<summary>Check the underlying REST responses</summary>

All 164 original response bodies matched a fresh download byte for byte. They contain 92,400 distinct market minutes, including 7,680 observed in several requests. Those copies agreed on all twelve fields. Overlapping requests do not supply additional observations.

After [replaying the study](forward-replay.md#2-retrieve-the-recorded-inputs) in a clean cache, run the following from the repository root. It checks repeated rows and hashes a list of response digests and filenames in alphabetical order. Extra cache files, a change in response formatting or a provider revision can alter this digest even when the model inputs agree.

```sh
python -IS - <<'PY'
import hashlib, json
from pathlib import Path
pages = sorted(Path("data_cache/intraday/rest").glob("*.json"))
digest = hashlib.sha256()
seen, repeated = {}, set()
for path in pages:
    raw = path.read_bytes()
    digest.update((hashlib.sha256(raw).hexdigest() + "  " + path.name + "\n").encode())
    market = path.name.split("-")[0]
    for row in json.loads(raw):
        key = (market, row[0])
        if key in seen:
            repeated.add(key)
            assert seen[key] == row
        seen[key] = row
print(len(pages), len(seen), len(repeated), digest.hexdigest())
PY
```

Expected output at release

```text
164 92400 7680 8a27efc3562491085482d9a09200d504d8c2d56ecdba227f81665fe5f0a794c4
```

</details>

## Final checkpoint

Save the final SHA-256 below separately to detect later truncation. All 18 event files and the schedule matched the public commits identified by GitHub’s server records during release verification. The hash chain is tamper-evident relative to a trusted checkpoint. Workflow records can expire, archives can change and old market inputs may become unavailable.

```text
6a42d7f5575ba3532bc3ee3df523c3a4142adaffe12d1f7b0a4d14322fbde972
```
