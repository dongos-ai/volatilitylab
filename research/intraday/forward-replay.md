# How to audit a forecast after the fact

The [trial schedule](pilot.md) distinguishes three questions. Did the committed forecast exist before the price move? Can the original input values be recovered? Does a second implementation give the same answer? Each question needs a different check.

To check the scoring arithmetic in isolation, [work through the first BTC forecast](point-loss.md#check-the-first-forecast-yourself) with standard Python. The steps below cover the full record.

## 1. Verify the event order

From the checkout root with the numerical environment in the [study guide](README.md#verify-the-published-evidence-offline), run

```sh
python -I scripts/forward.py verify
python -I scripts/check_pilot.py --final
python -I scripts/check_pilot.py --final --online
```

Only the last command needs the network. During collection omit `--final` to check the available prefix. The first command checks every [numbered event](forward/), predecessor, issue time and maturity. Add `--expected` followed by a previously saved tip hash to detect a shortened or replaced chain. A digest in the same directory cannot independently establish publication.

The second command checks the schedule, estimator fingerprint, first published issue, [receipts](pilot.json) and fixed six starts. The third retrieves each public GitHub Actions record and the raw event at the associated commit. It checks the repository, workflow, event, head, creation time and actual bytes. A job need not finish before the target starts. The evidence is the time GitHub recorded the run for the commit containing that forecast. A Git author date alone is insufficient. The lead calculation subtracts a full second for timestamp precision. If the external records disappear or the API is unavailable, external verification cannot be completed.

The first forecast predates the schedule. Both were public before the first observation. The trial uses the [original issuer revision](https://github.com/dongos-ai/volatilitylab/tree/818758c064b11ec841c4c2df6cec938d4e07512e), while the current command-line wrapper protects the published research tree against accidental writes.

## 2. Retrieve the recorded inputs

The following two commands require the full [locked environment](../../requirements-lock.txt), access to public Binance spot data and adequate local storage. The first caches the historical monthly ZIPs and verifies their pinned hashes. Skip it if those files are already in `data_cache/intraday`. The second retrieves any missing REST pages, checking both the input fingerprints and the forecasts. Neither command changes the record.

```sh
python -I scripts/run_intraday.py download
python -I scripts/forward.py reproduce
```

A forecast at cutoff T reads 270 days of minutes through T exclusive, plus the prior minute’s close. The last historical month is November 2026. Subsequent pages end strictly before T. Settlement uses the close before the start S and the next 60 or 360 closes. The earliest score is a minute after the target ends. An unavailable input is a reason to leave the observation unresolved.

The provider archives have byte-level hashes. The pilot’s event digests identify the **normalised numerical inputs**. REST pages also have local byte checksums, which serve a different purpose.

| Fingerprint | Bytes hashed in order |
| --- | --- |
| Issue, per market | All UTC opening timestamps as little-endian signed 64-bit Unix microseconds, then the close, traded quote value and taker-buy quote value for each minute in row order as little-endian binary64 |
| Outcome, per market and horizon | Exactly 61 or 361 ordered close prices as little-endian binary64 |
| Estimator | Canonically serialised map of the eight file digests named in [code_hash](../../src/intraday/record.py) |
| Event | Compact UTF-8 JSON with sorted keys and a trailing newline, excluding the event’s own hash and including its predecessor |

Changes to response formatting can leave numerical inputs unchanged. A revised price can prevent replay. To check provider revisions, use a fresh private directory for both commands with `--cache DIR`. Keep retrieved files private.

## 3. Reconstruct the forecasts independently

After step 2, run the following calculation offline.

```sh
python -I scripts/audit_pilot.py --cache data_cache/intraday
```

The [audit](../../scripts/audit_pilot.py) reads raw archives and REST pages with no imports from the application. It checks minute clocks, rebuilds the information set and independently fits the five regression specifications using the profiled intercept equations. Trailing variance needs no fit. It reconstructs the last 1,440 matured error ratios for each distribution and calculates all seven quantiles from those values. At settlement it checks the price fingerprint, annualised realised variance and all six QLIKE losses. The output includes counts and maximum absolute discrepancies. Repeated training windows across issues are counted each time.

This independent path expects the complete minute grid and archive boundary for this particular pilot. It shares the statistical definition and the input prices with the issuer. Its numerical agreement cannot establish forecast quality or publication time.

## Separate manual experiments

Choose a new ledger directory and document its schedule before observing its outcomes. A clean Git checkout and a seeded minute cache are needed for issuance. Each call runs once. The market endpoint is read-only and needs no trading credentials.

```sh
python -I scripts/forward.py issue --ledger artifacts/my-record
python -I scripts/forward.py score --ledger artifacts/my-record
python -I scripts/forward.py verify --ledger artifacts/my-record
```

Issue from minute 01 through minute 54 UTC in the hour **before** the target start. A call also scores earlier mature targets. Preserve the forecast at an independently verifiable location before its start. Run `score` after the response window plus one minute. Preserve missed starts. The commands do not publish or schedule anything. Another experiment has its own chain, timing evidence and analysis. Do not combine it with the six-start study.
