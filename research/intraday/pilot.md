# Prospective timing trial

Decided after publishing the first batch, before any of its outcomes. The [first forecast](https://github.com/dongos-ai/volatilitylab/blob/34933ca6d5b59abc42df8e51352539927c14fc93/research/intraday/forward/000001.json) covers four instruments, six models and both study horizons. The [public workflow](https://github.com/dongos-ai/volatilitylab/actions/runs/49725739565) links its commit to a server time. All issue times below are UTC.

The planned starts on 16 December 2026 are 06:00, 07:00, 12:00, 13:00, 18:00 and 19:00. They form two sequences of three non-overlapping six-hour windows. The two sequences overlap one another. This deliberately short pilot tests recording, label delay and replay under new observations. It has very little independent statistical information. The number of forecasts is not a sample size for inference. Keep missed slots visible. Do not backdate a forecast, extend the sample based on the results or count a late upload as prospective.

- Data end at the start of the preceding hour. Use the last 270 days plus one prior minute close. Source bars are public Binance spot bars. [The issuer](https://github.com/dongos-ai/volatilitylab/tree/818758c064b11ec841c4c2df6cec938d4e07512e/src/intraday) uses the same feature set and UTC training grid as the historical study. Git revision and estimator digest identify the exact implementation. No account or trading keys are used.
- Issue and upload each batch before its target hour. Keep a separate public commit with the latest hash and record the associated public check time. A Git commit date alone is user-controlled. Offline replay can check internal integrity but cannot prove when an observation was published. Third-party timestamps must be checked independently.
- Wait through the whole target interval plus one minute. Retrieve the previous close and all intervening minute closes. Append realised annualised variance, six QLIKE scores and input digests. No score replaces its forecast. The ledger is tamper-evident given a trusted checkpoint. Someone controlling every copy of the chain could otherwise replace it or drop the tail.
- If a data fetch fails, keep the issue intact and the score pending. A future provider revision can prevent exact replay. The records refer to the bytes observed at issue and at settlement.

## Reproducible commands

From a clean checkout with the locked Python dependencies, use `python scripts/forward.py verify` to validate the public chain offline. Include `--expected HEX` to compare its tip to an independent checkpoint. The score and issue commands are manual, write new numbered JSON files and never submit an order. Use a separate `--ledger artifacts/my-record` to run another trial. The issue command also scores all mature batches before fitting.

```bash
python scripts/forward.py verify
python scripts/forward.py issue --ledger artifacts/my-record
python scripts/forward.py score --ledger artifacts/my-record
```

For a full replay, use the pinned minute cache from the archive download. Point `--cache` to that directory. The reproduction command fetches missing REST windows on demand. Use a fresh cache if you want to detect historical corrections. Compare floating-point forecasts with an absolute tolerance of 1e−12 and relative tolerance of 1e−8. The chronological price and trade value fingerprints must match exactly.
