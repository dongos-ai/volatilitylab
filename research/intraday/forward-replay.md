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

### Verify the signed forecast times offline

What survives if the workflow pages disappear? For the seven relevant commits, [GitHub tested a temporary merge](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#pull_request). The logs of the checkout step identified the merge objects. For the schedule and all six issues, GitHub signed a message containing the **entire tree ID**, the base commit, the forecast or schedule commit, and a time. We saved the [seven detached signatures](signatures/receipts.json). Sequence zero denotes the schedule.

For example, the [first forecast](forward/000001.json) was in the tree GitHub signed at **05:21:18 UTC**. GitHub created the [workflow record](https://github.com/dongos-ai/volatilitylab/actions/runs/49725739565) at 05:21:21. The target opened at 06:00. Across the seven records, signature times precede workflow creation by two to five seconds. We retain the later workflow times and subtract one second when reporting the publication lead.

In a **full Git clone**, use the same numerical environment as above, plus Git, `gpg` and `gpgv`. A source ZIP lacks the original commit objects. The temporary merge objects themselves are unnecessary.

```sh
git fsck --full --no-reflogs --no-dangling
python -I scripts/verify_signatures.py
```

The [verifier](../../scripts/verify_signatures.py) compares each file byte for byte with its historical blob. It reconstructs the signed message in memory from the head tree, the original parents and metadata from the base commit. It requires a valid signature from the expected key with a creation time equal to the signed commit time. A one-second change breaks the check. The separate [API verification time](https://docs.github.com/en/rest/commits/commits#get-a-commit) can be later. The script uses a temporary keyring and does not import anything into your personal keyring.

The [archived public key](signatures/github.asc) comes from [GitHub’s documented key endpoint](https://docs.github.com/en/authentication/managing-commit-signature-verification/about-commit-signature-verification). Our signing fingerprint is `968479A1AFF927E37D1A566BB5690EEEBB952194`. To check the trust anchor separately, inspect the verifier and repeat with a copy obtained directly from GitHub.

```sh
curl -q -fsSL https://github.com/web-flow.gpg | python -I scripts/verify_signatures.py --key -
```

The signatures corroborate **existence by the signed time**, assuming GitHub’s key, clock and intact Git history. They cannot establish when a reader could access a file, what a model knew, or whether the forecast was any good. Both timestamps depend on GitHub. [GnuPG’s verification tool](https://www.gnupg.org/documentation/manuals/gnupg/gpgv.html) trusts the given keyring without checking revocation or expiry. Recheck the fingerprint against an independent source when deciding whether to trust it. A future key rotation may change what GitHub serves.

### An optional cross-check in an archive

[GH Archive](https://www.gharchive.org/) keeps hourly copies of public GitHub events. Its entry for the [13:00 forecast](forward/000007.json) identifies the exact commit at **12:02:24 UTC**, five seconds before the [workflow record](https://github.com/dongos-ai/volatilitylab/actions/runs/49791923756). The [push event](https://docs.github.com/en/rest/using-the-rest-api/github-event-types#pushevent) includes the branch and its new commit. The archive preserves a separate copy of a GitHub timestamp. Both timestamps depend on GitHub. The archive file itself was last modified at 13:05:04 UTC, after the forecast window had opened.

For each of the six forecast commits, we checked the archive file named for its UTC publication hour. Only the 13:00 batch appeared in its corresponding file. The [events feed can lag](https://docs.github.com/en/rest/activity/events#list-public-events) and an absent event cannot establish that a forecast was late. The trial uses the same workflow check for every batch.

<details>
<summary>Match the archived push to the forecast bytes</summary>

Run this from a full Git clone with Python and curl. It downloads an 8.3 MB compressed file into memory, checks its exact digest before decompression and prints only the matching timestamp and commit. A source ZIP or a shallow clone may lack the earlier commit.

```sh
python -I - <<'PY'
import gzip, hashlib, io, json, subprocess
from pathlib import Path

url = "https://data.gharchive.org/2026-12-16-12.json.gz"
raw = subprocess.check_output([
    "curl", "-q", "-fsSL", "--max-time", "60", "--max-filesize", "9000000", url
])
assert hashlib.sha256(raw).hexdigest() == "68a026036c16ce398d2b41119f4736c51d7ddbf59d3de776a7b6e1ba1a1cd510"
with gzip.GzipFile(fileobj=io.BytesIO(raw)) as archive:
    event, = (json.loads(line) for line in archive if b'"30335617931"' in line)
assert event["public"] and event["type"] == "PushEvent"
assert event["repo"]["name"] == "dongos-ai/volatilitylab"
assert event["payload"]["ref"] == "refs/heads/research/intraday-volatility"
sha = event["payload"]["head"]
assert sha == "7a70f16fa0ec32f714dbd5e598b6ddd9efe285ec"
path = "research/intraday/forward/000007.json"
issue = subprocess.check_output(["git", "show", f"{sha}:{path}"])
assert issue == Path(path).read_bytes()
assert event["created_at"] == "2026-12-16T12:02:24Z"
assert json.loads(issue)["body"]["start"] == "2026-12-16T13:00:00+00:00"
print(event["created_at"], sha, "matches issue 7")
PY
```

</details>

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
