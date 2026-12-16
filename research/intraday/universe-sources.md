# Replaying the market inventory

The [selection plan](universe-plan.md) preceded the [directory and ranking snapshot](universe/inventory.json). On 16 December 2026 UTC we read four pages of the [public spot archive](https://s3-ap-northeast-1.amazonaws.com/data.binance.vision?list-type=2&prefix=data%2Fspot%2Fmonthly%2Fklines%2F&delimiter=%2F), following each continuation token through the last page. The snapshot retains all 3,788 directory names. Exactly 792 matched `^[A-Z0-9]+USDT$`.

For each match we queried the bucket with `list-type=2` and the exact prefix `data/spot/monthly/klines/{symbol}/1d/{symbol}-1d-2022-11.zip`. Each complete listing contained either no keys or the ZIP and its `.CHECKSUM` file. We verified the filename and SHA-256 against that file before parsing the ZIP. A failed request could never establish absence.

| November 2022 status | Symbols | Meaning |
| --- | ---: | --- |
| `unlisted` | 448 | No ZIP in the listing |
| `ineligible` | 12 | Fewer than 30 full, active UTC dates |
| `excluded` | 18 | Passed the daily requirements but appeared in a prior panel |
| `eligible` | 314 | Passed both filters and entered the ranking |

For each listed ZIP, `days` counts distinct UTC dates with bars. A full day ends at the final millisecond. A valid day is full with positive trade count and quote volume. The monthly `quote_volume` field sums all reported daily quote volumes in USDT, including any partial days for ineligible symbols. The ranking uses exact decimal totals in descending order, with symbol ascending to break ties. The first 12 names are fixed.

For each selected symbol we listed `data/spot/monthly/klines/{symbol}/1m/{symbol}-1m-`. The [minute manifest](universe/minutes.json) covers all 708 symbol-months from January 2022 through November 2026. It gives the verified ZIP SHA-256 for 631 files. The 77 null entries mark months absent from the complete listings.

| Symbol | First listed month in window | Last listed month in window | Missing months |
| --- | --- | --- | ---: |
| BUSDUSDT | 2022-01 | 2023-12 | 35 |
| MATICUSDT | 2022-01 | 2024-09 | 26 |
| APTUSDT | 2022-10 | 2026-11 | 9 |
| APEUSDT | 2022-03 | 2026-11 | 2 |
| OPUSDT | 2022-06 | 2026-11 | 5 |
| Seven others, each | 2022-01 | 2026-11 | 0 |

A listed month can contain gaps. An absent month gives no reason for the gap. The snapshot cannot recover past directory versions, rule out ticker reuse or establish delisting dates.

## What each check establishes

- [`inventory()`](../../src/intraday/universe_sources.py) checks both published file digests and reconstructs the symbol filter, eligibility, exclusions, ranking and monthly grid offline. It relies on the recorded directory snapshot and daily summaries.
- `prepare(cache, download=False)` checks all 975 original ZIPs locally and rebuilds the daily summaries from their source bytes. With `download=True` it can fetch missing pinned files from the public archive, about 899 MB for a fresh cache. It uses the frozen digests and never repeats selection against a changing live directory.
- `reconcile(asset, cache)` is an additional check made after the first fit. Across all 360 selected November market-days it compares each daily open, high, low and close to the minutes that report trades, and compares both volume measures, both buyer volumes and trade counts to exact minute sums. All agreed. Rerunning with the check produced byte-identical daily scores.
- `load(asset, cache)` checks each monthly digest again, validates bars and counts quarantined minutes. It ignores files for unlisted months, even if those files appear in the cache later.

## What the dates can tell us

After the fits, we extracted each daily ZIP’s size and `LastModified` field from the same saved bucket listings. All 344 sizes agree with the downloaded files. The [metadata](universe-metadata.json) show 2 December 2022 UTC for 343 objects including the top thirteen. The exception is NBTUSDT at rank 314, modified on 4 January 2023 at 04:28:46 UTC, after evaluation began. Omitting this object would leave the selected twelve unchanged.

These dates describe current objects. They do not prove when a file first became public, which older versions existed or which listings are missing from the directory. We did not change any status, rank or fit in response. The metadata are separate from the pre-fit inputs.
