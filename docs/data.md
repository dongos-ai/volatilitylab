# Market data

The sections below describe the daily ticker data in [the data layer](../src/data/).
For research archives, see the [minute bars](../research/intraday/minutes.json),
[trade and quote sources](../research/intraday/tape.md), [second exchange](../research/intraday/venue.md),
[additional markets](../research/intraday/universe-sources.md) and
[US industry portfolios](../research/industry/protocol.md). The study views work from published summaries.

## Provider

The data layer talks to a replaceable `MarketDataProvider` interface
(`src/data/providers.py`): `fetch(ticker, start, end)` returns a standard daily price frame for
the inclusive date range, and `version()` identifies the source for the manifest. Two providers
exist:

| Provider | Selected by | Network | Notes |
|---|---|---|---|
| `YFinanceProvider` (`yfinance` 1.7.0) | data source "Market data" (`data.mode: market`) | yes, on a cache miss or "Refresh data" | Yahoo Finance daily bars; free, no API key |
| `SyntheticProvider` | data source "Synthetic demo data" (`data.mode: synthetic`) | never | simulated prices, labelled SYNTHETIC DEMO DATA |

The yfinance adapter is a prototype adapter for free data. Another provider (for example a
licensed, point-in-time source) can be added by implementing the same two methods; nothing
above the data layer depends on Yahoo Finance.

Rules every provider follows:

* It never substitutes another ticker (tickers are only trimmed and upper-cased; `BRK.B` is
  not rewritten to `BRK-B`, although the error message suggests Yahoo's spelling for a dotted
  share class A-C) and never fabricates rows.
* Any listing Yahoo Finance covers can be requested: a symbol has 1 to 15 ASCII characters,
  letters, digits, `.`, `-` and `&`, and starts with a letter or digit
  (`^[A-Z0-9][A-Z0-9.\-&]{0,14}$`), so exchange suffixes such as `VOD.L`, `RELIANCE.NS`,
  `TATAMOTORS.NS`, `M&M.NS` or `7203.T` are accepted exactly as typed. Non-ASCII input is
  rejected before upper-casing (Unicode case mapping could turn it into a different symbol).
* Failures raise `TickerNotFoundError` (no data for the symbol and range) or
  `DataProviderError` (network, rate limit, HTTP error, unexpected response) with a readable
  message. yfinance is made to raise instead of silently returning an empty frame.
* **There is no automatic fallback to synthetic data.** After a download failure the run stops
  and the message says how to switch to synthetic data explicitly.
* Only completed sessions are returned. Yahoo reports each listing's current regular trading
  period (start and end, in the exchange's time zone); if the last bar belongs to that period
  and the period ended less than 30 minutes ago (or has not ended), or its close is still
  missing, the bar is dropped with a note. The 30 minutes (`FINAL_CLOSE_GRACE`) let official
  closes and closing-auction prices arrive (the London auction uncrosses at about 16:35, after
  the 16:30 period end); it is the same margin as the fallback rule (16:30 against New York's
  16:00 close). This works for every exchange (Tokyo closes at 15:30, so its bar is final from
  16:00). After local midnight the reported period is already the next day's; a last bar of the
  previous session that still has no close (Yahoo sometimes lists it with volume but no prices)
  is then dropped with the same note, instead of being reported later as a removed row. When
  the provider reports no trading period, the fallback rule drops the current day's bar before
  16:30 local exchange time (New York time when the data carry no time zone) or while its close
  is missing.
* yfinance's own in-process response cache is cleared before every download, so the recorded
  retrieval time is truthful.

## Provider metadata and currency

After each download the Yahoo adapter reads the response's metadata
(`Ticker.history_metadata`; no extra request, and the lazily loaded `tradingPeriods` key is never
touched) and records, in `DataMeta` and in the cache metadata JSON:

| Field | Source | Example |
|---|---|---|
| `currency` | `currency`, exactly as reported | `USD`, `GBp` (British pence), `JPY`, `INR`, `ZAc`, `ILA` |
| `exchange` | `fullExchangeName`, else `exchangeName` | `NasdaqGS`, `LSE`, `NYSE` |
| `instrument_type` | `instrumentType` | `EQUITY`, `ETF`, `MUTUALFUND` |
| `exchange_timezone` | `exchangeTimezoneName` (valid IANA zones only) | `America/New_York`, `Europe/London` |
| `trading_period_start` / `_end` | `currentTradingPeriod.regular` at retrieval, ISO-8601 with offset | `2026-09-30T08:00:00+01:00` |

Prices are in the listing currency, which can be a minor unit: London listings are usually
quoted in pence (`GBp`, 1/100 of a pound), Johannesburg in `ZAc` and Tel Aviv in `ILA`. The data
layer passes the code on unchanged and never converts a price; the interface formats it (see
[frontend.md](frontend.md)). Missing values are `null`; when Yahoo reports no currency the data
notes say so. Synthetic data have no currency (simulated price units). Metadata never change a
price. Three uses go beyond description:

* **Instrument type.** Symbols that Yahoo lists as `CRYPTOCURRENCY`, `CURRENCY`, `FUTURE`,
  `INDEX` or `OPTION` are refused with a plain message ("VolatilityLab analyses stocks and ETFs
  ..."): they trade on other calendars (crypto every day of the year) or are not securities, so
  the 252-session annualisation would be wrong. The search never offers them; this catches typed
  symbols. Mutual funds stay allowed.
* **Benchmark timing.** When the listing's exchange closes before the benchmark's on the same
  calendar date (from the time zones and session ends; for example Tokyo, London, Frankfurt or
  Riyadh against SPY), each session uses the benchmark's previous close, the latest one known at
  the listing's close, with a note. Same-date alignment would give a forecast made at the
  listing's close information from later that day. US listings, listings without metadata and
  synthetic data keep the same-date alignment.
* **Unfinished bars** (see Provider above).

## Adjustment convention

The adapter requests `history(auto_adjust=False, actions=True, repair=False)`. Yahoo's `Close`
is split-adjusted but not dividend-adjusted and `Adj Close` is split- and dividend-adjusted.
For every row:

```
adj_factor = Adj Close / Close
open, high, low, close = Open, High, Low, Close  x  adj_factor
raw_close = Close        volume = Volume (split-adjusted by Yahoo)
```

so all four prices share one factor and are back-adjusted to the most recent session (the
latest session is, up to rounding, unadjusted). Returns, features, targets and backtest fills all
use these adjusted prices; adjusted and unadjusted series are never mixed. If Yahoo returns no
`Adj Close`, `adj_factor = 1`, the prices are split-adjusted only, and a note says that returns
exclude dividends.

Consequences:

* **Revisions.** Because the adjustment is anchored to the latest session, the entire history
  is rescaled whenever a new dividend or split occurs. Ratio-based features and returns are
  essentially unchanged by such a rescaling, but the price levels are not.
* **Not execution prices.** Adjusted opens and closes are a total-return approximation; they are
  not the prices at which anyone could have traded on those dates. The backtest discloses this.
* **Rounding.** Yahoo rounds `Adj Close`, so between corporate actions `adj_factor` is constant
  only up to about 1e-7 relative noise (observed for SPY). It is not smoothed.

## Quality checks

`clean_and_validate` (`src/data/quality.py`) never fills, interpolates or invents a value.

Removed (reported as warnings):

* rows without a valid date;
* duplicate dates (the first occurrence is kept);
* rows with a missing, non-finite or non-positive open, high, low or close. The return on the
  next remaining session then spans the gap;
* market data only: provider placeholder bars (`placeholder_bars_removed`): zero volume, open =
  high = low = close, and a provider close equal to the previous one. Yahoo inserts them on some
  non-US exchanges' holidays (for example Tokyo, Johannesburg, Mumbai); kept, they would add
  zero returns to volatility windows and count as sessions toward horizons and tiers. A
  zero-volume day whose price changed is a real session and is kept.

Flagged but kept:

| Code | Rule |
|---|---|
| `unsorted_input` (info) | rows arrived out of order and were sorted |
| `missing_sessions` | gaps of two or more consecutive weekdays without data (single missing weekdays are usually holidays and are not flagged; no exchange calendar is used) |
| `ohlc_inconsistent` | `high < low`, or open/close more than 0.5 % outside `[low, high]` |
| `suspicious_return` | `abs(ln(close_t / close_{t-1})) > 0.40` |
| `zero_volume` / `invalid_volume` | volume exactly 0 (Yahoo reports missing volume as 0) / missing or negative |
| `stale_prices` | five or more consecutive identical provider closes |
| `calendar_mismatch` | benchmark sessions missing from the stock inside the stock's own date span (a note instead of a warning for a listing on an exchange that closes before the benchmark's: its own holidays and trading week differ by design, and its benchmark inputs use the previous close) |

The run stops with `DataQualityError` if nothing usable remains and with
`InsufficientHistoryError` if fewer than 63 clean sessions remain (`BASIC_MIN_SESSIONS`, about
three months of trading, the floor of even a basic analysis); the message states how many
sessions are available, since when, that 63 are needed, and that a newly listed security can be
tried again later (or an earlier start date chosen if the provider has older data). Above that
floor the depth of the analysis depends on the history: 1,300 sessions (`data.min_sessions`)
and the walk-forward requirement give the full analysis, 558 a short-history analysis and 63 a
basic analysis (defaults; see [methodology.md](methodology.md), section 14). Date ranges must
start on or after 1970-01-02, end after they start, and span at least 92 calendar days
(`MIN_RANGE_DAYS`, about the 63 sessions of a basic analysis; a tested model needs about 558
sessions, 2.2 years); a future end date is clamped to today with a note. When the history starts
at the chosen start date, the hint about the next tier suggests an earlier start date rather than
waiting for more trading history.

**Volume.** Yahoo reports missing volume as 0. If a volume feature has no value at all after the
feature warm-up (zero or missing volume throughout), the volume features are left out of the
models for that run, with the warning "Volume data are missing for TICKER, so volume-based
inputs were left out". Tickers with usable volume keep every feature.

**Benchmark calendar.** A benchmark input that cannot be computed on the listing's sessions (for
example a listing that trades on Sundays against a Monday-Friday benchmark, when no exchange
times are known, so every 20- or 60-session window contains a missing day), or that is missing
throughout the first training window, is left out of that run with a warning naming it.

Every finding appears in the Overview's data notes, in the warnings, in the manifest and in the
report.

## Cache

`ParquetCache` (`src/data/cache.py`) stores the raw provider frame, before cleaning, under
`AQRT_CACHE_DIR` (default `data_cache/`):

```
data_cache/yfinance/SPY__2016-01-01__2026-09-30.parquet   # raw standardised frame
data_cache/yfinance/SPY__2016-01-01__2026-09-30.json      # provider, version, retrieved_at, range, content_sha256,
                                                          # currency, exchange, instrument_type, exchange_timezone,
                                                          # trading_period_start, trading_period_end, ...
```

Characters outside `A-Z a-z 0-9 . _ -` become `_` in file names (`M&M.NS` is stored as
`M_M.NS__...`); the metadata JSON keeps the exact symbol and is checked against the key.

* The key is the exact requested range, so a request that ends "today" is a new key each day.
* A cache hit returns the frame as originally downloaded and keeps the original `retrieved_at`;
  the data notes say that the data came from the cache and when they were downloaded.
* Entries are verified against their SHA-256 content digest and their key; anything unreadable,
  inconsistent or modified is treated as a miss and downloaded again.
* An entry written before provider metadata were recorded (its JSON has no `currency` key) is a
  miss: it is downloaded again once, and the new entry carries the metadata (`currency: null` if
  the provider reported none, which is a hit from then on). If that download fails (offline, rate
  limit), the older cached copy of the same provider's data is used, the note says the listing
  currency is unknown, and the entry is left for the next attempt.
* Writes are atomic (temporary file, then rename) and serialised within the process.
* Refreshing is always explicit: "Refresh data" in the interface (`action: "refresh"` in the API)
  or `--refresh` on the command line downloads again and overwrites the entry. "Retrain models"
  recomputes with the cached data.
* Synthetic data are regenerated deterministically on every run and are never cached.

Each run also records a snapshot hash of the cleaned frame (SHA-256 of its CSV form with ten
significant digits) in the manifest, so two runs can be checked for identical input data.

## Synthetic demo mode

`generate_synthetic_ohlcv(ticker, start, end, seed)` (`src/data/synthetic.py`, generator
`synthetic-v2`) produces simulated daily bars for offline demonstrations and tests:

* A market factor shared by all synthetic tickers of a seed: a two-state (calm/stress) Markov
  volatility regime and GARCH(1,1) innovations with Student-t(5) shocks. Each ticker adds its own
  beta, drift and idiosyncratic GARCH noise, seeded from the seed and `zlib.crc32(ticker)`.
* OHLC is consistent by construction (overnight gap plus intraday path, high and low drawn from
  the Brownian-bridge extremes), volume rises with the absolute return and the volatility level,
  `adj_factor = 1`, and there are no dividends or splits.
* Deterministic and range-independent: the value on a date depends only on (ticker, seed, date),
  so extending the end date appends sessions without changing earlier ones. NumPy does not
  promise identical random streams across releases, so outputs can change with the NumPy version
  (recorded in the provider version string).
* Synthetic mode is used only when explicitly selected (form, `AQRT_DEFAULT_MODE=synthetic` for
  the form's initial value, `data.mode: synthetic`, or `--synthetic`). Every view shows a
  SYNTHETIC DEMO DATA banner, observed series are relabelled "Simulated", charts carry a
  watermark, export file names start with `SYNTHETIC_DEMO_DATA_`, CSV exports start with a
  `# SYNTHETIC DEMO DATA` line and JSON exports carry `"data_mode": "SYNTHETIC DEMO DATA"`.
* The ticker is only a label for the random stream; synthetic prices are not observations of the
  named security.

## Limitations

* **Not point-in-time.** Free Yahoo Finance data can be corrected or revised without notice and
  reflect today's view of history (adjustments, symbol changes, delistings). A backtest on them is
  not what an investor could have seen at the time.
* **Survivorship.** Delisted securities are often unavailable, and the suggested ticker list
  contains well-known companies that still exist.
* **End-of-day only.** No intraday data, no live prices; the last session is a completed daily
  close.
* **Holidays and gaps.** Without an exchange calendar, an isolated missing trading day is not
  detected; after any gap the next return spans several sessions.
* **Corporate actions.** The correctness of split and dividend adjustment is the provider's; an
  unadjusted split appears as a suspicious return and is flagged, not repaired.
* **Rate limits and outages.** Yahoo Finance may throttle or fail; VolatilityLab reports the
  failure with advice and never switches to another source on its own.
