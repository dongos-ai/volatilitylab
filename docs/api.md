# HTTP API reference

The FastAPI application in `src/api/` serves a JSON API under `/api` and, when `web/dist`
exists, the built web frontend on the same origin. Start it with `python -m src.api`
(default `http://127.0.0.1:8000`). Research and education only; not investment advice;
end-of-day data, not live prices.

* **Contract.** Every response type named below is an interface in `web/src/api/types.ts`; the
  backend mirrors each one with a Pydantic model of the same name and field names
  (`src/api/models.py`).
* **Numbers.** Numeric fields carry the pipeline's full-precision floats. Volatility and returns
  are decimals (0.2 = 20 %). Fields documented as display strings (for example `Card.value`,
  `Fact.value`) are pre-formatted by `src/reporting` and passed through unchanged. Dates are
  ISO `YYYY-MM-DD`; timestamps are ISO-8601 UTC.
* **Errors.** Every non-2xx response except those of `POST /api/runs` and `POST /api/watchlist`
  has the body `ApiError = {status, error: Message}`. Unknown routes, runs, jobs, charts, scenes and exports
  give 404; invalid query parameters give 400; a wrong method gives 405; unexpected failures give
  500 with the plain text "The server could not complete this request. The error was logged on the
  server." and `error.details: null` (the traceback goes to the server log). Only a server started
  with `AQRT_ERROR_DETAILS=1` (local debugging; never the public site) adds the exception text and
  the traceback in `error.details`. A view, chart, scene or export that the run's
  [analysis tier](#analysis-tiers) does not have is also a 404, with `error.kind = "info"`, the title
  "Not available in this analysis", a plain reason in `error.text` and the tier explanation in
  `error.extra` (never a traceback). The public site's [visitor limits](#visitor-limits) answer
  429 with an `ApiError` too, on `GET /api/tickers/search` and also on `POST /api/runs` and
  `POST /api/watchlist` (whose other answers stay `RunResponse` / `WatchlistResponse`).
* **Caching.** Run results live in an in-memory LRU keyed by data mode and configuration hash.
  Its size is `AQRT_MAX_CACHED_RESULTS` (default 12, enough for a full watchlist next to the run
  being viewed; at least 3, at most 100; a value that is not an integer means the default).
  Serialised view, chart, scene and export payloads are kept in a second LRU (256 entries) and
  dropped when their run leaves the results cache. A run that is no
  longer in memory answers 404 on every run endpoint; its files stay in the artifacts directory
  and it stays listed in the history. The 404 text says so in plain words ("This analysis is no
  longer loaded: the server keeps the 12 most recent results. ... Press Analyse with the same
  settings to recompute it (identical numbers).").
* **Plain messages.** Message texts name an analysis by ticker, data kind and horizon (for example
  "SPY, synthetic demo data, next 5 trading days") or a comparison by its number of tickers, never
  by an internal job or batch id (the ids are in the `job_id` / `batch_id` fields). A success
  message reads "SPY analysis finished in 8.4 s (run <run_id>)." Button names in messages are the
  current ones ("Analyse", "More settings", "Compare").
* **Interactive documentation.** FastAPI also serves `/openapi.json` (local) and the `/docs`
  (Swagger UI) and `/redoc` pages. Those two pages load their scripts and styles from
  cdn.jsdelivr.net, so they need internet access; the API and the rest of VolatilityLab do not.

## Summary

| Method | Path | Query parameters | Success response | Other statuses |
|---|---|---|---|---|
| GET | `/api/health` | none | 200 `Health` | |
| GET | `/api/meta` | none | 200 `Meta` | |
| GET | `/api/tickers/validate` | `symbol` (string, at most 64 characters) | 200 `TickerValidation` | 400 |
| GET | `/api/tickers/search` | `q` (1-40 characters after trimming), `limit` (1-20, default 10) | 200 `TickerSearchResponse` | 400; 429 (visitor limit) |
| POST | `/api/runs` | body `RunRequest` | 200 or 202 `RunResponse` | 409, 422 `RunResponse`; 429 `ApiError` (visitor limit); 500 |
| GET | `/api/jobs/{job_id}` | none | 200 `Job` | 404 |
| GET | `/api/jobs/{job_id}/events` | none | 200 `text/event-stream` of `Job` | 404 |
| GET | `/api/runs` | none | 200 `RunsIndex` | |
| GET | `/api/runs/{run_id}` | none | 200 `RunHeader` | 404 |
| GET | `/api/runs/{run_id}/glance` | `horizon` (int, optional) | 200 `GlanceView` | 400, 404 |
| GET | `/api/runs/{run_id}/overview` | none | 200 `OverviewView` | 404 |
| GET | `/api/runs/{run_id}/forecasts` | `horizon` (int, optional) | 200 `ForecastsView` | 400, 404 (also: not in this tier) |
| GET | `/api/runs/{run_id}/regimes` | none | 200 `RegimesView` | 404 (also: not in this tier) |
| GET | `/api/runs/{run_id}/importance` | none | 200 `ImportanceView` | 404 (also: not in this tier) |
| GET | `/api/runs/{run_id}/backtest` | none | 200 `BacktestView` | 404 (also: not in this tier) |
| GET | `/api/runs/{run_id}/backtest/trades` | `strategy` (`buy_hold`, `vt_hist`, `vt_ml`; default `vt_ml`) | 200 `TradeLog` | 400, 404 (also: not in this tier) |
| GET | `/api/runs/{run_id}/notes` | none | 200 `NotesView` | 404 |
| GET | `/api/runs/{run_id}/charts/{chart_id}` | see [Charts](#charts) | 200 Plotly figure JSON | 400, 404 |
| GET | `/api/runs/{run_id}/scenes/{scene_id}` | `horizon` (int, optional; landscape only) | 200 `VolatilityLandscapeScene` or `RegimeSpaceScene` | 400, 404 |
| GET | `/api/runs/{run_id}/exports/{name}` | none | 200 file download | 404 |
| POST | `/api/watchlist` | body `WatchlistRequest` | 202 `WatchlistResponse` | 409, 422 `WatchlistResponse`; 429 `ApiError` (visitor limit); 500 |
| GET | `/api/watchlist` | none | 200 `WatchlistIndex` | |
| GET | `/api/watchlist/{batch_id}` | none | 200 `WatchlistBatch` | 404 |
| GET | `/api/watchlist/{batch_id}/events` | none | 200 `text/event-stream` of `WatchlistBatch` | 404 |
| GET | `/{path}` | none | built frontend (`web/dist`) with SPA fallback | 404 |

## Meta and validation

### `GET /api/health`

`Health = {status: "ok", version, frontend_built}`. `frontend_built` is true when
`web/dist/index.html` exists. The Docker health check calls this endpoint.

### `GET /api/meta`

`Meta`: application name and version, the disclaimers shown on every view (research and
education only, not investment advice; end-of-day data, not live prices; plus the synthetic-data
explanation when the default mode is synthetic), the default data mode
(`AQRT_DEFAULT_MODE`), the form defaults (`FormInputs`), today's date, the earliest accepted
start date (1970-01-02), the options of every select (data modes, the curated ticker list,
benchmarks including "none", horizons, models with Markdown descriptions, refit choices 5, 10,
21, 42, 63, point-model layouts, chart windows), numeric limits of every field, help text per
field and the glossary.

### `GET /api/tickers/validate?symbol=`

Offline format check (no provider is contacted). `TickerValidation = {ok, symbol, error,
known_name}`: `symbol` is the trimmed, upper-cased symbol when valid (it is never replaced by a
different symbol), `error` the reason when not, `known_name` the company name when the symbol is
in the curated list. Any listing Yahoo Finance covers can be typed: up to 15 characters of ASCII
letters, digits, `.`, `-` and `&`, so exchange suffixes (`VOD.L`, `RELIANCE.NS`, `7203.T`) and
symbols such as `M&M.NS` are valid. An invalid symbol is still a 200 with `ok: false`; a value
longer than 64 characters is a 400.

### `GET /api/tickers/search?q=&limit=`

Find any stock or ETF by company name or symbol (`src/api/search.py`).
`TickerSearchResponse = {query, results: TickerSearchResult[], source, note}` with
`TickerSearchResult = {symbol, name, type: "stock" | "etf", exchange, currency, in_builtin_list}`.

1. **Built-in list first** (offline, instant): exact symbol, then symbol prefix, then company-name
   substring, case-insensitive (`.` and `-` count as equal in symbols, so `brk.b` lists `BRK-B`
   as a result to pick; nothing is substituted). These entries are US listings (`currency: "USD"`).
2. **Yahoo Finance search** (`yfinance.Search(q, max_results=limit, news_count=0, lists_count=0,
   recommended=0, include_cb=False, raise_errors=False, timeout=5)`), kept only for
   `quoteType` `EQUITY` (`"stock"`) and `ETF` (`"etf"`): indices, mutual funds, crypto,
   currencies, futures and options are dropped, and so is any symbol VolatilityLab could not
   analyse exactly as written. Symbols are exactly as Yahoo lists them; `name` is `shortname`,
   else `longname`; `exchange` is `exchDisp`, else `exchange`; `currency` only when Yahoo reports it.
3. De-duplicated by symbol (a built-in entry also found online takes Yahoo's exchange) and cut to
   `limit`. When the built-in matches already fill `limit`, Yahoo is not asked.

`source` is `"mixed"` (built-in matches plus the online search), `"yahoo"` (online only) or
`"builtin"` (built-in list only). The online search shares yfinance with the price downloads and
never blocks them: it waits at most about 2 seconds for the provider lock. If a download holds it
longer, or the search fails, times out or is rate-limited, the answer is the built-in matches
with `source: "builtin"` and `note: "Online search is unavailable right now; showing the built-in
list. You can still type any symbol."`; after a failure the online search rests for 30 seconds.
Successful online answers are cached per normalised query and limit (256 entries, 10 minutes).
`AQRT_ONLINE_SEARCH=0` turns the online part off (then `note` says so). `q` is trimmed (inner
whitespace collapsed) and must have 1 to 40 characters; a missing or empty `q`, a longer one, or a
`limit` outside 1-20 is a 400. No API key is needed. On the public site every search counts
toward the [visitor limits](#visitor-limits) (per visitor and across all visitors); over them the
answer is a 429 `ApiError` with `Retry-After`, and the frontend then keeps the built-in list with
a note instead of showing an error.

## Runs and jobs

### `POST /api/runs`

Body `RunRequest = {inputs: FormInputs, action: "run" | "refresh" | "retrain"}`.

* `run`: if a result for the identical configuration (same data mode and configuration hash) is
  in memory, answer **200** `{status: "cached", run_id, messages}` without recomputing; otherwise
  start a job.
* `retrain`: always start a job; market data come from the local cache when available.
* `refresh`: always start a job and download the market data again (for synthetic data the
  series is regenerated identically, and the message says so).

Responses (all `RunResponse`):

| Status | Body | Meaning |
|---|---|---|
| 200 | `{status: "cached", run_id, messages, hints}` | identical configuration already computed |
| 202 | `{status: "queued", job_id, hints}` | a job was started; follow it with the job endpoints |
| 409 | `{status: "busy", job_id, messages}` | a job or a watchlist comparison is already queued or running; nothing new was started (one at a time). The message says "An analysis of SPY is still running (analyses run one at a time). ..." or, while a comparison runs, "A comparison of 3 tickers is still running ..."; then `job_id` is null (`RunResponse` has no `batch_id` field) |
| 422 | `{status: "invalid", errors, hints, messages}` | the body or the form values are invalid (missing body, malformed JSON, invalid ticker or dates, out-of-range numbers); nothing ran. When a run is active, `messages` says "Nothing was run. The views still show the previous analysis (ticker, data kind, next h trading days)." |

On the public site one more answer is possible, and it is **not** a `RunResponse` but the usual
`ApiError` (like every other non-2xx answer outside this table):

| Status | Body | Meaning |
|---|---|---|
| 429 | `ApiError {status: 429, error: {kind: "warning", title: "Please wait a moment", text}}`, header `Retry-After: <seconds>` | the visitor's limit of new analyses (or the shared market-data limit) is reached; nothing was started. `text`: "This free public site limits how often new analyses can start so it stays available for everyone. You can start another analysis in about 5 minutes. Nothing was started; what you are viewing now is unchanged." See [Visitor limits](#visitor-limits) |

Order of checks: the body structure (422), then the busy rule (409, answered before the form
values are validated), then the form values (422), then the cache rule (200, never limited), then
the [visitor limits](#visitor-limits) (429), then a new job (202).
`hints` never change the input; for example a dotted symbol in market mode gets a hint with
Yahoo Finance's hyphen spelling. Numeric limits (also in `Meta.limits`): volatility target
5-30 %, commission and slippage 0-100 bps, rebalance band 0-20 %, cash rate 0-10 %, minimum
training size 252-2,520 sessions, calibration size 126-756, holdout fraction 0.15-0.50, regime
states 2-8, synthetic seed 0-1,000,000, refit frequency one of 5, 10, 21, 42, 63.

### `GET /api/jobs/{job_id}`

`Job = {job_id, status: "queued" | "running" | "succeeded" | "failed", action, ticker, mode,
progress (0..1), message, run_id, error, messages, created_at, finished_at}`. On success
`run_id` names the new run. On failure `error` is a `Message` whose title says what happened
(market-data provider failure, no data for this ticker, invalid ticker (also a symbol Yahoo lists
as a cryptocurrency, currency, future, index or option), not enough price history, no usable
price data (every bar of the listing lacks prices, for example a delisted listing; the text says
to check the symbol or try later), other research error, unexpected error). An unexpected error
says "An unexpected error stopped the research run. It was logged on the server; please try again
later." with `details: null`; the exception text and traceback are included only with
`AQRT_ERROR_DETAILS=1`. A provider failure lists
advice (try again later; or continue offline with "Try the offline demo (synthetic data)" or the
"Synthetic demo data (offline)" data source under More settings, then Analyse) and never switches
to synthetic data. The server keeps the last 20 jobs; an unknown or
pruned job id is a 404 (for example after a server restart).

### `GET /api/jobs/{job_id}/events`

Server-Sent Events. Each change of the job produces one event `data: <Job JSON>`; a
`: keepalive` comment is sent about every 10 seconds without changes; the stream ends after the
event that reports the finished job. Unknown job: 404 (JSON, not a stream).

### `GET /api/runs`

`RunsIndex = {active_run_id, cached: CachedRun[], history: Table}`. `cached` lists the runs in
memory, most recently used first (at most `AQRT_MAX_CACHED_RESULTS`, default 12), including
runs computed by watchlist comparisons. `history` is the SQLite experiment store, newest
first (up to 50 rows), with the analysis tier (`tier`: its label, such as "Short-history
analysis"; `tier_code`: `full` / `short` / `basic`, rows recorded before the tiers existed are
full analyses), the listing currency (`currency`: the provider's code, "simulated price units"
for synthetic runs, "not reported"), holdout QLIKE values, verdicts (fewer test points in a
short-history analysis; empty in a basic one, which has no model), data coverage, configuration
hash, data snapshot hash and whether the run can still be opened.

### `GET /api/runs/{run_id}`

`RunHeader`: run id, `is_synthetic`, `synthetic_banner` (non-null for synthetic runs), the
`StatusStrip` (ticker, data mode, first and last session, provider and version, retrieval time,
cache use, training cutoff of the latest forecast model and when its last label became
observable, calibration and holdout dates, run id, creation time, configuration hash, horizon,
model, the analysis `tier` and `tier_label`, and the provider's listing `currency`, `exchange` and
`instrument_type`), the computed horizons, the selected horizon, the `FormInputs` that reproduce
the run, messages from the last action, stage timings, the `tier` (`AnalysisTierInfo`) and
`available_views` (see [Analysis tiers](#analysis-tiers)). Opening a run also makes it the
active run.

A finished short-history or basic analysis adds a message after the success message whose title
is the tier label and whose text is the tier explanation (kind `warning` for a short-history
analysis, `info` for a basic one); the job's `messages` carry the same.

## Analysis tiers

The pipeline decides how deep a run can go from the usable daily history (`ResearchResult.tier`,
docs/methodology.md section 14); the API never changes that decision and always shows it.

| Tier | When (default settings) | `available_views` | `horizons` |
|---|---|---|---|
| `full` ("Full analysis") | at least 1,300 sessions and the walk-forward fits | all six views | the walk-forward horizons |
| `short` ("Short-history analysis") | at least 558 sessions | all six, except `regimes` / `backtest` when the run could not compute them | the walk-forward horizons |
| `basic` ("Basic analysis") | at least 63 sessions | `overview`, `notes` | `[5, 20]` (the horizons with a typical move) |

`RunHeader.tier = AnalysisTierInfo = {tier, label, sessions, first_session, explanation,
requirements: {full, short, basic}}` comes from the pipeline unchanged (`requirements` are the
sessions each tier needs with the run's settings; the plain `explanation` says why this tier and
what is and is not included). `StatusStrip.tier` / `tier_label` repeat it on every view.

A basic analysis has no model: `StatusStrip.training_cutoff`, `training_cutoff_label_date`,
`calibration_start`, `calibration_end`, `holdout_start` and `holdout_end` are null and
`model_label` is "No model (basic analysis)". Its Overview has only the cards that can be computed
(latest close, latest return, recent volatility, the simple EWMA estimate, the typical move, and
how volatile the stock is versus its own short history), the price chart, `charts.recent_forecast:
null`, and the landscape scene when there are enough rows.

A short-history analysis keeps every view of a full one, and its caveat
(`src.reporting.summary.short_history_caveat`: sessions, the full-analysis requirement, "fewer test
points, so these results are less reliable") is shown wherever results are summarised: in
`ForecastsView.holdout.callout.extra`, first in `RegimesView.warnings`, `BacktestView.warnings` and
`ImportanceView.caveats`, and as the first protocol fact ("Analysis tier") of the Forecasts view,
whose protocol facts are the short-history profile's settings (`ResearchResult.effective_config`:
for example a 252-session minimum training size and two development folds). The Overview cards and
the glance carry the tier from `src/reporting`. Full-analysis payloads are unchanged apart from the
added fields.

What does not exist in a tier is a 404 `ApiError` (kind `info`, title "Not available in this
analysis", the tier explanation in `error.extra`) with a plain reason, for example "Model
forecasts and their test results are not available in a basic analysis: a model can only be
tested honestly with about 558 sessions (about 2.2 years) of history; XYZ has 331 usable daily
sessions since 2025-06-05 (about 1.3 years)." In a short-history analysis the reason is the
pipeline's own note (for regimes) or warning (for the backtest). This check comes before any
parameter check (`/forecasts?horizon=7` of a basic analysis is a 404, not a 400):

| Needs | Views | Charts | Scenes | Exports |
|---|---|---|---|---|
| a model (full / short) | `forecasts`, `importance` | `recent_forecast`, `forecast`, `fold_metric`, `per_year`, `rolling_coverage`, `forecast_scatter` | | `predictions_h*`, `latest_forecast`, `metrics`, `per_fold`, `per_year` |
| no model (basic) | | | | `basic_analysis`, `basic_summary`, `price_summary` |
| regimes | `regimes` | `regime_*` | `regime_space` | |
| importance | | `importance_features`, `importance_groups` | | |
| the backtest | `backtest`, `backtest/trades` | `equity`, `drawdown`, `exposure`, `rolling_vol`, `annual_returns`, `cost_sensitivity` | | `backtest_*` |
| 20 landscape sessions (every trailing window defined) | | `vol_landscape_heatmap` | `volatility_landscape` | |

Currency: `StatusStrip.currency`, `GlanceView.currency` and `WatchlistRow.currency` are the
provider's code unchanged (`"USD"`, `"GBp"` = pence, `"JPY"`, `"EUR"`, `"INR"`, ...); price values
(`last_close`, `price_basis`, `price_move`, ...) are in that unit, never converted. It is null
for synthetic data and when the provider did not report it. `exchange` and `instrument_type`
(e.g. `"LSE"`, `"EQUITY"`) are likewise the provider's values.

## Views

Each view is a pure function of the stored `ResearchResult`; nothing is recomputed.

| Endpoint | Type | Content |
|---|---|---|
| `/overview` | `OverviewView` | seven summary cards for a full or short-history analysis (latest close, latest daily return, trailing 20-session realised volatility, forecast volatility, forecast interval, current regime, out-of-sample result versus the better baseline), fewer for a basic analysis (only what can be computed without a model, from `src/reporting/summary.py`), each with provenance and tone; measured findings; grouped warnings; data notes (adjustment convention, notes, quality table); chart refs `price`, `recent_forecast` (null in a basic analysis); scene id `volatility_landscape`; optional `callouts` (notes that must be shown next to the cards, such as a development/holdout direction flip) |
| `/forecasts?horizon=` | `ForecastsView` | target definition, latest forecast panel, holdout summary, verdicts, loss and comparison tables, development tables (with the optimism note), per-fold and per-year tables, interval diagnostics, tuning table, refit table, model description and protocol facts, chart refs. `horizon` defaults to the run's selected horizon and must be one of the computed horizons (400 otherwise). |
| `/regimes` | `RegimesView` | current state with probabilities, disclaimer, retrospective label and availability, states, profiles, label rules, transition matrix and counts (or the reason they are withheld), durations, refits, warnings, chart refs; scene id `regime_space` |
| `/importance` | `ImportanceView` | availability (and reason), evaluation facts, feature and group tables, definitions of the leading features, caveats, audit note, feature reference table, chart refs |
| `/backtest` | `BacktestView` | strategies (keys `buy_hold`, `vt_hist`, `vt_ml`, shown as "Always invested (benchmark)", "Volatility target · historical-vol sizing" and "Volatility target · model-forecast sizing" in every table, trade log and chart legend of the API), assumptions, conventions (Markdown), interpretation, ML versus historical-volatility comparison sentence (with an optional `comparison_level`, `warning` when the result is unfavourable), period, net / gross / gross-versus-net / holdout metric tables, risk sizing, annual returns, cost sensitivity, metric definitions, warnings, chart refs |
| `/backtest/trades?strategy=` | `TradeLog` | the simulated trade log of one strategy (net of costs) |
| `/notes` | `NotesView` | answers to the eight research questions, measured findings, hypotheses and future work, manifest facts (the artifacts folder relative to the project, e.g. `artifacts/<run_id>`, or `<AQRT_ARTIFACT_DIR>/<run_id>` when it lies elsewhere; never an absolute server path), dependency table and manifest download URL, recent runs (rebuilt on every request), export files and the ZIP bundle, links to the project documents, glossary |

### Additional holdout evidence in version 0.3

`FormInputs.model` accepts `gbm_qlike` (default), `gbm_logvol`, `har_ridge` and
`har_qlike`. The final option uses a log-link variance regression with downside share and
signed-return inputs. The [model guide](methodology.md#matched-gjr-garch-comparison)
describes the separate GJR-GARCH benchmark. It is never a selectable model.

`GET /api/runs/{run_id}/forecasts?horizon=5` (or `20`) includes optional `holdout.gjr`.
When available, `reason` is null. `n`, `start` and `end` describe the matched sample and
`refits`, `min_returns` and `max_returns` describe the benchmark fits. The paired loss
difference `delta` equals `gjr_qlike - ml_qlike`. `improvement_pct` divides it by GJR loss
and multiplies by 100, or is null if GJR loss is zero. `lo` and `hi` are the descriptive
interval in loss units. `block`, `draws` and `seed` describe the resampling. Short samples
have no interval and zero draws. A failed complete match has `n = 0` and a nonempty `reason`.
Clients can ignore this field on earlier runs. A basic analysis has no Forecasts view.

The industry study at `#/industry` is a standalone, read-only route. It reads bundled
evidence, never starts a job and requires no ticker run.

## At a glance

`GET /api/runs/{run_id}/glance?horizon=` returns `GlanceView`: a short trader-facing summary built
by `src/reporting/glance.py` from the stored result (pure and deterministic; cached like the other
views). `horizon` defaults to the run's selected horizon and must be one of `RunHeader.horizons`
(400 otherwise). Every tier has a glance: `tier` and `currency` (the listing currency of the price
values) are always set; `outlook.source` is `"ml"` (the tested ML forecast, `source_label` e.g.
"ML forecast") or, in a basic analysis, `"ewma"` (`source_label` "Simple estimate (EWMA), not a
tested model"): then there is no interval (`lower`, `upper`, `coverage`, `low_pct`, `high_pct`,
`price_low`, `price_high` are null), no regime, the evidence grade is `unavailable` with the reason
and the sizing calculator has only the historical-volatility rule (`forecast_vol` and `ml_weight`
null). It is decision support, never a trade signal: no text says buy, sell or hold, gives a
price target or predicts a direction (the tests check every string against
`glance.BANNED_PHRASES`, and every display string of every other view as well). Percentages in
the texts use a narrow no-break space before "%" (U+202F), so a number and its unit never wrap
apart. Pipeline numbers are copied unchanged; the derived ones are defined as follows.

| Part | Content |
|---|---|
| `outlook` | the latest forecast, its interval and nominal coverage (unchanged); the stock's own history of trailing 20-session volatility = all finite `rv_20` feature values; `forecast_percentile` / `trailing_percentile` = 100 × share of that history strictly below the forecast / the last `rv_20`; `long_run_median_vol` = its median; `history_start` = its first date; `level` from the forecast percentile p: p < 25 `low` ("Lower than usual"), 25 ≤ p < 75 `normal` ("About normal"), 75 ≤ p < 90 `elevated` ("Higher than usual"), p ≥ 90 `high` ("Much higher than usual") |
| `expected_move` | one standard deviation over h sessions: `sigma_pct` = forecast × √(h/252), `low_pct` / `high_pct` from the interval bounds; `price_basis` = last reported close (`raw_close`), `price_move` / `price_low` / `price_high` = price basis × the percentages; a sentence (size, either direction) and a caveat (not a direction; one standard deviation; fat tails; the forecast can be wrong, with the range from the interval) |
| `regime` | current state id, display and membership probability (unchanged), a plain description of the state's training-period characteristics, and a disclaimer (a membership probability inside the fitted model, not a forecast of direction) |
| `evidence` | grade for the horizon from the holdout comparisons: `unavailable` without scored holdout rows (n > 0); `weak` iff any scored verdict is "worse" (also when its QLIKE values are not finite) or the ML holdout QLIKE is ≥ the better baseline's; `stronger` iff both verdicts (vs historical volatility and EWMA) are "better" and the ML and both baseline QLIKEs are finite; otherwise `mixed`. A development/holdout direction flip against a baseline downgrades `stronger` to `mixed` and is always mentioned. Label; a short plain `sentence` (two or three sentences, no jargon: "On 491 forecasts it had not seen (final test, ...), the model's errors were ... lower than ... (only the first gap is clear of chance): the simple EWMA forecast was about as good. In the earlier development period the model did worse than both simple forecasts."); `details` name the error score (QLIKE) once and carry every percentage, p-value, verdict and the development-period numbers |
| `sizing` | the backtest's volatility-targeting rule, weight = min(target ÷ volatility, max weight), no leverage: `target_vol` and `max_weight` from the run's backtest settings; `forecast_vol` = the latest **20-session** forecast (the forecast the backtested rule used, also when the page shows the 5-session horizon); `hist_vol` = that forecast's 20-session historical-volatility baseline; `ml_weight`, `hist_weight`; `last_close`; a sentence, a caveat (a mechanical rule output, not a recommendation) and `backtest_sentence` (net Sharpe ratios of the two rules over the full period and the holdout sub-period, negative results included) |
| `headline`, `caveats`, `data_note` | one summary sentence ("... Evidence that the model beats simple forecasts: mixed."); at most 4 caveats, most important first (end-of-day data; evidence strength; forecast uncertainty with the interval; synthetic data when synthetic; one stock and a simulated backtest); the end-of-day / not-live note naming the provider for readers (`yfinance` is shown as "Yahoo Finance") and the synthetic label |

## Watchlist / compare

Several tickers analysed with the same settings, one after another, on the same single worker
as research runs.

### `POST /api/watchlist`

Body `WatchlistRequest = {tickers: string[], inputs: FormInputs}`. Each ticker is validated like
the form's ticker (trimmed and upper-cased only; a symbol is never rewritten or substituted);
empty entries are ignored; duplicates are removed after normalisation, keeping the first
occurrence and the order; 1 to 10 different symbols are accepted (at most 100 raw entries).
`inputs` is validated exactly like `POST /api/runs`; its `ticker` is replaced by each row's
symbol, and its `mode` and `horizon` apply to every row.

| Status | Body | Meaning |
|---|---|---|
| 202 | `{status: "queued", batch_id}` | the comparison was queued; follow it with the endpoints below |
| 409 | `{status: "busy", job_id \| batch_id, errors}` | a research job (`job_id`) or another comparison (`batch_id`) is queued or running; nothing was started; `errors` holds one plain explanation without ids ("An analysis of SPY is still running (analyses run one at a time). Wait for it to finish, then press Compare again. Nothing new was started." or "A comparison of 3 tickers is still running ...") |
| 422 | `{status: "invalid", errors}` | invalid body, tickers or form values (every problem at once, e.g. "Add at least one ticker symbol, for example SPY or AAPL."); nothing ran |
| 429 | `ApiError` (not a `WatchlistResponse`), header `Retry-After` | public site only: the visitor's limit of new comparisons (or the shared market-data limit) is reached; nothing was started. `text`: "This free public site limits how often new comparisons can start so it stays available for everyone. You can start another comparison in about 15 minutes. Nothing was started; what you are viewing now is unchanged." See [Visitor limits](#visitor-limits) |

Order of checks: the body structure (422), the busy rule (409), the tickers and form values (422),
the [visitor limits](#visitor-limits) (429; a comparison whose every ticker is still in memory
computes nothing and is not counted).
While a comparison is queued or running, `POST /api/runs` answers 409 as well (see above).

Execution: rows run one at a time in order with the `run` semantics of `POST /api/runs` (a result
of an identical configuration that is still in memory is reused without recomputation; market
data come from the local cache when available). New results are written to the artifacts
directory and the experiment store and kept in the results cache, but they do not become the
active run; opening a row with `GET /api/runs/{run_id}` does. A ticker whose run fails (no data,
provider failure, not enough history, ...) becomes a `failed` row with a plain `error` (for a
dotted symbol in market mode it includes the hyphen-spelling hint) and the comparison continues.
The numbers of a `done` row come from the glance summary of its run and horizon, so they equal
`GET /api/runs/{run_id}/glance`. If building them fails, the row is `failed` with its `run_id`.
Rows of different analysis tiers mix freely: every row has its `tier` and listing `currency`
(null while pending or when failed); a basic-analysis row's `forecast_vol` is the simple EWMA
estimate, with `lower` / `upper`, `regime_display` and `regime_probability` null and the
evidence grade `unavailable`. A listing with fewer than 63 usable sessions is a `failed` row with
the plain "Not enough price history" reason.
Rows keep their numbers after their run leaves the results cache (LRU); opening such a row answers
404 until the research is run again (with the default cache of 12 a full comparison stays open).

### `GET /api/watchlist/{batch_id}`

`WatchlistBatch = {batch_id, status: "queued" | "running" | "done" | "failed", horizon, mode,
progress, message, created_at, finished_at, rows: WatchlistRow[]}`. `progress` = (rows finished +
the current row's pipeline fraction) ÷ rows; `message` names the current row and step (e.g.
"QQQ (2 of 3): Walk-forward forecasts, 20-session horizon"). A comparison is `done` when every
row was processed and at least one succeeded, `failed` when none did (or it could not continue).
Rows are `pending`, `running`, `done` or `failed`. The server keeps the last 10 comparisons;
unknown ids are a 404.

### `GET /api/watchlist/{batch_id}/events`

Server-Sent Events like the job events: one `data: <WatchlistBatch JSON>` per change, `: keepalive`
comments about every 10 seconds without changes, and the stream ends after the finished state.
Unknown comparison: 404 (JSON).

### `GET /api/watchlist`

`WatchlistIndex = {active, recent}`: the queued or running comparison (or null) and the other
kept comparisons, newest first.

## Visitor limits

When VolatilityLab is published (through a Cloudflare named tunnel, see
[deployment](deployment.md#visitor-limits)), `src/api/ratelimit.py` limits
how often each visitor can start new work, with in-memory token buckets (a burst that refills at
a steady rate). The limits keep the single research worker and the PC's IP address, which Yahoo
Finance rate-limits, available for everyone. They never change a computed number.

**Who is a visitor.** The local `cloudflared` connects from loopback and adds the
`CF-Connecting-IP` header:

| Direct peer | `CF-Connecting-IP` | Treated as |
|---|---|---|
| loopback (`127.0.0.0/8`, `::1`) | present | forwarded visitor, keyed by the header's IP |
| loopback, with Cloudflare's `CF-Ray` or a `CDN-Loop` naming cloudflare | absent | came through the tunnel without a visitor address (e.g. "Remove visitor IP headers" on): limited, all such requests in one shared bucket |
| loopback, without Cloudflare's headers | absent | local use on this PC: **never limited** in `public` mode |
| any other address | ignored (anyone could send it) | remote visitor, keyed by the peer address |

IPv6 visitors are keyed by their /64 network. If uvicorn's proxy-header handling has already
replaced the peer by the `X-Forwarded-For` address (it trusts `127.0.0.1,::1` by default and then
takes the right-most, Cloudflare-appended entry), that address is the visitor's, so the result is
the same. `FORWARDED_ALLOW_IPS=*` would make uvicorn take the left-most entry, which the visitor
writes; `python -m src.api` refuses it while the limits are on (see
[deployment](deployment.md#visitor-limits)).

**Modes** (`AQRT_RATE_LIMITS`): `public` (default; limit forwarded and remote traffic), `all`
(limit everyone including local use, which then shares one bucket; for testing) and `off`. Any
other value means `public`.

**Limits** (defaults; each can be changed, see [deployment](deployment.md#visitor-limits)):

| What | Counted when | Per visitor | Across all visitors |
|---|---|---|---|
| `POST /api/runs` | it would start a job (`run` without a stored result of identical settings, `retrain`, `refresh`) | 12 per hour, burst 4 | market-data runs: 120 per hour, burst 30 |
| `POST /api/watchlist` | at least one ticker would compute (each batch still has at most 10 tickers) | 4 per hour, burst 2 | each ticker that would compute with market data counts as one market-data run |
| `GET /api/tickers/search` | every search | 60 per minute, burst 20 | 240 per minute, burst 60 |

Free: reusing a stored result (`200 cached`), answers that start nothing (`409 busy` and `422
invalid`; a submission that loses a race to another one gets its token back) and every read:
finished results, views, charts, scenes, exports, job and comparison progress (including the
event streams), the runs index, `GET /api/meta`, `GET /api/health`, ticker validation, the
OpenAPI pages and the static frontend. Synthetic-data runs do not count toward the shared
market-data limit.

**Over a limit** the answer is HTTP 429 with the `ApiError` body
`{status: 429, error: {kind: "warning", title: "Please wait a moment", text, extra: [], details:
null}}`, the header `Retry-After` (whole seconds until the request would be accepted) and
`Cache-Control: no-store`. `text` says in plain words what is limited, when the next start is
possible ("in about 7 minutes") and that nothing was started; it never contains the visitor's
address or an internal id. It makes no promise about earlier results: the results cache is shared
by every visitor, so other visitors' runs can evict them. Examples:

* per-visitor runs: "This free public site limits how often new analyses can start so it stays
  available for everyone. You can start another analysis in about 5 minutes. Nothing was started;
  what you are viewing now is unchanged."
* per-visitor comparisons: "This free public site limits how often new comparisons can start so it
  stays available for everyone. You can start another comparison in about 15 minutes. Nothing was
  started; what you are viewing now is unchanged."
* shared market-data limit: "This free public site limits how many market-data analyses all
  visitors together can start each hour, so the free data provider keeps answering. You can start
  another analysis in about 2 minutes. Analyses with synthetic demo data are not counted in this
  shared limit. Nothing was started; what you are viewing now is unchanged." (for a comparison:
  "You can start this comparison in about 2 minutes. Comparing fewer tickers may start sooner.
  ...")
* search: "This free public site limits how often symbol search can ask the data provider. You can
  search online again in about 15 seconds. Meanwhile the built-in list still works, and you can
  type any symbol." (shared limit: "Many visitors are searching right now, ...")

The frontend shows the 429 message where the analysis or comparison was started (the previous
analysis stays on screen) and, for a search, quietly keeps the built-in list with a note.

**Memory.** Buckets live in memory only (a restart forgets them). A bucket left alone until it
would be full again is dropped, and at most `AQRT_LIMIT_MAX_VISITORS` (default 10,000) buckets
are kept per limit; the least recently active visitor is forgotten first, which only ever gives
that visitor a fresh bucket.

## Charts

`GET /api/runs/{run_id}/charts/{chart_id}` returns the figure built by the Python Plotly
builders, serialised with `fig.to_json()` and sent unchanged (`application/json`). Synthetic
runs get "Simulated" labels and the SYNTHETIC DEMO DATA watermark.

Query parameters (all optional; each chart ignores the ones it does not use):

| Parameter | Values | Default |
|---|---|---|
| `horizon` | a computed horizon | the run's selected horizon |
| `metric` | `qlike`, `mae`, `rmse` (`fold_metric`); `sharpe`, `cagr`, `total_cost` (`cost_sensitivity`) | `qlike` / `sharpe` |
| `segment` | `holdout`, `dev` | `holdout` |
| `top_n` | 1-100 | 15 |
| `window` | `All`, `5y`, `2y`, `1y` | `All` |
| `log` | `true`, `false` | `false` |
| `baselines` | `true`, `false` | `true` |
| `retrospective` | `true`, `false` | `false` (display toggle only) |

| Chart id | Uses | Notes |
|---|---|---|
| `price` | `window`, `log` | adjusted close |
| `recent_forecast` | `horizon`, `baselines` | last year of out-of-sample forecasts plus the latest forecast |
| `forecast` | `horizon`, `window`, `baselines` | all out-of-sample forecasts, intervals and realised targets |
| `fold_metric` | `horizon`, `metric` | loss by development fold and holdout |
| `per_year` | `horizon` | QLIKE by calendar year |
| `rolling_coverage` | `horizon`, `segment` | 63-row rolling interval coverage |
| `forecast_scatter` | `horizon` | forecast versus realised, holdout |
| `regime_price` | `window` | price shaded by causal regime assignments |
| `regime_retrospective` | `window` | 404 when the run has no retrospective fit |
| `regime_probability` | `window` | causal posterior probabilities |
| `regime_current_probabilities` | none | probabilities of the current session |
| `regime_profile` | none | state profiles |
| `regime_transitions` | none | 404 when there are too few transitions |
| `regime_scatter` | none | flat twin of the regime-space scene |
| `vol_landscape_heatmap` | `horizon` | flat twin of the volatility-landscape scene |
| `importance_features` | `top_n` | 404 when importance is not available |
| `importance_groups` | none | 404 when importance is not available |
| `equity`, `drawdown`, `exposure`, `rolling_vol`, `annual_returns` | `log` (equity only) | simulated backtest, full period |
| `cost_sensitivity` | `metric` | Sharpe, CAGR or total cost by cost level |

Unknown chart id: 404. A chart the run's tier does not have (see [Analysis tiers](#analysis-tiers)):
404 with the plain reason. Invalid parameter values (for example `window=3y`, `segment=gap`,
`top_n=0`, `metric=sharpe` on `fold_metric`, a horizon that was not computed): 400. Display
parameters only slice or restyle a figure; they never rerun research.

## Scenes

`GET /api/runs/{run_id}/scenes/{scene_id}` returns the data of a 3D scene, which is also the
data of its flat twin:

* `volatility_landscape` (`VolatilityLandscapeScene`): trailing realised volatility for windows
  5, 10, 20 and 60 sessions (the `rv_*` features) at every second session of the last 504
  modelling sessions (the last session always included), plus the latest forecast and interval
  for `horizon`. `provenance` is `observed` (or `simulated` for synthetic runs).
* `regime_space` (`RegimeSpaceScene`): causal out-of-sample regime assignments placed at
  (20-session volatility, 60-session momentum, 252-session drawdown), evenly sub-sampled to at
  most 1,500 points (the last one always kept), the states with colour index, glyph and count,
  and the current session. `provenance` is `out_of_sample` (or `simulated`).

In a basic analysis the landscape is drawn from the sessions that have 60-session volatility
(the pipeline's landscape frame) and `latest` has no forecast: `point`, `lower`, `upper` and
`coverage` are null (the simple EWMA estimate is never drawn as a forecast), `trailing` holds the
last observed values. With fewer than 20 such sessions the landscape (and its flat twin
`vol_landscape_heatmap`) is a 404 with the reason.

Values are copied from the result, never rescaled or rounded. Unknown scene id: 404; a scene the
run's tier does not have (`regime_space` without regimes): 404 with the plain reason.

## Exports

`GET /api/runs/{run_id}/exports/{name}` returns a file with
`Content-Disposition: attachment; filename="..."`. File names contain the run id; synthetic runs
are prefixed `SYNTHETIC_DEMO_DATA_`. `NotesView.exports` lists them as `ExportFile` entries
(name, label, file name, media type, URL and an optional one-line description).

| Name | Type | Content |
|---|---|---|
| `predictions_h{h}` (one per computed horizon) | CSV | historical out-of-sample forecasts, intervals and realised targets |
| `gjr_holdout` | CSV | Available horizons only. Forecast, refit and label dates, training start and size, observed and predicted annualised volatilities, both QLIKE losses and their paired difference. |
| `latest_forecast` | JSON | the latest forecast(s), kept separate from history |
| `metrics` | CSV | model comparison metrics |
| `per_fold` | CSV | results by fold |
| `per_year` | CSV | results by calendar year |
| `backtest_trades` | CSV | simulated trades of every strategy |
| `backtest_equity` | CSV | simulated daily equity, exposure and returns |
| `backtest_metrics` | CSV | backtest metrics |
| `config` | JSON | the configuration and its hash (can be passed to `scripts/run_research.py --config`) |
| `manifest` | JSON | the experiment manifest |
| `report` | Markdown | the research report |
| `basic_analysis` | CSV | basic analysis only: daily adjusted and reported closes, returns, trailing realised volatility (5, 10, 20, 60 sessions), the historical-volatility and EWMA estimates and the typical moves they imply |
| `basic_summary` | JSON | basic analysis only: the latest values (close in the listing currency, latest return, volatilities, simple estimates, typical moves, comparison with the short own history) |
| `price_summary` | CSV | basic analysis only: sessions, first and last session, first / last / lowest / highest reported close, change of the adjusted close |
| `bundle` | ZIP | every file above plus `README.txt` |

The list depends on the tier and is decided by `src.reporting.exports.available_exports`, so
`NotesView.exports` lists exactly the files of the bundle: a full analysis has every model and
backtest file; a short-history analysis the same, without the `backtest_*` files when its backtest
could not run; a basic analysis `basic_analysis`, `basic_summary`, `price_summary`, `config`,
`manifest` and `report`. A known export the tier does not have is a 404 whose text is the reporting
layer's plain reason (`src.reporting.exports.unavailable_exports`); a name that is no export of
any tier (or a horizon that was not computed) is the usual "Unknown export" 404.

CSV files start with `#` comment lines (a SYNTHETIC DEMO DATA line for synthetic runs, the run
id, a description and the unit convention); JSON files carry a top-level `data_mode`. Unknown
export name: 404.

## Frontend routes

Every other `GET` path serves the built frontend: an existing file under `web/dist` (files under
`assets/` with a one-year immutable cache header, everything else `no-cache`), otherwise
`index.html` for client-side routes. Paths that look like files but do not exist, and unknown
paths under `/api/`, are 404. When `web/dist` has not been built, `/` returns a short page with
the build commands.
