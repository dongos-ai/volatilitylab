# Architecture and module contracts

This document describes the system as the code implements it: the timing conventions, units,
data schemas and public functions of every layer, from the data provider to the browser. The
code is the source of truth; where this document and the code disagree, the code wins and this
document should be fixed.

Related documents: [methodology.md](methodology.md) (why the protocol looks like this),
[api.md](api.md) (every HTTP endpoint), [frontend.md](frontend.md) (the web client),
[features.md](features.md) (every feature formula), [data.md](data.md) and
[deployment.md](deployment.md).

## Contents

The [intraday research](#intraday-research) section covers the independent research pipeline. The numbered sections describe the ticker dashboard.

0. Global conventions and the timing diagram
1. System overview
2. Configuration (`src/config.py`, `src/settings.py`)
3. Data layer (`src/data/`)
4. Features and targets (`src/features/`)
5. Models and the walk-forward (`src/models/`)
6. Evaluation (`src/evaluation/`)
7. Regimes (`src/regimes/`)
8. Backtesting (`src/backtesting/`)
9. Pipeline (`src/pipeline.py`)
10. Reporting (`src/reporting/`)
11. Visualisation (`src/visualization/`)
12. HTTP API (`src/api/`)
13. Web frontend (`web/`)
14. Command-line interface and tests
15. [Reproducing the synthetic reference](#15-reproducing-the-synthetic-reference-across-platforms)

---

## Intraday research

The [intraday protocol](../research/intraday/protocol.md) defines a separate calendar from the stock and ETF dashboard. No ticker run or watchlist is required. The browser displays published evidence. Rebuilding historical forecasts or issuing new ones requires the Python commands.

| Boundary | Contract |
| --- | --- |
| [Archive reader](../src/intraday/sources.py) → [features](../src/intraday/features.py) | Match the declared archive hashes and units. Keep missing minutes at their UTC positions. A gap invalidates returns spanning it. An explicitly recorded zero-trade bar is still observed. |
| Features → [rolling models](../src/intraday/walk.py) | A row at cutoff T reads bars strictly before T. The target starts at T + 1 hour. The one- and six-hour targets are mean hourly realised variances, annualised by 8,760. A training target ending exactly at a refit is mature. |
| Models → [evaluation](../src/intraday/evaluate.py) | Switch to target-start dates. Balance all six models, horizons, inputs, targets and forecast quantiles across four markets. Keep excluded days on the bootstrap calendar with weight zero. |
| [Economic simulation](../research/intraday/economics.md) → [quote sizes](../research/intraday/quotes.md) | Maintain self-financing hypothetical cash and asset balances. Check displayed size at decision and delayed arrival. No order is transmitted. |
| [Record chain](../src/intraday/record.py) → [public receipts](../scripts/check_pilot.py) | Each issue names the estimator, inputs and future target. A later event links outcomes to that issue. The local hash chain checks consistency. Independent server times and comparisons of public bytes require `--online`. |
| [Public packet](../research/intraday/README.md) → [web and paper](../scripts/paper/README.md) | Publish model summaries, aggregate scores and pilot records. Keep raw archives, per-hour historical panels, local caches and server data outside the deliverables. |

The optional [C++17 functions](../research/intraday/native.md) take arrays through a C interface. Only the minute aggregation and rolling quantile computations change. Python still controls timing, eligibility, refits and scoring. The [profiled solver](../scripts/audit_intraday.py) independently rebuilds the historical features, eligibility and fitted forecasts. The [pairing audit](../scripts/audit_pairing.py) uses the profile equations to refit the product and covariance alternatives.

The [offline checks](../scripts/verify_intraday.py) read only public data by default. The [historical reproduction command](../scripts/reproduce_intraday.py) uses a new private output directory, with explicit download permission for missing archives. The [pilot issuer](../scripts/forward.py) is separate from both commands and the HTTP service.

## 0. Global conventions

The conventions below apply to the daily ticker dashboard. The [industry](../research/industry/protocol.md) and [intraday](#intraday-research) studies have their own training clocks.

| Topic | Convention |
|---|---|
| Index | `pd.DatetimeIndex`, tz-naive, normalised to midnight, name `"date"`, resolution `datetime64[us]`, strictly increasing and unique after cleaning. One row is one trading session. |
| Prices | `open, high, low, close` are split- and dividend-adjusted with one common factor per row (`adj_factor = Adj Close / Close` from Yahoo Finance). Features, targets and backtests all use these adjusted prices; adjusted and unadjusted series are never mixed. |
| Returns | `r_t = ln(close_t / close_{t-1})` on the adjusted close. |
| Volatility | Decimal, annualised with 252 sessions (`src.config.TRADING_DAYS`); 0.20 means 20 %. Only the presentation layer converts to percent, and always labels it. |
| Information set | A value stored on row `t` uses data from sessions `<= t` only, except the forecast target, which by definition uses sessions `t+1 .. t+h`. |
| Label availability | The target on row `t` becomes observable at the close of session `t+h`. The last `h` rows never have a target and are used for inference only. |
| Positions and dates | Walk-forward logic works on integer row positions `p` of the modelling frame; results are re-indexed by date. |
| Randomness | Every stochastic component takes an explicit integer seed from the configuration (model, regime, importance, synthetic data). |
| Errors | Expected failures raise subclasses of `src.data.errors.ResearchError` with a user-readable message. |
| Logging | `logging.getLogger(__name__)`; library code does not print. |

### Timing diagram (horizon `h`, refit at session `T`, calibration size `C`)

```
position p:  first ...... c0-h | c0-h+1 .. c0-1 | c0 ........ T-h | T-h+1 .. T-1 | T ........ T+k-1
companion:   [ training rows ]   purge (h-1)      [ calibration ]   not yet        |
                                                                    labelled (h-1) |
point model: [ training rows: every label observable at the close of T .......... ]
forecasts:                                                                         [ rows predicted by the fit at T ]

label of row p covers returns p+1 .. p+h and becomes observable at the close of p+h
c0 = T - h - C + 1        k = refit_every (the last block is cut at N)
```

* Observable labelled rows at the close of `T`: `p <= T - h`.
* Calibration rows: `c0 .. T - h`, the last `C` observable labelled rows.
* Companion (calibration) model training rows: `p <= c0 - h`, so every training target window
  ends no later than session `c0` and never overlaps a calibration target window (which starts at
  `c0 + 1`). Expanding window by default (`max_train_size = None`); with `max_train_size` set,
  at most that many rows ending at `c0 - h`.
* Point model training rows: with `point_model_training = "all_observable"` (default), every
  row with an observable label, `p <= T - h` (same `max_train_size` rule). With
  `"before_calibration"` the point model is the companion model itself (strict split layout).
* Prediction rows of this fit: `T .. min(T + refit_every, N) - 1`. Their target windows start at
  `T + 1`, after every training and calibration outcome.
* The latest forecast uses the same construction at `T = N - 1` (the last session). It is stored
  separately (`WalkForwardResult.latest`) and is never used for historical metrics or backtests.
* First refit: `T0 = min_train + C + 2h - 2` (`min_train` companion training rows, `h - 1`
  purged rows, `C` calibration rows, `h - 1` rows not yet labelled at `T0`).

`src.models.splits.assert_no_overlap` checks every window explicitly (it raises `AssertionError`
for any training row with `p + h > c0`, calibration row with `c + h > T`, point-model row with
`p + h > T`, prediction row before `T`, or overlapping index sets).

### Evaluation segments

Among out-of-sample rows `T0 .. N-1` (`src.models.splits.assign_segments`), with
`n` = number of labelled rows (`T0 .. N-1-h`):

* **holdout** (fold `H`): the last `min(n, max(ceil(holdout_fraction * n), min_holdout_size))`
  labelled rows. Never used for any choice.
* **gap**: the `h` rows immediately before the holdout. Their labels become observable only
  after the holdout begins, so they are excluded from both dev and holdout metrics.
* **dev** (folds `D1 .. Dk`): all earlier labelled rows, split into `min(n_dev_folds, n_dev)`
  contiguous folds with `numpy.array_split` sizes. Used for the hyper-parameter search, so dev
  metrics of the selected configuration are optimistic and are labelled as such.
* **unlabeled**: the final `h` rows (forecasts exist, targets do not yet).

---

## 1. System overview

```
data provider (yfinance | synthetic)
  -> src/data         load, cache (Parquet), clean and document one ticker (+ optional benchmark)
  -> src/features     causal features, regime features, forward target, baselines
  -> src/models       purged walk-forward per horizon: tuning on dev rows, point + companion
                      models, split-conformal-style intervals, latest forecast
  -> src/evaluation   losses, Diebold-Mariano comparisons, folds, years, interval coverage;
                      block permutation importance on the holdout
  -> src/regimes      causal walk-forward Gaussian mixture, labels, transitions
  -> src/backtesting  buy-and-hold vs two volatility-targeting rules on identical dates
  -> src/reporting    manifest, SQLite experiment store, artifacts, exports, notes, report
  -> src/api          FastAPI JSON API (views, Plotly figure JSON, scene data, exports)
  -> web/             React + TypeScript client (plotly.js charts, react-three-fiber scenes)
```

`src.pipeline.run_research(config)` runs every research stage and returns a plain-data
`ResearchResult`. The API, the command-line script and the end-to-end tests all call it; none
of them computes research numbers of its own. The API serialises what the pipeline and
`src/reporting` produced (tables carry the pipeline's full-precision floats; charts are
`fig.to_json()` of the Python Plotly builders).

---

## 2. Configuration

### `src/config.py`

Frozen dataclasses, fully hashable. `ResearchConfig` has the sections `data: DataConfig`,
`features: FeatureConfig`, `model: ModelConfig`, `regime: RegimeConfig`,
`backtest: BacktestConfig`, `importance: ImportanceConfig` and the top-level `horizon` (5 or 20).
`configs/default.yaml` maps one-to-one onto these fields.

* Constants: `TRADING_DAYS = 252`, `SUPPORTED_HORIZONS = (5, 20)`, `BACKTEST_HORIZON = 20`.
* `ResearchConfig.horizons` = the displayed horizon plus 20 (the backtest always uses the
  20-session forecast), sorted.
* `config_hash()`: first 16 hex characters of the SHA-256 of the canonical JSON of `to_dict()`.
  YAML integers are coerced to float where the default is a float, so equal values give equal
  hashes.
* `from_dict()`, `from_yaml()` (unknown sections or keys raise `ValueError`), `with_updates()`,
  `load_default_config()`.
* Validation in `__post_init__`: horizon in (5, 20); `interval_coverage` in [0.5, 1);
  `holdout_fraction` in (0, 1); `ewma_lambda` in (0, 1); `target_vol > 0`;
  `max_weight` in (0, 1] (no leverage); costs non-negative; `point_model_training` in
  {`all_observable`, `before_calibration`}; `n_states` in 2..8.

Defaults that matter for the protocol: `min_train_size 504`, `calibration_size 252`
(`min_calibration_size 126`), `refit_every 21`, `tune True` with `tuning_refit_every 63`,
`holdout_fraction 0.30`, `min_holdout_size 126`, `n_dev_folds 4`, `interval_coverage 0.80`,
`recent_error_window 63`, `recent_error_ratio_warning 1.5`, regime `n_states 4`,
`refit_every 63`, `min_train_size 504`; backtest `target_vol 0.10`, `commission_bps 1`,
`slippage_bps 4`, `rebalance_band 0.05`, `cash_rate_annual 0`, `max_weight 1`;
importance `n_repeats 10`, `block_length 20`; all seeds 42 except `synthetic_seed 7`.

### `src/settings.py`

`get_settings()` reads environment variables (optionally a `.env` file through python-dotenv,
which is not a pinned dependency and is skipped when absent):

| Variable | Default | Meaning |
|---|---|---|
| `AQRT_CACHE_DIR` | `data_cache` | Parquet cache of downloaded prices |
| `AQRT_ARTIFACT_DIR` | `artifacts` | run artifacts and `experiments.sqlite` |
| `AQRT_DEFAULT_MODE` | `market` | initial data source of the research form (`market` or `synthetic`) |
| `AQRT_HOST` | `127.0.0.1` | interface bound by `python -m src.api` |
| `AQRT_PORT` | `8000` | port (invalid values fall back to 8000) |

Two further variables are read by `src/models/walkforward.py`: `AQRT_N_JOBS` (parallel fits;
default one worker per physical core, at most 8; `1` = serial; `-1` = all CPUs) and
`AQRT_PARALLEL_BACKEND` (`loky`, the default, or `threading`). Results are identical for any
job count or backend.

---

## 3. Data layer (`src/data/`)

### `errors.py`

`ResearchError` (base) with `InvalidTickerError`, `TickerNotFoundError`, `DataProviderError`,
`InvalidDateRangeError`, `InsufficientHistoryError` and `DataQualityError`. Every message is
written for the end user.

### `validation.py`

* `TICKER_PATTERN = r"^[A-Z0-9][A-Z0-9.\-&]{0,14}$"` (at most 15 characters; `.`, `-` and `&`
  allowed, so `RELIANCE.NS`, `TATAMOTORS.NS` and `M&M.NS` are accepted as typed);
  `normalize_ticker(raw)` strips and upper-cases only, rejects non-ASCII input before
  upper-casing, and never maps or rewrites a symbol. `provider_symbol_hint("BRK.B")` returns a hint (`BRK-B`) for error messages;
  the choice is always the user's.
* `validate_date_range(start, end, today=None, min_span_days=MIN_RANGE_DAYS)` (92 calendar
  days, about the 63 sessions of a basic analysis) returns
  `(start, end, notes)`: `end=None` becomes today, a future `end` is clamped to today with a
  note; raises `InvalidDateRangeError` if `start < 1970-01-02`, `start > today`,
  `start >= end` or the span is shorter than `min_span_days`.
* `to_session_index(index)`: exchange-local wall-clock dates (`tz_localize(None)`, not a UTC
  conversion), normalised, `datetime64[us]`, name `"date"`.
* `STANDARD_COLUMNS = (open, high, low, close, volume, raw_close, adj_factor, dividends, splits)`.

### `providers.py`

```python
class MarketDataProvider(ABC):
    name: str; is_synthetic: bool; adjustment: str
    def version(self) -> str
    def fetch(self, ticker: str, start: date, end: date) -> pd.DataFrame   # standard frame, inclusive range

class YFinanceProvider(MarketDataProvider)   # name "yfinance"
class SyntheticProvider(MarketDataProvider)  # name "synthetic", is_synthetic True, __init__(seed=7)
def get_provider(mode: str, synthetic_seed: int = 7) -> MarketDataProvider   # "market"/"yfinance" | "synthetic"
```

`YFinanceProvider.fetch` calls `yfinance.Ticker(t).history(start, end + 1 day, interval="1d",
auto_adjust=False, actions=True, repair=False, timeout)`, clears yfinance's in-process response
cache first (so every fetch is a real download), makes yfinance raise instead of returning an
empty frame on network errors, maps exceptions to `TickerNotFoundError` / `DataProviderError`
(rate limit, HTTP status, network), computes `adj_factor = Adj Close / Close` and multiplies
`open/high/low/close` by it, and reads the provider metadata of the download
(`Ticker.history_metadata`: currency, exchange, instrument type, exchange time zone, current
regular trading period; `parse_history_metadata`, attached as
`frame.attrs["provider_metadata"]`). It drops an unfinished bar with a note
(`drop_unfinished_bar`): the bar of the reported current session until 30 minutes after that
session ends (`FINAL_CLOSE_GRACE`, so official closes and closing auctions are in) or while its
close is missing, and, once the period has rolled over to the next day, a last bar of the
previous session that still has no close. Without metadata the fallback rule drops today's bar
before 16:30 exchange time (`drop_incomplete_session`). Notes travel in
`frame.attrs["notes"]`. Providers never substitute a ticker, never fabricate rows and never fall
back to synthetic data.

### `synthetic.py`

`generate_synthetic_ohlcv(ticker, start, end, seed)` (generator version `synthetic-v2`,
label `SYNTHETIC DEMO DATA`). It simulates one path on a fixed weekday calendar from 1970-01-02
and returns the requested slice, so a value depends only on (ticker, seed, date): extending the
range appends sessions without rewriting history. A market factor (2-state Markov volatility
regime, GARCH(1,1) with standardised Student-t(5) shocks) is shared by every ticker of a seed;
each ticker adds a beta, drift and idiosyncratic GARCH noise seeded with `zlib.crc32(ticker)`.
OHLC is consistent by construction, volume rises with |return| and volatility, `adj_factor = 1`
and there are no corporate actions. NumPy does not promise identical random streams across
releases; the NumPy version is recorded in the provider version string.

### `quality.py`

`clean_and_validate(df, ticker, min_sessions, drop_placeholder_bars=True) -> (clean_frame,
QualityReport)`. Removes (and reports): rows without a date, duplicate dates (first kept), rows
with a missing, non-finite or non-positive open/high/low/close, and (market data only)
provider placeholder bars: zero volume, open = high = low = close and a provider close equal to
the previous one (Yahoo inserts them on some non-US exchanges' holidays). Sorts by date (info). Flags without removing:
`missing_sessions` (gaps of two or more consecutive weekdays), `ohlc_inconsistent`
(`high < low` or open/close more than 0.5 % outside `[low, high]`), `suspicious_return`
(`|log return| > 0.40`), `zero_volume`, `invalid_volume`, `stale_prices` (five or more
identical consecutive raw closes). Nothing is filled or interpolated. Raises
`DataQualityError` if nothing remains and `InsufficientHistoryError` (with sessions available,
since when, and remedies) if fewer than `min_sessions` remain.
`check_calendar_alignment(stock_index, bench_index, ticker, benchmark)` reports benchmark
sessions missing from the stock inside the stock's own span.

`QualityIssue(severity, code, message, count, dates)`,
`QualityReport(ticker, n_raw, n_clean, issues, first_date, last_date)` with `has_errors()`,
`has_warnings()`, `to_dict()`, `summary_frame()`.

### `cache.py`

`ParquetCache(root)` stores the raw standardised frame (before cleaning) as
`{root}/{provider}/{TICKER}__{start}__{end}.parquet` plus a `.json` metadata file with
`provider`, `provider_version`, `retrieved_at`, the requested range, `n_rows`,
`content_sha256` (SHA-256 of the frame printed with `%.17g`) and `cache_format_version`.
The key is the exact requested range. A hit must match the key and the digest; anything
unreadable or inconsistent is a miss (logged). Writes go to a unique temporary file and are
`os.replace`d into place under a process-wide lock. `invalidate(provider, ticker)` removes
every file of a ticker.

### `loader.py`

```python
def load_market_data(ticker, start, end, provider, cache=None, refresh=False,
                     min_sessions=1_300, today=None) -> tuple[pd.DataFrame, DataMeta, QualityReport]
# the pipeline calls it with min_sessions=BASIC_MIN_SESSIONS (63) and decides the analysis tier afterwards
```

`normalize_ticker` -> `validate_date_range` -> cache lookup unless `refresh` (synthetic data
is regenerated and never cached) -> `provider.fetch` -> cache write (a write failure is a note,
not an error) -> `clean_and_validate` -> `DataMeta`. `DataMeta` records ticker, provider,
provider version, `is_synthetic`, `retrieved_at` (UTC of the original download, preserved on
cache hits), requested range, first/last date, row count, the adjustment convention,
`snapshot_hash` (SHA-256 of the cleaned frame printed with `%.10g`), `from_cache`, notes and the
provider metadata (`currency`, `exchange`, `instrument_type`, `exchange_timezone`,
`trading_period_start` / `trading_period_end`; `None` when not reported and always for
synthetic data). The cache metadata stores the same fields; an entry without `currency` was
written before they existed and is downloaded once more.
Provider errors propagate; there is no synthetic fallback.

### `universe.py`

`TICKER_UNIVERSE` (a curated list of liquid US ETFs and large caps in Yahoo spelling, for the
picker only), `BENCHMARK_CHOICES = ["SPY", "QQQ", "IWM", "DIA"]`, `search_universe`,
`format_choice`, `parse_choice`, `company_name`.

---

## 4. Features and targets (`src/features/`)

### `targets.py`

* `log_returns(close)`: first value NaN; non-positive closes give NaN, never infinity.
* `forward_realized_vol(returns, horizon)`:
  `y_t = sqrt((252/h) * sum_{i=1..h} r_{t+i}^2)`, implemented as
  `(r**2).rolling(h, min_periods=h).sum().shift(-h)`. This is the only forward shift in `src/`
  (`tests/test_no_lookahead_patterns.py` enforces it). NaN unless all `h` future returns exist.
* `label_available_dates(index, horizon)`: the date of session `t+h` (NaT for the last `h` rows).

### `volatility.py`

The canonical causal estimators shared by features and baselines:
`trailing_realized_vol(returns, window)` (root-mean-square, no mean subtracted) and
`ewma_volatility(returns, lam=0.94, init_window=20)` (variance initialised as the mean of the
first 20 squared returns, then `s2_t = lam s2_{t-1} + (1 - lam) r_t^2`; a missing return leaves
the variance unchanged).

### `engineering.py`

* `FeatureSpec(name, group, formula, lookback, description)`; `FEATURE_SPECS` (30 model
  features in display order), `REGIME_ONLY_SPECS` (`log_rv_20`), `FEATURE_GROUPS`,
  `BENCHMARK_FEATURES = [bench_mom_20, bench_rv_20, corr_bench_60]`,
  `REGIME_FEATURES = [log_rv_20, mom_20, mom_60, efficiency_60, drawdown_252]`.
* `build_features(prices, benchmark=None, include_benchmark=True)`: trailing windows with
  `min_periods = window`, no centring, no backward filling, no full-sample normalisation;
  infinities become NaN. The benchmark is aligned to the stock's sessions with `reindex` and no
  filling.
* `build_regime_features(prices)`: columns `REGIME_FEATURES`.
* `modelling_start(features, warmup)`: first position `>= warmup` where every non-benchmark
  feature is present (on clean data `max(warmup, 251)`); raises `InsufficientHistoryError`
  with the reason otherwise.
* `feature_documentation_markdown()` generates [features.md](features.md).

---

## 5. Models and the walk-forward (`src/models/`)

### `baselines.py`

`historical_vol_forecast(returns, window=20)` (named `hist`) and
`ewma_vol_forecast(returns, lam=0.94, init_window=20)` (named `ewma`), both flat across
horizons. `baseline_forecasts(returns, cfg)` computes both on the full return history (still
causal: each value uses earlier returns only); the pipeline re-indexes them to the modelling
frame.

### `ml.py`

```python
class VolatilityModel(Protocol):
    name: str
    def fit(self, X: pd.DataFrame, y_vol: pd.Series) -> "VolatilityModel"
    def predict(self, X: pd.DataFrame) -> np.ndarray      # annualised vol, >= VOL_FLOOR (1e-5)
    def get_params(self) -> dict

MODEL_NAMES = ("gbm_qlike", "gbm_logvol", "har_ridge", "har_qlike")
MODEL_LABELS, MODEL_DESCRIPTIONS, PARAM_GRIDS            # three candidates per model, first = default
def make_model(name, params=None, random_seed=42) -> VolatilityModel
def feature_columns_for(name, available) -> list[str]   # har_ridge: [rv_5, rv_20, rv_60, ewma_vol]
```

* `gbm_qlike`: `HistGradientBoostingRegressor(loss="gamma", early_stopping=False)` on the
  variance `y**2` (floored at 1e-10); forecast `sqrt(prediction)`.
* `gbm_logvol`: `HistGradientBoostingRegressor(loss="squared_error", early_stopping=False)` on
  `ln(y)`; forecast `exp(prediction)`.
* `har_ridge`: `Pipeline([log(clip(x, 1e-6)), SimpleImputer(median), StandardScaler(),
  Ridge(alpha)])` on the four HAR inputs, target `ln(y)`; forecast `exp(prediction)`.
* `har_qlike` calls `asymmetric_inputs` and `VarianceFit.train` in `variance.py`, using
  `ASYMMETRIC_FEATURES` and training on squared volatility. Its grid of slope penalties is
  0.01, 0.001 and 0.1. See the [objective](../research/industry/README.md#nine-forecasts-on-identical-dates).
* Boosting grid: `learning_rate` 0.03/0.03/0.05, `max_iter 100`, `max_leaf_nodes` 4/3/7,
  `min_samples_leaf` 150/200/100, `l2_regularization 1.0`. Ridge grid: `alpha` 10/1/100.
* Infinite feature values are treated as missing. All learned preprocessing is fitted inside
  `fit` on the rows passed to it.

### `splits.py`

```python
@dataclass(frozen=True)
class RefitWindow:
    refit_pos: int
    train_idx: np.ndarray          # companion (calibration) model training rows
    cal_idx: np.ndarray
    predict_idx: np.ndarray
    point_train_idx: np.ndarray | None   # every row with a label observable at refit_pos

def first_refit_position(horizon, min_train, cal_size, first_pos=0) -> int      # min_train + C + 2h - 2
def minimum_rows_required(horizon, min_train, cal_size, min_eval) -> int        # T0 + min_eval + h
def make_refit_window(refit_pos, horizon, cal_size, first_pos=0, max_train_size=None, predict_until=None)
def make_walkforward_schedule(n_rows, horizon, min_train, cal_size, refit_every, first_pos=0,
                              max_train_size=None, end_pos=None) -> list[RefitWindow]
def assign_segments(n_rows, oos_start, horizon, holdout_fraction, min_holdout, n_dev_folds) -> pd.DataFrame
def holdout_size(n_labelled, holdout_fraction, min_holdout) -> int
def assert_no_overlap(window, horizon) -> None
```

Prediction blocks tile `[T0, end)` without gaps or overlaps; every window is checked with
`assert_no_overlap`.

### `intervals.py`

* `conformal_ranks(n, coverage)`: `k_lo = floor((n+1) alpha/2)`, `k_hi = ceil((n+1)(1 - alpha/2))`
  with `alpha = 1 - coverage` computed as an exact fraction.
* `calibrate_log_residual_interval(y_cal, pred_cal, coverage) -> (q_lo, q_hi)`: order statistics
  of `e = ln(y) - ln(pred)` (`-inf` / `+inf` when a rank falls outside `1..n`).
* `apply_interval(pred, q_lo, q_hi) -> (lower, upper)`: `pred * exp(q)`; lower bound 0 when
  `q_lo = -inf`, so it is never negative.

### `walkforward.py`

```python
def run_walkforward(features, target, baselines, horizon, cfg: ModelConfig, progress=None) -> WalkForwardResult
def minimum_history_rows(horizon, cfg) -> int
def plan_calibration_size(n_rows, horizon, cfg) -> tuple[int, list[str]]
def required_evaluation_rows(horizon, cfg) -> int
```

Steps for one horizon:

1. **Calibration size.** `calibration_size` if the history allows it, otherwise the largest size
   `>= min_calibration_size` that still leaves enough evaluation rows (with a warning), otherwise
   `InsufficientHistoryError`. `required_evaluation_rows` is the smallest labelled-row count that
   leaves a holdout, an `h`-row gap and at least `n_dev_folds * 21` dev rows.
2. **Segments** from `assign_segments` with `oos_start = T0`.
3. **Tuning** (when `tune` and the grid has more than one candidate): every candidate runs a
   walk-forward on the coarser `tuning_refit_every` schedule whose predictions stop at the last
   dev row; candidates are scored by mean dev QLIKE (ties to the earliest). Under
   `all_observable` the tuned fits use the point-model training rows (the model that is
   deployed). The `tuning` table has `candidate, params, dev_qlike, dev_n, selected`.
4. **Walk-forward** at `T0, T0 + refit_every, ...` plus the latest window at `T = N - 1`. Under
   `all_observable` each window makes two fits (companion on `train_idx`, point model on
   `point_train_idx`); under `before_calibration` one fit does both jobs. Rows without an
   observable label are dropped from every training and calibration set. The companion model's
   calibration residuals give `(q_lo, q_hi)`; the interval is applied to the point forecasts.
5. **Latest forecast** with its own warnings: calibration shorter than configured, fewer than
   `min_calibration_size` labelled calibration rows, recent error ratio above
   `recent_error_ratio_warning` (mean |log error| over the last 63 labelled out-of-sample rows
   divided by the calibration-period mean), point forecast outside its own interval.

Fits run in parallel with joblib (see `AQRT_N_JOBS`); each fit is a pure function of its rows,
parameters and seed, and results are assembled in schedule order.

`WalkForwardResult` fields: `horizon, model_name, params, feature_names, predictions, refits,
tuning, models, latest, oos_start, holdout_start, dev_end, warnings, latest_model,
calibration_size, timings, point_model_training`.

* `predictions` (index = forecast date, rows `T0 .. N-1`): `y_true, pred_ml, pred_hist,
  pred_ewma, lower, upper, refit_date, label_date, segment, fold, in_interval`.
* `refits`: `refit_date, train_start, train_end, n_train` (point-model rows),
  `cal_model_train_start, cal_model_train_end, n_cal_model_train`, `cal_start, cal_end, n_cal,
  q_lo, q_hi, predict_start, predict_end`.
* `models`: refit date -> the fitted point model that produced that block (used by the
  importance audit). `latest_model` is the fit at `T = N - 1`, used only for the latest forecast.

`LatestForecast` fields: `date, horizon, model_name, point, lower, upper, coverage, hist_vol,
ewma_vol, train_start, train_end, train_end_label_date, cal_start, cal_end, n_train, n_cal,
q_lo, q_hi, warnings, recent_error_ratio, point_model_training, cal_model_train_end`.

---

## 6. Evaluation (`src/evaluation/`)

### `losses.py`

`mae`, `rmse`, `qlike_losses(y_vol, p_vol)` and `qlike`. QLIKE is on the variance scale:
`L = s2/h2 - ln(s2/h2) - 1` with `s2 = y**2`, `h2 = p**2` (both floored at 1e-12); zero for a
perfect forecast.

### `metrics.py`

* `common_mask(pred, mask)`: rows where `y_true` and all three forecasts are finite, so every
  model is scored on identical timestamps.
* `relative_improvement(model, baseline) = 100 * (baseline - model) / |baseline|`
  (positive = ML better; NaN when undefined).
* `diebold_mariano(loss_model, loss_base, horizon) -> (stat, pvalue)`: `d = loss_model -
  loss_base`; `DM = mean(d) / sqrt(LRV / n)` with the rectangular-kernel long-run variance at lag
  `h - 1` (`rectangular_variance`), falling back to the Bartlett estimate
  (`newey_west_variance`) at the same lag if the rectangular one is not positive; Harvey,
  Leybourne and Newbold factor `sqrt((n + 1 - 2h + h(h-1)/n) / n)`; two-sided p-value from a
  Student t with `max(floor(n/h) - 1, 1)` degrees of freedom (`n - 1` when `h = 1`).
  `(nan, nan)` for fewer than 30 pairs, a zero variance or an undefined HLN factor. A negative
  statistic means the ML model has the lower mean loss.
* `verdict(improvement_pct, pvalue)`: `better` / `worse` only when `p < 0.05`, otherwise
  `no clear difference`.
* `loss_table`, `comparison_table` (rows `ml vs hist`, `ml vs ewma`; columns
  `mae/rmse/qlike_improvement_pct, dm_stat_qlike, dm_pvalue_qlike, n, verdict, ml_qlike,
  baseline_qlike`), `per_fold_table`, `per_year_table` (best baseline chosen per year after the
  fact, deliberately demanding).
* `evaluate_forecasts(wf, nominal=None) -> EvaluationSummary(horizon, dev_losses,
  holdout_losses, dev_comparison, holdout_comparison, per_fold, per_year, dev_intervals,
  holdout_intervals, headline, notes)`. `headline` holds the holdout QLIKEs, improvements, DM
  statistics, p-values and verdicts, `beats_hist` / `beats_ewma` (point estimates only), sample
  sizes and dates, coverage and a plain-language `summary`.

### `coverage.py`

`interval_diagnostics(pred_df, nominal, segment=None, window=63) -> IntervalDiagnostics
(nominal, realized_coverage, n, avg_width, start, end, by_fold, rolling_coverage, warnings,
segment, window, n_unbounded)`. A hit is `lower <= y <= upper` (closed). Warnings: fewer than
60 evaluated rows; `|realised - nominal| > 10` percentage points; unbounded upper limits
(excluded from the average width). Nothing is recalibrated here.

### `importance.py`

```python
def block_permutation_indices(n, block_length, rng) -> np.ndarray
def block_permutation_importance(wf, features, cfg: ImportanceConfig, segment="holdout") -> ImportanceResult
```

Every evaluation row is re-predicted by the walk-forward model that produced its stored
forecast (`wf.models[refit_date]`); the un-permuted re-prediction is checked against
`pred_ml`. For each of `n_repeats` repeats one block permutation (blocks of `block_length`
consecutive rows, shuffled as whole blocks) is shared by every feature and every group (common
random numbers). `ImportanceResult(table, group_table, metric="QLIKE", segment, start, end,
n_eval, n_repeats, block_length, n_models, warnings, caveats)`; `table` columns `feature,
group, baseline_qlike, mean_increase, std_increase, rel_increase_pct, rank`. Warnings when the
segment holds a single block or fewer than 5 blocks, or with a single repeat.
`IMPORTANCE_CAVEATS` lists the interpretation limits shown to users.

---

### Separate ticker benchmark and industry inference

`challenger.compare_gjr` returns a summary and paired rows for one holdout. The pipeline
stores results by horizon in `ResearchResult.gjr_holdout`. An unavailable comparison has a
reason and an empty frame. [Methodology](methodology.md#matched-gjr-garch-comparison)
specifies matching and sample rules. These results do not enter the tuning or backtest paths.

`paired.circular_means` samples the same contiguous dates for all columns in a comparison
using prefix sums. `paired.block_comparisons` returns the sample difference, pointwise
interval, standard error and centred two-sided p-value. `paired.holm` adjusts an explicitly
supplied family. The ticker view uses just the descriptive interval.

The [industry CLI](../scripts/run_industry.py) operates separately from the single-ticker API.
`src/industry/source.py` pins the input vintage. `walk.py` fits each industry independently,
sharing the ticker estimators. `audit.py` and `regression_audit.py` reconstruct forecasts
without calling their training methods. `scoring.py` averages losses by date before inference.
The [follow-up](../research/calibration/README.md) uses `evaluation/calibration.py` for
delayed correction and `industry/calibration.py` to keep the two periods separate. Only
aggregate evidence under `research/` is bundled into the dashboard. No raw market archive
or private model ledger is needed to explore the results.

## 7. Regimes (`src/regimes/`)

### `gmm.py`

`run_regime_detection(regime_features, cfg: RegimeConfig) -> RegimeResult`.

1. Rows with any missing or infinite regime feature are dropped (warm-up; never filled).
2. Walk-forward fits at `T_j = (min_train_size - 1) + j * refit_every` for every `T_j < N - 1`.
   Fit `j` uses rows `0 .. T_j` only: a `StandardScaler` and a
   `GaussianMixture(n_states, covariance_type, n_init, reg_covar, random_state, max_iter=300)`
   are both fitted on those rows.
3. Fit `j` scores rows `T_j + 1 .. min(T_j + refit_every, N - 1)`: these posteriors are causal
   and out-of-sample. The first scored row is position `min_train_size`.
4. State identity: the first fit orders components by mean `log_rv_20` (S1 = calmest). Every
   later fit is matched to the previous fit's component means (original units, scaled by the
   current training standard deviation) with `scipy.optimize.linear_sum_assignment`; a matched
   distance above `relabel_distance_warning` flags the refit.
5. Current regime: a final fit on all rows through the last session, matched to the last
   walk-forward fit. Its training rows define `profiles`, `labels` and `label_thresholds`.
   `current` also carries the causal walk-forward assignment of the same session.
6. Retrospective (optional): the in-sample posteriors of that final fit for every row, flagged
   `attrs["retrospective"] = True`; never used for the causal history, transitions or durations.
7. Transitions and average durations over consecutive causal assignments; the transition
   matrix is withheld (with a warning) when there are fewer than `min_transition_obs`
   transitions.

`RegimeResult` fields: `n_states, feature_names, probabilities` (causal, columns `S1..Sk`),
`assignments` (int ids), `labels`, `profiles`, `current`, `transitions`,
`transition_counts`, `avg_duration`, `refits`, `retrospective`, `oos_start`, `warnings`,
`fit_dates`, `label_thresholds`, `disclaimer`.

### `labeling.py`

Descriptions are computed from each fit's own training rows (percentiles are over all training
rows of that fit; a state's profile is the mean over the training rows whose posterior argmax is
that state):

* Volatility word (relative to the asset's history): cut points at the 20th/40th/60th/80th
  percentiles of annualised 20-session volatility give "Very low-vol", "Low-vol",
  "Moderate-vol", "Elevated-vol", "High-vol".
* Direction (fixed thresholds): annualised mean 60-session momentum `a = mean(mom_60) * 252/60`;
  `a > 25 %` strong uptrend, `8 % < a <= 25 %` uptrend, `-8 % <= a <= 8 %` sideways,
  `-25 % <= a < -8 %` downtrend, `a < -25 %` strong downtrend.
* Efficiency qualifier (relative): mean `efficiency_60` above the 75th percentile adds
  "persistent trend" ("directional swings" when sideways); below the 25th adds "choppy".
* Drawdown qualifier (fixed): mean `drawdown_252 < -15 %` adds "in drawdown"; `> -3 %` adds
  "near highs".
* States that would share a description are separated by the characteristic with the largest
  standardised difference (at least 0.25 training standard deviations), for example "higher
  momentum than S3"; otherwise the state id is appended.
* `format_state(id, label)` prefixes the id (`S2 · Low-vol uptrend`). `REGIME_DISCLAIMER` and
  `RETROSPECTIVE_LABEL` hold the fixed disclosure texts.

---

## 8. Backtesting (`src/backtesting/`)

### `engine.py`

```python
@dataclass(frozen=True)
class CostModel:
    commission_bps: float = 1.0
    slippage_bps: float = 4.0
    rate -> (commission_bps + slippage_bps) / 1e4     # per unit of traded notional, each side
    total_bps -> commission_bps + slippage_bps

def volatility_target_weights(forecast_vol, target_vol, max_weight=1.0) -> pd.Series
    # clip(target_vol / forecast_vol, 0, max_weight); NaN or non-positive forecast -> NaN ("no signal")
def constant_weights(index, weight=1.0) -> pd.Series
def run_backtest(prices, target_weights, costs, initial_capital=100_000.0, cash_rate_annual=0.0,
                 rebalance_band=0.0, liquidate_at_end=True, name="strategy") -> BacktestResult
```

Session `i >= 1` (day 0 is all cash, no trade):

1. `cash *= 1 + rf_d`, `rf_d = (1 + cash_rate_annual)^(1/252) - 1`.
2. `V_open = cash + shares * open_i`, `w_cur = shares * open_i / V_open` (the overnight move
   accrued to the position held before any trade).
3. `w* = target_weights[i - 1]` (decided at the previous close).
4. Trade at `open_i` if `w*` is finite and either `w* == 0` while a position is held, or
   `|w* - w_cur| > rebalance_band`; with a band, a flat portfolio enters only if
   `w* > rebalance_band`. The notional makes the post-cost weight exactly `w*`:
   buy `N = (w* V_open - H) / (1 + w* c)`, sell `N = (w* V_open - H) / (1 - w* c)`,
   `cost = c |N|`, `cash -= N + cost`, `shares += N / open_i`.
5. `equity_i = cash + shares * close_i` (the intraday move accrues to the post-trade position).

At the end, with `liquidate_at_end`, the position is sold at the last close and the exit cost
`c * notional` is charged. No leverage and no shorting: finite targets must lie in `[0, 1]`
and cash never becomes negative.

`BacktestResult(name, daily, trades, initial_capital, cost_rate, cash_rate_annual,
rebalance_band, liquidate_at_end)` with `final_equity` and `total_costs`. `daily` columns:
`signal_weight, traded, traded_notional, cost, shares, cash, holdings_value, equity, weight,
exposure, daily_return, turnover, open, close`. `trades` columns: `date, action, fill, price,
shares, notional, cost, weight_before, weight_after, target_weight, equity_after`.
`tests/test_backtest_engine.py` contains hand-derived examples of fills, holdings, costs and
returns.

### `comparison.py`

`run_strategy_comparison(prices, ml_forecast, hist_forecast, cfg, holdout_start=None) ->
StrategyComparison`.

* Strategies: `buy_hold` (weight 1), `vt_hist` and `vt_ml`
  (`clip(target_vol / forecast, 0, max_weight)`), labelled by `STRATEGY_LABELS`.
* Signal dates: sessions where both forecasts are finite and positive. The backtest starts on
  the first signal date (day 0) and ends on the last session; all strategies use identical
  dates. If either forecast is missing on a later date, both volatility-targeting rules receive
  no signal and hold.
* Net (configured costs) and gross (zero costs) runs; `metrics_net`, `metrics_gross`;
  `metrics_holdout` from `subperiod_result` (each net curve re-based at the close of the first
  backtest session on or after the holdout start; positions carry in without a re-entry cost);
  `annual_returns`; `cost_sensitivity` (every strategy re-run at each total per-side cost in
  `cost_sensitivity_bps`); `risk_sizing` (exposure statistics and realised versus target
  volatility, overall and over rolling 63-session windows); `assumptions` (every convention as
  text); `metrics_display`, `metrics_notes`, `holdout_results`, `warnings`.

### `risk.py`

`compute_metrics(result, rf_annual=0, mar_annual=0, var_level=0.95) -> dict[str, Metric]` with
keys `cumulative_return, cagr, ann_vol, sharpe, sortino, max_drawdown, calmar, avg_exposure,
turnover_annual, total_costs, total_costs_pct, n_trades, var_95, es_95, n_days`.
`Metric(value, display, note)`: `value` is `None` with a note when not meaningful (fewer than
20 returns for annualised statistics, zero volatility, no drawdown, no downside observations,
fewer than 100 observations for VaR / ES). Definitions: Sharpe
`mean(r - rf_d) / std(r - rf_d) * sqrt(252)`; Sortino
`mean(r - mar_d) / sqrt(mean(min(r - mar_d, 0)^2)) * sqrt(252)`; Calmar `CAGR / |max DD|`;
VaR `-quantile(r, 1 - level)`, ES `-mean(r[r <= quantile])`. Also `drawdown_series`,
`max_drawdown`, `cagr`, `annual_returns`, `metrics_frame(s)`.

---

## 9. Pipeline (`src/pipeline.py`)

```python
def run_research(config, provider=None, cache=None, refresh=False, progress=None, today=None) -> ResearchResult
```

Stages and their share of the progress bar: data 6 %, features 4 %, forecasts 56 %, regimes
12 %, importance 8 %, backtest 10 %, manifest 4 %.

1. Data: the provider must match `config.data.mode` (a mismatching provider raises); load the
   ticker with a floor of `BASIC_MIN_SESSIONS` (63) usable sessions. Instrument types that are
   not stocks or ETFs (crypto, currencies, futures, indices, options; `check_instrument_type`)
   are refused with `InvalidTickerError`. Then `plan_analysis` decides the tier (full / short /
   basic, below) from the stock's own features; a basic analysis stops here
   (`compute_basic_analysis`). The benchmark is optional: skipped when disabled or identical to
   the ticker; if it cannot be loaded (minimum 60 sessions) the run continues without benchmark
   features and says so in the warnings. When the stock's exchange closes before the
   benchmark's (`benchmark_closes_later`, from the provider's time zones and session ends),
   each session uses the benchmark's previous close (`build_features(...,
   benchmark_asof_before=True)`), with a note. Benchmark columns that are never computable on
   the stock's calendar (for example Sunday sessions) or missing throughout the first training
   window are left out with a warning (`unusable_benchmark_features`).
2. Features: `log_returns`, `build_features`, `modelling_start(features, warmup)`,
   `build_regime_features`, `baseline_forecasts`. `_check_history` fails early with the full
   row requirement for every horizon.
3. For every horizon in `config.horizons`: `forward_realized_vol`, `run_walkforward`,
   `evaluate_forecasts`.
4. `run_regime_detection` on the regime features of the full price history.
5. `block_permutation_importance` for the displayed horizon on its holdout; a `ValueError`
   (for example too few rows) makes importance "not available" with a warning.
6. `run_strategy_comparison` with the 20-session walk-forward `pred_ml` and `pred_hist`
   columns and that walk-forward's holdout start.
7. `build_manifest`.

`ResearchResult` fields: `run_id, created_at, config, prices, benchmark_prices, data_meta,
benchmark_meta, quality, benchmark_quality, returns, features` (modelling frame),
`regime_features, forecasts, evaluations, regimes, importance, backtest, manifest, warnings,
timings, benchmark_features_used, notes, tier, tier_info, effective_config, basic` (forecasts and
evaluations are empty and regimes / importance / backtest `None` in a basic analysis; regimes,
importance and backtest may be `None` in a short one); properties `is_synthetic, ticker, horizon,
last_session, forecast, evaluation`. The run id is
`{created UTC %Y%m%dT%H%M%SZ}-{ticker}-h{horizon}-{MKT|SYN}-{config_hash[:8]}`.

### Analysis tiers

Let `n` be the usable daily sessions after cleaning. **Full** (`n >= data.min_sessions`, 1,300,
and the walk-forward requirement of the user's configuration): the steps above with the user's
configuration unchanged (`tests/test_full_tier_golden.py` pins its numbers). **Short-history**
(from 558 sessions with the defaults): the same steps with the short profile
(`short_profile_config`: smaller windows, no tuning, features with a lookback of at most 60
sessions); regimes, importance and the backtest run when feasible and are `None` with a plain
note otherwise. **Basic** (from 63 sessions): no model; `BasicAnalysis` holds simple causal
estimates (trailing volatility, EWMA and historical volatility, the typical move). Fewer than
63 sessions is an `InsufficientHistoryError`. `result.config` is always the user's configuration;
`result.effective_config` is what the models used; `result.tier_info` matches
`AnalysisTierInfo` (tier, label, sessions, first session, plain explanation, requirements of
every tier). Details: [methodology.md](methodology.md) section 14; API behaviour:
[api.md](api.md).

---

## 10. Reporting (`src/reporting/`)

| Module | Contract |
|---|---|
| `manifest.py` | `build_manifest(result) -> dict` (manifest version 1.1; 1.1 added `tier`, `tier_info`,
`effective_config`, `basic` (the simple estimates of a basic analysis), `not_included` and the
provider metadata in `data` (`currency`, `exchange`, `instrument_type`, `exchange_timezone`, ...)): research question, target definition, data provenance and snapshot hashes, feature names and specs, full config and hash, seeds, per-horizon selected parameters, segments, refit counts, tuning table, latest forecast, holdout and dev metrics, regime summary with label thresholds, importance summary, backtest assumptions and metrics, warnings, timings, `environment` (`dependency_versions()`), `code_version()` (git commit when available plus a SHA-256 over `src/**/*.py`). |
| `store.py` | `ExperimentStore(path)`: SQLite table `runs` (one row per run: summary columns plus the manifest JSON); `record_run`, `list_runs`, `get_manifest`. Each call opens and closes its own connection. |
| `artifacts.py` | `save_run_artifacts(result, root, include_bundle=False)` writes `predictions_h{h}.parquet`, `latest_forecasts.json`, `regime_probabilities.parquet`, `backtest_equity.parquet`, `backtest_trades.parquet`, `manifest.json`, `report.md` (and `SYNTHETIC_DEMO_DATA.txt` for synthetic runs) to `<root>/<run_id>/`. |
| `exports.py` | Bytes for every download (CSV / JSON / Markdown / ZIP). Synthetic runs: file names start with `SYNTHETIC_DEMO_DATA_`, CSVs start with a `# SYNTHETIC DEMO DATA` line, JSON carries `"data_mode": "SYNTHETIC DEMO DATA"`. The ZIP bundle adds a `README.txt` and is deterministic. |
| `narrative.py` | `research_notes(result)`: answers to the eight fixed research questions built only from measured results; `measured_findings`; `hypotheses_and_future_work` (always phrased as hypotheses). "Did ML beat simple baselines?" starts with Yes / Partly / No from the holdout DM verdicts at every computed horizon. |
| `report.py` | `generate_markdown_report(result)`: the Markdown research report (measured findings and hypotheses in separate sections; synthetic banner at the top and bottom). |
| `summary.py` | Overview cards (seven, each with a badge such as `OBSERVED`, `FORECAST`, `OUT-OF-SAMPLE`, `MODEL PROBABILITY`, `SIMULATED`), grouped warnings, the status strip data and a plain-text run summary (used by the CLI). |
| `markdown.py` | Shared number formatting (`fmt_vol`, `fmt_pct`, `fmt_loss`, `fmt_p`, ...) and dependency-free Markdown tables; missing values render as `n/a`. |

---

## 11. Visualisation (`src/visualization/`)

* `theme.py` reads `design/tokens.json` (the same file the frontend build reads) and registers
  the `aqrt_dark` Plotly template, the semantic series colours (observed blue, ML forecast
  teal, historical-volatility baseline slate, EWMA violet, simulated amber, gains green, losses
  red) with dash patterns as a second channel, and regime colours and marker symbols.
* `charts.py`: pure functions that return `plotly.graph_objects.Figure` (price, forecast,
  forecast scatter, rolling coverage, fold metric, per-year, regime price, regime probability,
  regime profile, transition heatmap, importance, equity, drawdown, exposure, rolling
  volatility, cost sensitivity, annual returns) and `mark_synthetic` (watermark). Three further
  figures used only by the API (current-state probabilities, the regime scatter and the
  volatility-landscape heatmap, the flat twins of the 3D scenes) live in `src/api/figures.py`.

`theme.py` also defines `PLOTLY_CONFIG`, the plotly.js configuration that the frontend mirrors in
`web/src/components/plotly.ts`.

---

## 12. HTTP API (`src/api/`)

| Module | Role |
|---|---|
| `__main__.py` | `python -m src.api [--host] [--port] [--log-level]`; defaults from `AQRT_HOST` / `AQRT_PORT` (127.0.0.1:8000); runs uvicorn. |
| `app.py` | `create_app(settings=None, *, job_runner=None, pipeline_fn=None, dist_dir=None)`: routes, error handlers (`ApiError` bodies), GZip middleware, a payload LRU (256 serialised payloads keyed by run, kind and parameters, dropped when a run leaves the results cache) and the static frontend with SPA fallback. |
| `jobs.py` | `ResultCache` (in-memory LRU of finished runs keyed by `mode:config_hash`; `AQRT_MAX_CACHED_RESULTS`, default 12, so a compare batch fits), compare batches (one research run per ticker; a failed ticker gets a plain per-row reason, its title not repeated, without stopping the batch), `plan_execution` (`run` reuses an identical configuration, `retrain` recomputes with cached data, `refresh` recomputes and re-downloads), `JobManager` (one worker thread, one job at a time, registry of the last 20 jobs, progress with a version counter for SSE), `persist` (artifacts plus experiment store; failures become warnings). Provider failures never switch to synthetic data. |
| `models.py` | Pydantic models mirroring every interface of `web/src/api/types.ts`. |
| `forms.py` | Form defaults, options, numeric limits, help texts, ticker and date validation, conversion of `FormInputs` to a `ResearchConfig` (same rounding as the YAML path, so identical values give identical hashes). |
| `views.py` | Builds the six view payloads, the run header and status strip, the runs index and history table (with the analysis tier and listing currency of every run), from a `ResearchResult` without recomputing results. |
| `tiers.py` | What a run contains (`components`: model, regimes, importance, backtest, landscape) and `RunHeader.available_views`. A view, chart, scene or export that needs a missing component answers **404** with an `ApiError` of kind `"info"`, title "Not available in this analysis", the plain reason as text and the tier explanation in `extra`, never an error dump; the frontend shows unavailable views disabled with that reason. |
| `search.py` | `GET /api/tickers/search`: built-in list first, then Yahoo Finance search (stocks and ETFs only, symbols exactly as listed) under the provider lock (waits at most 2 s, never blocks a download), with a TTL/LRU cache; any failure, including a Yahoo answer without a quote list, answers from the built-in list with an offline note and a 30 s cool-down. `AQRT_ONLINE_SEARCH=0` turns the online part off. |
| `watchlist.py` | Compare (`POST /api/watchlist`): request validation (symbols never rewritten) and the row values of each finished run, including its tier and listing currency. |
| `charts.py`, `figures.py` | Chart registry (23 chart ids): each id maps to a builder in `src/visualization/charts.py` or `src/api/figures.py`; display settings only slice or restyle; synthetic runs get "Simulated" labels and the watermark. |
| `scenes.py` | Data for the two 3D scenes and their flat twins, copied from the result. |
| `tables.py`, `glossary.py`, `downloads.py` | Table helpers, glossary texts, export names and file metadata. |

Endpoint reference: [api.md](api.md).

---

## 13. Web frontend (`web/`)

React 19 + TypeScript (strict) + Vite 8, built into `web/dist` and served by the API on the same
origin. The contract is `web/src/api/types.ts`. Charts are the server's Plotly JSON rendered
with `plotly.js-dist-min`; the two 3D scenes use three.js with react-three-fiber and are lazy
loaded. Details: [frontend.md](frontend.md) and `web/src/README.md`.

---

## 14. Command-line interface and tests

`scripts/run_research.py` runs the pipeline, writes artifacts and the export bundle, records the
run in the experiment store and prints `summary.plain_text_summary`. Exit code 0 on success, 2 on
expected research errors.

Tests live in `tests/` (pytest) and `web/tests/` (Node's built-in test runner). Among them:
`test_no_lookahead_patterns.py` (static scan for centred windows, backward filling and forward
shifts), `test_pipeline_leakage_e2e.py` (appending later data never changes earlier forecasts,
intervals, regime posteriors or backtest paths), `test_splits.py` and `test_walkforward*.py`
(purged windows and segments), `test_backtest_engine.py` (hand-checked fills and costs),
`test_metrics.py` (loss definitions and the size of the Diebold-Mariano test),
`test_design_tokens.py` (WCAG contrast of the tokens), `test_api.py` and `test_api_units.py`
(every endpoint against the pipeline's own numbers), and `test_frontend_build.py` (type check,
frontend unit tests and a production build into a temporary directory: plotly.js and three.js in
separate lazy chunks, no remote fonts, scripts or stylesheets; skipped without Node.js).

## 15. Reproducing the synthetic reference across platforms

The [full-history regression](../tests/test_full_tier_golden.py) covers the same fixed
2,803 simulated SPY sessions at both horizons. It keeps the original Windows digests.
The [portable reference](../tests/fixtures/full_tier_portable.json.gz) was measured on
macOS arm64. A [small Linux x86-64 supplement](../tests/fixtures/full_tier_linux_x86_64.json)
records cells that already differed when running the unmodified release `3d87b27` on
Ubuntu 24.04. The [baseline run](https://github.com/dongos-ai/volatilitylab/actions/runs/49581166285/job/152672665971)
records both checksums and the original cell values.

On that Linux host, the lower and upper bounds of five-day forecasts differed for the
21-session blocks beginning 24 February and 25 March 2022. Each bound divided by its
point forecast was constant within the refit block to numerical tolerance. The largest
difference was 0.087 percentage points of annualised volatility. Five near-zero cash
balances differed by less than 4 × 10⁻¹² in simulated price units. All point predictions,
holdout losses, decisions and remaining cells agreed within the original tolerances.
This comparison establishes where the outputs vary across the two runtimes. It does
not isolate which mathematical library or hardware operation caused the variation.

The OS and CPU architecture select the fixture before any comparison. The relative
tolerance remains 1e-10 and the absolute tolerance remains 1e-12. A separate CI step
runs `python scripts/check_platform.py` from a full Git clone. It extracts only the
source, config and design directories of the fixed reference commit, then executes
each pipeline in its own interpreter using the same installed libraries. The 16
serialized tables must match exactly at 17 significant digits on that machine, including
the data and the latest forecasts. Use `--show-cells` to inspect differences from the macOS reference.
The script runs offline and leaves the reference files unchanged. A source ZIP has no Git history, so use the portable tests
when working from an archive.
