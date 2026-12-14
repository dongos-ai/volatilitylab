# VolatilityLab

**Volatility forecasts, market regimes and risk-sizing research for any stock or ETF, with the evidence and caveats next to every number.**

How much will prices move over the next 5 or 20 trading sessions? VolatilityLab compares a volatility model with two simple baselines on the same dates. The Python pipeline powers a React dashboard and a command-line report. Both show how often the forecast range missed the outcome.

[Sample report](docs/synthetic-report.md) · [Offline CLI](#offline-cli-quick-check) · [Run the dashboard](#quick-start) · [Model limits](docs/model_card.md#observed-results-and-known-failure-modes) · [Engineering portfolio](https://github.com/dongos-ai/engineering-portfolio)

![VolatilityLab showing four look-back windows and the forecast range on simulated prices](docs/volatility-landscape.png)

*The dashboard’s synthetic demo. The blue surface shows how much simulated prices moved over four look-back windows. The teal marker shows the next forecast and its interval.*

## What the example shows

On a fixed set of **2,608 simulated sessions**, the model made 463 held-out forecasts for the next 20 sessions. Adjacent forecasts overlap, leaving about 23 non-overlapping windows. A lower QLIKE score means a smaller error in forecast variance.

| Forecast | Mean QLIKE | How the model compares |
|---|---:|---|
| HAR-style ridge regression | 0.2154 | Model under test |
| Trailing 20-session volatility | 0.3825 | Lower model loss, p = 0.035 |
| Exponentially weighted average (EWMA) | 0.2946 | Inconclusive, p = 0.058 |

The model’s 80% forecast interval covered **75.2%** of the observed outcomes. The [generated report](docs/synthetic-report.md) includes the overlap-adjusted tests, interval coverage, simulated costs and full run configuration. Its fixed dates differ from the dashboard defaults in the screenshot.

**Research and education only. Not investment advice.** The example uses simulated prices. Market mode uses end-of-day data. VolatilityLab has no brokerage connection and places no orders.

## Offline CLI quick check

Use Python 3.14. Create and activate a virtual environment, then install
the frozen dependency set and run a fixed-window synthetic study.

```bash
python -m venv .venv
# Windows PowerShell: .venv/Scripts/Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python scripts/run_research.py --synthetic --ticker SPY --start 2016-01-04 --end 2025-12-31 --horizon 20 --model har_ridge --no-tune --out ./artifacts/quick-check --db ./artifacts/quick-check/experiments.sqlite
```

Open the generated `report.md` in the run directory. It contains baseline comparisons, interval
coverage and a simulated backtest. The fixed example uses 2,608 simulated sessions and does not
download market data or require Node.js.

## Using it

- **Quick start**: type a ticker, pick "Next 5 trading days" or "Next 20 trading days (about a
  month)", press **Analyse** (or try the offline demo). Every other setting sits under
  **More settings**.
- **Simple / Detailed**: Simple (the default) shows each view's plain-English summary, key
  numbers and key charts; Detailed shows all of the research evidence listed below.
- **At a glance** (top of Overview): the volatility outlook in plain words and where it sits in
  the stock's own history (percentile), the typical move over the horizon in % and in price (size,
  not direction), the market state, how strong the evidence is that the model beats simple
  forecasts (stronger / mixed / weak), and a **sizing calculator** showing what the
  volatility-targeting rule implies for an account size and risk target, next to how that rule
  actually did in the backtest. It is decision support, not a trade signal: nothing in the app
  says buy, sell or hold. Definitions: `src/reporting/glance.py` and docs/api.md.
- **Compare tickers**: analyse up to 10 tickers with the same settings, one after another, and
  sort them by forecast volatility, level versus their own history, typical move or evidence;
  open any row for the full analysis.

## What the six views show (Detailed mode)

1. **Overview**: seven summary cards (latest close, latest daily return, trailing 20-session
   realised volatility, forecast volatility, forecast interval, current regime with its
   membership probability, out-of-sample result versus the better baseline), a 3D volatility
   landscape of trailing realised volatility with the latest forecast, and its flat twin with
   exact numbers; price history, recent forecasts, measured findings, grouped warnings and data
   notes.
2. **Forecasts and evaluation**: the latest forecast and its 80 % interval, the holdout test
   (MAE, RMSE, QLIKE, relative improvement, Diebold-Mariano verdicts), development-period results
   (labelled optimistic), results by fold and by year, interval coverage, tuning and refit tables.
3. **Market regimes**: the current Gaussian-mixture state and its probabilities, the causal
   regime history on the price chart, state profiles and the rules behind each description,
   transitions and durations, a 3D state-space view with its flat twin, and an optional
   retrospective (in-sample) chart that is always labelled as such.
4. **Feature importance**: block permutation importance on the holdout, by feature and by group,
   with definitions of the leading features and the caveats.
5. **Backtest and risk**: buy-and-hold versus volatility targeting with historical volatility and
   with the ML forecast on identical dates, net and gross of illustrative costs: equity,
   drawdown, exposure, rolling volatility, annual returns, risk metrics, cost sensitivity and the
   trade log. All of it is labelled simulated.
6. **Research notes**: answers to eight research questions built from the run's measured
   results, hypotheses and future work, the experiment manifest, recent runs, downloads and a
   glossary.

Every value carries a provenance mark (observed, forecast, out-of-sample, simulated, model
probability, retrospective or caveat) made of a glyph, a label and a colour.

## Quick start

Requirements: Python 3.12 or later (tested with 3.14.4) and Node.js 22 or later (tested with
24.19.0) to build the frontend. No API key is needed.

```bash
# 1. Python environment
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# 2. Build the frontend once (exact versions from web/package-lock.json)
npm --prefix web ci
npm --prefix web run build

# 3. Run the API and the built frontend
python -m src.api
```

Open <http://127.0.0.1:8000>, select **Synthetic demo data (offline)** and press **Analyse**. For a market run, select the market data source and choose a ticker. With about ten years of
daily data from the local cache and both horizons computed, the pipeline took 7 to 9 seconds per
run on the development machine (16 logical cores); a first run also downloads the data.
The server binds to 127.0.0.1 only; see [docs/deployment.md](docs/deployment.md) for other hosts
and ports.

### Synthetic demo mode (offline)

Select **Synthetic demo data (offline)** as the data source, or start the server with
`AQRT_DEFAULT_MODE=synthetic` to make it the form's initial choice. Synthetic prices are
deterministic simulations, never market observations, and every view, chart and export of such a
run is labelled SYNTHETIC DEMO DATA. VolatilityLab never switches to synthetic data on its own
after a download failure.

### Development mode

```bash
python -m src.api                      # terminal 1: API on 127.0.0.1:8000
npm --prefix web run dev               # terminal 2: Vite on http://127.0.0.1:5173, proxies /api
```

`AQRT_API_URL` and `AQRT_WEB_PORT` change the proxy target and the dev port.

### Command line

```bash
python scripts/run_research.py --synthetic --ticker SPY
python scripts/run_research.py --ticker AAPL --horizon 5 --benchmark SPY --start 2016-01-01
python scripts/run_research.py --config configs/default.yaml --no-tune --out ./my_artifacts
```

The script runs the same pipeline, writes the artifacts and the export bundle, records the run in
the SQLite experiment store and prints a plain-text summary. `--refresh` downloads market data
again; an exported configuration JSON can be passed to `--config` to repeat a run.

## Docker

```bash
docker build -t aqrt .
docker run -p 8000:8000 aqrt
```

The multi-stage `Dockerfile` builds the frontend with Node 24.19.0, installs the pinned Python
packages on Python 3.14.4, runs as an unprivileged user and checks `/api/health`. **Docker build
not verified in the development environment** (Docker was not installed there). Details in
[docs/deployment.md](docs/deployment.md).

## Tests

```bash
pip install -r requirements-dev.txt    # adds pytest and httpx
python -m pytest -q                    # network tests are skipped unless --run-network is given
npm --prefix web run typecheck         # TypeScript, strict
npm --prefix web test                  # frontend unit tests (Node's built-in runner)
npm --prefix web run build             # type check + production build
```

The full-history tests use the original Windows fingerprints on Windows. On other platforms, they check the same input hash and compare every output table against a [fixed synthetic reference](tests/fixtures/full_tier_portable.json.gz) with small floating-point tolerances. Appending future data must leave prior regime probabilities exactly unchanged. See the [regression test](tests/test_full_tier_golden.py).

The Python tests cover target and feature timing, purged splits, label availability,
training-only preprocessing, a static scan for look-ahead code patterns, an end-to-end check that
appending later data never changes earlier results, signal-to-fill timing, hand-checkable
backtests (fills, holdings, costs, returns), risk metrics, missing-data and invalid-ticker
handling, reproducible synthetic runs, design-token contrast and every API endpoint.

`tests/test_frontend_build.py` (marked slow) runs the frontend type check and unit tests and a
production build into a temporary directory, then checks that plotly.js and three.js are separate
lazily loaded chunks and that nothing is loaded from the network. It is skipped when Node.js is
not installed.

## Project structure

```
src/
  config.py, settings.py   research configuration (frozen dataclasses) and environment settings
  pipeline.py              run_research(): data -> features -> walk-forward -> evaluation ->
                           regimes -> importance -> backtest -> manifest
  data/                    provider interface, yfinance and synthetic providers, cleaning, cache
  features/                causal features, forward target, volatility estimators
  models/                  baselines, ML models, purged splits, intervals, walk-forward
  evaluation/              losses, Diebold-Mariano comparisons, coverage, permutation importance
  regimes/                 causal Gaussian-mixture regimes and their descriptions
  backtesting/             engine, strategy comparison, risk metrics
  reporting/               manifest, SQLite store, artifacts, exports, notes, Markdown report
  visualization/           Plotly theme (from design/tokens.json) and chart builders
  api/                     FastAPI app, jobs and results cache, view/chart/scene/export payloads
web/                       React + TypeScript + Vite frontend (built into web/dist)
design/tokens.json         design tokens shared by the CSS and the Plotly template
configs/default.yaml       default research configuration
scripts/run_research.py    command-line research run
tests/                     pytest suite
docs/                      documentation (below)
```

Internal identifiers keep the project's original `aqrt` prefix (the `AQRT_*` settings, the
`aqrt-web` package, the `aqrt` Docker tag); only the name people see is VolatilityLab.

## Tested versions

The synthetic CLI example above ran on macOS arm64 with Python 3.14.11. The original stack was tested on Windows 11 with Python 3.14.4 and Node.js 24.19.0 (npm 11.17.0), with these exact
versions:

* Python (`requirements.txt`, `requirements-dev.txt`): fastapi 0.142.1, starlette 1.7.0,
  pydantic 2.13.5, uvicorn 0.54.0, plotly 7.1.0, pandas 3.0.6, numpy 2.5.3, scikit-learn 1.9.1,
  scipy 1.18.1, pyarrow 25.0.1, yfinance 1.7.0, PyYAML 6.0.3, joblib 1.6.0, threadpoolctl 3.7.0;
  for tests pytest 9.1.1 and httpx 0.28.1. `requirements-lock.txt` pins every package of the
  tested environment, transitive ones included (`pip install -r requirements-lock.txt`).
* Frontend (`web/package.json`): react and react-dom 19.3.0, three 0.186.1,
  @react-three/fiber 9.8.1, @react-three/drei 10.7.9, motion 13.4.6, plotly.js-dist-min 4.1.1,
  @fontsource/fira-sans and @fontsource/fira-code 5.3.0, typescript 7.0.2, vite 8.3.1,
  @vitejs/plugin-react 6.1.1.

## Limitations

* **Single-stock selection bias.** A result for one ticker does not generalise, and the suggested
  ticker list contains well-known companies and ETFs that still exist.
* **Overlapping targets.** Consecutive 20-session targets share 19 returns, so a two-year holdout
  holds only about two dozen independent outcomes; tests have little power and verdicts are
  evidence, not proof.
* **Free data are not point-in-time.** Yahoo Finance history can be revised, and the dividend
  adjustment is re-anchored whenever a new dividend or split occurs.
* **Adjusted prices are not execution prices.** The backtest fills at adjusted opens and closes
  with illustrative proportional costs and no spread, market impact or tax model.
* **Backtest versus live gap.** A simulation with ideal next-open fills cannot reproduce live
  trading, and the ML hyper-parameters were selected on the development period that the
  full-period backtest also covers.
* **Intervals have no coverage guarantee.** Serial dependence and regime shifts can make realised
  coverage differ from the nominal 80 %; it is always reported.
* **Shared server, no accounts.** When hosted through the documented Cloudflare tunnel, one
  process serves all visitors with per-visitor limits and hides internal errors. Visitors share
  a research worker and an in-memory cache of the 12 most recent runs by default, so another
  visitor's runs can evict yours. See [deployment](docs/deployment.md#hosting-on-a-public-server).

## Documentation

* [docs/methodology.md](docs/methodology.md): research question, target, leakage prevention,
  models, intervals, evaluation, regimes, importance, backtest, reproducibility, sensitivity checks
* [docs/model_card.md](docs/model_card.md): intended use, out-of-scope uses, observed results and
  failure modes
* [docs/features.md](docs/features.md): every feature with formula and lookback (generated)
* [docs/data.md](docs/data.md): provider, adjustment convention, quality checks, cache, synthetic
  mode
* [docs/architecture.md](docs/architecture.md): module contracts and the timing diagram
* [docs/api.md](docs/api.md): HTTP endpoints
* [docs/frontend.md](docs/frontend.md): web client, design tokens, motion and accessibility rules
* [docs/deployment.md](docs/deployment.md): local, development and Docker deployment
