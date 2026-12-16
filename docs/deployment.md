# Deployment

VolatilityLab has a static research site and a separate Python dashboard. The static site presents the fixed research results. The dashboard adds configurable end-of-day stock and ETF analysis. All outputs are for research and education.

## Publish the research site

The [intraday study](../research/intraday/README.md) and industry companion run without an API. Follow the [build and packaging instructions](../scripts/paper/README.md) to generate the site in an empty directory. Only the following files belong at its root.

- `index.html`, `industry.html` and `paper.pdf` hold the two interactive studies and the intraday paper.
- `VolatilityLab-Intraday.zip` keeps the locally linked companion files together.
- `LICENSE.txt`, `preview.png`, `SHA256SUMS` and `.nojekyll` provide the licence, link preview, checksums and static hosting marker.

The publication target is the root of `gh-pages`. The folder contains no server code, secrets, cache or raw archive. Verify the digest list locally before deployment and compare the public byte streams with the build afterwards. Keep the site under `/volatilitylab/` to preserve its canonical links. The [browser check](../web/e2e/intraday.mjs) accepts either a file or the deployed URL.

```sh
(cd artifacts/review && shasum -a 256 -c SHA256SUMS)
node web/e2e/intraday.mjs artifacts/review/index.html
node web/e2e/intraday.mjs https://dongos-ai.github.io/volatilitylab/
```

## Local run

The full dashboard starts with `python -m src.api`. Uvicorn serves the FastAPI JSON endpoints under `/api` and the built frontend from `web/dist` at `http://127.0.0.1:8000`. See [visitor limits](#visitor-limits) and [hosting on a public server](#hosting-on-a-public-server) for the optional tunnel configuration.

Use Python 3.12 or later and Node.js 24. The release checks use Python 3.14. The frontend
also supports Node.js 22 starting at 22.18.0. See the [frontend requirements](frontend.md#stack-and-versions).

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt        # requirements-dev.txt adds pytest and httpx

npm --prefix web ci                    # exact versions from web/package-lock.json
npm --prefix web run build             # type check + production build into web/dist

python -m src.api                      # http://127.0.0.1:8000
```

Options: `python -m src.api --host HOST --port PORT --log-level LEVEL`, or the environment
variables `AQRT_HOST` and `AQRT_PORT`. If `web/dist` has not been built, the API still runs and
`/` shows a page with the build commands.

Other settings (see `.env.example`; a `.env` file in the project root is read when
python-dotenv is installed, which is optional):

| Variable | Default | Purpose |
|---|---|---|
| `AQRT_CACHE_DIR` | `./data_cache` | Parquet cache of downloaded prices |
| `AQRT_ARTIFACT_DIR` | `./artifacts` | run artifacts and the SQLite experiment store |
| `AQRT_DEFAULT_MODE` | `market` | initial data source of the research form (`market` or `synthetic`) |
| `AQRT_N_JOBS` | one per physical core, at most 8 | parallel model fits; `1` = serial |
| `AQRT_PARALLEL_BACKEND` | `loky` | `loky` (processes) or `threading` |
| `AQRT_RATE_LIMITS` | `public` | visitor limits of the public site: `public`, `all` or `off` (see [Visitor limits](#visitor-limits)) |
| `AQRT_MAX_CACHED_RESULTS` | `12` | finished results kept in memory (3 to 100), shared by everyone who uses the server |
| `AQRT_ERROR_DETAILS` | off | `1`, `true` or `yes` show the exception text and Python traceback of unexpected failures in the browser, for local debugging only. Leave it off on the public site: off, visitors get a plain message and the traceback goes to the server log only |

No credentials or API keys are needed.

## Development mode

Run the backend and the Vite dev server side by side; Vite serves the frontend with hot reload
on `http://127.0.0.1:5173` and proxies `/api` to the backend.

```bash
python -m src.api                      # terminal 1: API on 127.0.0.1:8000
npm --prefix web run dev               # terminal 2: http://127.0.0.1:5173
```

`AQRT_API_URL` (default `http://127.0.0.1:8000`) sets the proxy target and `AQRT_WEB_PORT`
(default 5173) the dev port, for example
`AQRT_API_URL=http://127.0.0.1:8001 AQRT_WEB_PORT=5174 npm --prefix web run dev`. The dev server
binds to 127.0.0.1 and refuses to start if the port is taken.

## Docker

```bash
docker build -t aqrt .
docker run --rm -p 127.0.0.1:8000:8000 aqrt           # open http://127.0.0.1:8000
```

The [verification workflow](../.github/workflows/verify.yml) includes a container job.
It builds the image, polls `/api/health`, replays the industry evidence inside the
container and checks a synthetic ticker run in Chromium.

The [Dockerfile](../Dockerfile) uses two stages.

1. `node:24.19.0-slim` copies `design/` (the design tokens are imported by the frontend build)
   plus the aggregate study summaries and `web/`. It runs `npm --prefix web ci --ignore-scripts
   --no-audit --no-fund` and `npm --prefix web run build`.
2. `python:3.14.4-slim` installs `requirements.txt` with `requirements-lock.txt` constraints and copies
   `src/`, `configs/`, `design/`, `research/`,
   `scripts/`, `docs/`, `README.md`, `pyproject.toml` and the built `web/dist` from stage 1,
   creates `/app/data_cache` and `/app/artifacts`, and runs as the unprivileged user `appuser`.
   It sets `AQRT_CACHE_DIR=/app/data_cache`, `AQRT_ARTIFACT_DIR=/app/artifacts` and
   `AQRT_PORT=8000`, exposes port 8000 and starts
   `python -m src.api --host 0.0.0.0 --port 8000`.

`.dockerignore` excludes the virtual environment, caches, artifacts, `.env`, `.git`,
`web/node_modules` and `web/dist`. To keep downloaded data and run artifacts between container
runs, mount volumes, for example
`docker run -p 127.0.0.1:8000:8000 -v aqrt-cache:/app/data_cache -v aqrt-artifacts:/app/artifacts aqrt`.

## Health check

`GET /api/health` returns `{"status": "ok", "version": "0.4.0", "frontend_built": true}` with
status 200 (verified locally with `python -m src.api`). The Docker `HEALTHCHECK` (every 30 s,
timeout 5 s, start period 20 s, 3 retries) calls it with Python's standard library because the
slim image has no curl, and treats anything other than status 200 with `"status": "ok"` as
unhealthy.

## Network binding

* `python -m src.api` binds to `127.0.0.1` by default, so only the local computer can reach it.
  The server never listens on all interfaces unless told to (`--host 0.0.0.0` or `AQRT_HOST`).
* Inside the container the command passes `--host 0.0.0.0`, which is required for the published
  port to work; `docker run -p 8000:8000` publishes it on all host interfaces, while
  `docker run -p 127.0.0.1:8000:8000 aqrt` keeps it local.
* The Vite dev server binds to 127.0.0.1.

## Offline operation

At runtime VolatilityLab needs no internet access except to download market data:

* Fonts (Fira Sans, Fira Code via `@fontsource`), plotly.js and three.js are bundled into
  `web/dist` at build time; `index.html` and the stylesheets reference no other origin, and the
  3D scenes use no remote environment maps, models or fonts.
* Synthetic demo mode never touches the network. Market-data mode contacts Yahoo Finance only
  when a research run needs data that are not in the local cache, or when the user presses
  "Refresh data". A download failure stops the run with advice; it never falls back to
  synthetic data.
* Exception: FastAPI's interactive API pages `/docs` and `/redoc` load their scripts and styles
  from cdn.jsdelivr.net. VolatilityLab does not use them; `/openapi.json` is served locally.
* Installing the Python and npm dependencies and building the image of course need the network.

## Visitor limits

In a Cloudflare named tunnel setup, `cloudflared` on the same host forwards each request to `http://127.0.0.1:8000` and adds
the `CF-Connecting-IP` header with the visitor's address. `src/api/ratelimit.py` uses that to
limit, per visitor, how often new work can start, so the single research worker and the PC's IP
address (Yahoo Finance rate-limits by IP) stay available for everyone. Over a limit the visitor
gets a plain "Please wait a moment" message saying when the next start is possible (HTTP 429
with `Retry-After`; details in [the API reference](api.md#visitor-limits)). Results already
computed, charts, exports, health and the static frontend are never limited, and reusing a stored
result of identical settings is free.

How a request is classified (`AQRT_RATE_LIMITS=public`, the default):

* from loopback with `CF-Connecting-IP`: a visitor forwarded by the local cloudflared, keyed by
  that header's IP (IPv6 by its /64 network);
* from any other address: a remote visitor keyed by that address; a `CF-Connecting-IP` header it
  sends is ignored, because anyone could send one;
* from loopback without the header: you, on this PC (`http://127.0.0.1:8000`), never limited.
  Using the public hostname from this PC goes through Cloudflare and counts like any visitor.

`AQRT_RATE_LIMITS=all` limits local use too (all local requests share one bucket; handy to try
the messages), `off` disables the limits; any other value means `public`.

| Variable | Default | Limit |
|---|---|---|
| `AQRT_LIMIT_RUNS_PER_HOUR` / `AQRT_LIMIT_RUNS_BURST` | 12 / 4 | new research runs (`POST /api/runs` that would compute) per visitor |
| `AQRT_LIMIT_COMPARES_PER_HOUR` / `AQRT_LIMIT_COMPARES_BURST` | 4 / 2 | new comparisons (`POST /api/watchlist`, at most 10 tickers each) per visitor |
| `AQRT_LIMIT_SEARCHES_PER_MINUTE` / `AQRT_LIMIT_SEARCHES_BURST` | 60 / 20 | symbol searches per visitor |
| `AQRT_LIMIT_SEARCHES_GLOBAL_PER_MINUTE` / `AQRT_LIMIT_SEARCHES_GLOBAL_BURST` | 240 / 60 | symbol searches across all visitors |
| `AQRT_LIMIT_MARKET_RUNS_GLOBAL_PER_HOUR` / `AQRT_LIMIT_MARKET_RUNS_GLOBAL_BURST` | 120 / 30 | market-data runs started by visitors, all together (each ticker of a comparison that computes counts) |
| `AQRT_LIMIT_MAX_VISITORS` | 10000 | buckets kept per limit (least recently active visitors are forgotten first) |

Each limit is a token bucket: the burst is how many starts are possible at once, the rate how
fast that allowance comes back. A per-period value of `0` switches that one limit off; a value
that is not a whole number (or a burst below 1) means the default. The buckets live in memory:
a restart resets them, and idle buckets are dropped once they would be full again.

Requirements for the classification to hold:

* Keep the server on `127.0.0.1` (the default) with cloudflared on the same PC pointing at
  `http://127.0.0.1:8000` (or `http://localhost:8000`). If the port were reachable from the
  network, requests from other machines would still be limited by their own address, but the
  tunnel is the intended way in.
* uvicorn trusts `X-Forwarded-For` only from `127.0.0.1,::1` by default and then uses the
  right-most (Cloudflare-appended) address, which gives the same key. Never set
  `FORWARDED_ALLOW_IPS=*`, not even with the server on 127.0.0.1: uvicorn then uses the left-most
  entry, which the visitor writes, so every request can claim a new address and the per-visitor
  limits stop working. Set it only to the exact address cloudflared connects from. As a
  safeguard, `python -m src.api` ignores `FORWARDED_ALLOW_IPS=*` while the limits are on: it
  keeps `127.0.0.1,::1` and logs a warning.
* In a container, cloudflared's requests arrive from the container network, not from loopback,
  so the header is ignored and all tunnel traffic would share one bucket: set
  `FORWARDED_ALLOW_IPS` to the exact address cloudflared connects from, never `*` (for the
  reason above). uvicorn then uses the right-most, Cloudflare-appended `X-Forwarded-For` address.
  Or run the server directly on the host as above.
* Keep Cloudflare's "Remove visitor IP headers" Managed Transform off. Without
  `CF-Connecting-IP` and `X-Forwarded-For` the visitors cannot be told apart: such requests are
  recognised as tunnel traffic by Cloudflare's `CF-Ray` / `CDN-Loop` headers and then share one
  bucket, so all visitors together get the allowance of one.

Known limit: the per-visitor limits count per address (IPv4 per address, IPv6 per /64 network).
Someone who controls many addresses, for example a routed IPv6 /48, gets many fresh buckets;
then only the shared caps and the single research worker (one run at a time, others get "busy")
hold. For defence in depth, add a Cloudflare WAF rate-limiting rule for `POST /api/runs` and
`POST /api/watchlist` on the served zone.

## Hosting on a public server

The following example runs the server and tunnel on the same computer.

* `python -m src.api` on this PC, bound to `127.0.0.1:8000` (the default), and `cloudflared` on
  the same PC running a Cloudflare named tunnel to `http://127.0.0.1:8000`. No port is opened on
  the router or the firewall; Cloudflare terminates TLS.
* [Visitor limits](#visitor-limits) on (`AQRT_RATE_LIMITS=public`, the default), with the
  requirements listed there.
* Error details off (`AQRT_ERROR_DETAILS` unset, the default): an unexpected failure shows
  visitors a plain message, and the traceback goes to the server log only. Folders are shown
  relative to the project (`artifacts/<run id>`), never as absolute server paths, and manifests
  name only the operating system (for example "Windows"), not its build.
* A current frontend build: after updating the code, run `npm --prefix web run build`, then
  restart `python -m src.api` so the server loads the new code. Check before pointing the tunnel
  at it: `curl -s http://127.0.0.1:8000/api/meta` reports `app.name` "VolatilityLab", and symbol
  searches sent with `-H "CF-Connecting-IP: 198.51.100.9"` get HTTP 429 after the first 20.

There is no authentication and there are no user accounts, so visitors share one server:

* Anyone can start research runs within the visitor limits (one at a time across all visitors;
  each uses the CPU for seconds to minutes and may download data) and can read every run held in
  memory.
* Finished results are kept in one in-memory cache of the 12 most recent runs by default
  (`AQRT_MAX_CACHED_RESULTS`), shared by everyone, and the "active run" is global to the process.
  Other visitors' runs can evict yours; the views then say that the analysis is no longer loaded,
  and pressing Analyse with the same settings recomputes it (identical numbers).
* Runs write artifacts and a SQLite experiment store to this PC's disk. The recent-runs list
  (ticker, settings and scores of every recorded run, no visitor information) is visible to every
  visitor.

Exposing the port directly (a public IP, or `--host 0.0.0.0` without a firewall) is not the
supported setup; use the tunnel. The disclaimers (research and education only, not investment
advice, end-of-day data) must remain visible.
