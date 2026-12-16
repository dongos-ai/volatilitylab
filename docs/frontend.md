# Web frontend

The interface in `web/` is a React 19 + TypeScript (strict) single-page application built with
Vite 8 into `web/dist`, which the API serves on the same origin. Ticker views render API results. The intraday and industry routes read published evidence
and derive display statistics from the reported values. The component-level reference for developers
(props of every shared component, data hooks, backend assumptions) is `web/src/README.md`; this
page covers structure, design rules and how to extend the interface.

## Stack and versions

| Package | Version | Use |
|---|---|---|
| react, react-dom | 19.3.0 | UI |
| typescript | 7.0.2 | strict type checking (`npm --prefix web run typecheck`) |
| vite, @vitejs/plugin-react | 8.3.1, 6.1.1 | dev server and build |
| plotly.js-dist-min | 4.1.1 | renders the server's Plotly figure JSON |
| three, @react-three/fiber, @react-three/drei | 0.186.1, 9.8.1, 10.7.9 | the two 3D scenes |
| motion | 13.4.6 | view transitions and reveals |
| @fontsource/fira-sans, @fontsource/fira-code | 5.3.0 | bundled fonts |

Use Node.js 24 for the release build. The supported range is `^22.18.0 || >=24.0.0`.
The tests and build scripts import TypeScript directly. Node 22 users need [version 22.18 or later in that series](https://nodejs.org/en/blog/release/v22.18.0) to run them with the default settings.

Versions are pinned in `web/package.json` and `web/package-lock.json`. Run `npm --prefix web test`
to run Node’s built-in test runner. The [tests](../web/tests/) cover study data, routing, view preferences,
watchlists, symbol search, currency formatting and analysis tiers.

## Structure

```
web/
  index.html            entry document (no external resources)
  vite.config.ts        dev server on 127.0.0.1 (AQRT_WEB_PORT, default 5173), /api proxy (AQRT_API_URL)
  build/tokensPlugin.ts design/tokens.json -> virtual:aqrt-tokens.css + virtual:aqrt-tokens
  tests/                node --test unit tests (format, markdown, routes, validation, view mode,
                        presets, progress steps, watchlist helpers, money, ticker search, tiers)
  src/
    main.tsx            fonts, token CSS, global styles, <App />
    api/                types.ts (the contract), client.ts, cache.ts, hooks.ts, stream.ts (SSE +
                        polling), watchlist.ts (compare batches)
    state/              AppState (meta, runs, active run, openRun, display settings, Simple /
                        Detailed mode, job), viewMode store, ResearchForm draft + actions
    shell/              AppShell, ControlRail (quick block + More settings), QuickStart, BottomSheet,
                        Chrome (disclaimers, banner, header with the mode switch, status strip with
                        the analysis tier and the listing), TickerCombobox, ViewNav (tier-aware),
                        UnavailableView, StateViews (plain-step progress), viewRegistry
    views/<id>/         overview, forecasts, regimes, importance, backtest, notes, compare
    components/         Section, KpiCard/KpiGrid, MetricTable, FactList, Chart, SceneHeroSlot,
                        ProvenanceMark, Callout, WarningGroups, Tooltip, Detail, ViewModeSwitch,
                        TickerSearchInput, TierBadge, TierCallout, Money, ... (+ anyticker.css)
    motion/             easing and durations, useReducedMotion, Reveal, Tilt, ViewTransition
    three/              SceneHero (lazy wrapper), scene implementations, flat twins, camera rig
    lib/                format, markdown (safe subset), hash routes, validation, storage, viewMode,
                        presets, progressSteps, watchlist, money (listing currencies), tickerSearch
                        (search ranking and merging), tier (analysis tiers)
    tokens/             typed tokens from design/tokens.json
    styles/             global.css, shell.css, components.css, form.css
    dev/                component gallery with fixtures (#/gallery, not linked in the app)
```

### Views and routing

Hash routes, one lazily loaded chunk per view: `#/overview`, `#/forecasts` (optional `?h=5`),
`#/regimes`, `#/importance`, `#/backtest`, `#/notes` (the views of the active analysis) and
`#/intraday`, `#/industry` and `#/compare`. Each run view receives `ViewProps` (`runId, header, meta, display, params, navigate,
viewId`) and fetches its payload with `useView(runId, "<view>")`. Responses are cached per URL for
the page lifetime because a run's data never change.

Navigation labels are plain words (Overview, Forecasts, Market regimes, Model inputs, Backtest &
risk, Notes & downloads); each link's tooltip names the technical content. Three routes are independent of the six run views.
"Intraday study" and "Industry study" open the corresponding published evidence. "Compare tickers" works without an active run and the shell renders it with `CompareViewProps`
(`meta, settings, activeRunId, header, display, params, navigate, openRun, busy`), and opening a
row activates that run (GET /api/runs/{id}) and shows its Overview. Without an active run the nav
offers "Quick start", "Intraday study", "Industry study" and "Compare tickers".

The run's `RunHeader.available_views` drives the nav: a view the analysis tier has no content for
(a basic analysis has only Overview and Notes & downloads; a short-history analysis may lack
Market regimes or the Backtest) stays in the nav but is disabled: no link, `aria-disabled`, an
"unavailable" icon, still focusable, with the reason in its tooltip ("Not available in a basic
analysis: needs about 2.2 years of history; DEMO.L has 187 sessions (trading days)."). A direct
URL to such a view shows an explanatory panel (`shell/UnavailableView.tsx`: the reason, the tier
callout, links to Overview, Notes & downloads and Compare), never an error. Compare is always
enabled.

### Intraday study

Open `#/intraday` in the dashboard or the portable site. The [same React view](../web/src/views/intraday/index.tsx) runs in both places. Its state lives in the hash so selections survive reloads and work with browser history. The [selection parser](../web/src/views/intraday/study.ts) accepts fixed lists of values. Server credentials and local paths never enter a route.

| Try this route | What it changes |
| --- | --- |
| `#/intraday?h=6&vs=controls` | Compare the spread of the mean loss gap under shared and independent calendars in the block sensitivity section |
| `#/intraday?period=transport&h=6&vs=har` | Reversal versus HAR on the later six-hour panel |
| `#/intraday?ordering=swapped` | Swap the example unwinds while keeping their averages and the observed data fixed |
| `#/intraday?section=venue&grid=15&observed=Y` | Score on fifteen-minute Bybit prices after the AVAX shock |
| `#/intraday?section=universe&cohort=endpoint` | Select only series available at the endpoint |
| `#/intraday?section=record&asset=ETHUSDT&h=6` | Inspect six-hour ETH forecasts, settlement times and public receipts |
| `#/intraday?section=methods&shift=1` | Move the six observation times one hour later on historical dates and compare the loss gap with a full day |

[The build plugin](../web/build/intradayData.mjs) reads the published files, checks data digests and forecast-chain continuity, and prepares the daily series. The browser reads these values locally. The standalone entry uses SVG, embedded fonts and a content policy that prevents network connections. CSV exports use the displayed settings. The browser only needs a connection when a visitor follows an external link. If JavaScript is disabled or the script cannot load, the portable intraday file still displays the main conclusion, all four planned comparisons, and links to the paper and supporting evidence. React replaces that summary once it mounts.

```sh
npm --prefix web ci --ignore-scripts
npm --prefix web run intraday
(cd web && npx --no playwright install chromium firefox)
npm --prefix web run test:intraday
(cd web && STUDY_BROWSER=firefox node e2e/intraday.mjs)
```

The browser checks exercise the built `artifacts/intraday-study.html` at narrow and wide sizes with networking disabled. They cover keyboard navigation, URL state, readouts, exported scores and accessibility. On a narrow screen, readers can tap the chart to reach a region, then use the two arrows to move through individual points, including excluded dates. The Chromium run also exercises touch input. For the PDF, prior industry companion and completed offline package, use the [release instructions](../scripts/paper/README.md).

### Industry study and portable report

`#/industry?h=20&w=value&vs=own` selects the twenty-session value-weighted comparison
against Own. Allowed values are `5` or `20`, `value` or `equal` and `own` or `gjr`.
The [view](../web/src/views/industry/index.tsx) is loaded separately from active ticker
analyses. Changing filters updates the URL. The cumulative chart has a keyboard slider,
the industry matrix has arrow-key navigation and both studies have CSV downloads.
The study uses the same code in the app and in the self-contained HTML.

After `npm --prefix web ci --ignore-scripts`, build the portable HTML or also render
the report and preview into `artifacts/`. Install browser binaries once for testing
and PDF generation.

```bash
npm --prefix web run study
cd web
npx --no playwright install chromium
npm run test:study
npm run study:print
node e2e/industry.mjs ../docs/industry-study.html
```

After reviewing the HTML, PDF and PNG under `artifacts/`, copy those three files to `docs/`
and run `python scripts/package_study.py` from the repository root. The public ZIP contains
the HTML and PDF with fixed file names and timestamps. A test compares the uncompressed
bytes with the reviewed files.

The [builder](../web/build/study.mjs) inlines the CSS, JavaScript, local fonts and
licence notices. A content security policy permits the bundled script by hash. The
[offline browser test](../web/e2e/industry.mjs) exercises five widths, controls,
focus, contrast and CSV contents. Use `STUDY_BROWSER=firefox` or `webkit` with the
corresponding Playwright binary to check a second engine. Automated accessibility
checks cover a subset of issues. They cannot establish full conformance.

For the integrated path, build the normal frontend first. From the repository root
start `AQRT_DEFAULT_MODE=synthetic AQRT_ONLINE_SEARCH=0 python -m src.api` on a fresh
local instance. In another shell run `node web/e2e/dashboard.mjs`. This launches an
actual two-horizon analysis and checks the exported GJR and selected-model loss
differences against the same forecasts.

### Simple and Detailed modes

A switch in the header ("Simple" / "Detailed", with a one-line explanation in its tooltip) sets
the reading level for every view. It is remembered per browser and is Simple for first-time
visitors. Simple shows each view's plain summary, key charts and key numbers; research evidence
is wrapped in `<Detail label>` and replaced by a "Show full evidence: <label>" button that
switches to Detailed and scrolls to that block. Detailed shows everything the views showed before
the switch existed. Caveats, negative results and disclaimers are visible in both modes.

### Layout

* From 768 px wide: a sticky research-setup rail on the left and the main column on the right.
* Below 768 px: one column; the research setup opens as a modal bottom sheet from a floating
  button, and the view navigation scrolls sideways.
* Main column order: disclaimers, synthetic-data banner (synthetic runs), header (the VolatilityLab
  mark and wordmark with the one-line purpose under it), status strip
  (ticker with its listing: type, exchange and price currency; the analysis tier as a badge whose
  tooltip explains it, with the number of sessions; last available session, training cutoff of
  the latest forecast model or "No model" in a basic analysis, provider, retrieval time and cache
  use), progress and messages, view navigation, the view, footer.
* Without an active run the main column shows a quick start: a big search for any stock or ETF
  by name or symbol, with validation, two presets ("Next 5 trading days" and "Next 20 trading days (about a month)",
  horizon 5 and 20), example tickers (SPY, QQQ, AAPL, NVDA, MSFT, TSLA), "Analyse", "Try the
  offline demo (synthetic data)" (switches to synthetic mode explicitly) and three lines on what
  the analysis gives.
* The research setup starts with the same quick block (ticker, forecast period, Analyse); every
  other control is under "More settings": data source, benchmark, dates, model, backtest target
  and costs, Advanced settings, Refresh data and Retrain models, with their captions. On phones
  the bottom sheet opens on the quick block.
* The research form mirrors `FormInputs`. Changing a field never runs anything; only the three
  actions do (Analyse, Refresh data, Retrain models). Display settings (chart period, log scale,
  baselines, retrospective regimes) only change chart requests.
* While an analysis runs, the progress panel shows the ticker, the percentage and seven plain
  steps (Downloading prices, Building features, Training forecasts, Finding market regimes,
  Measuring what the model relies on, Simulating the backtest, Saving results), each marked done,
  in progress or to do by icon and text; the current step is announced politely.
* Name and icon: the product name is VolatilityLab (`lib/brand.ts`; the server sends the same
  name as `Meta.app.name`). Browser tabs read "Overview: SPY | VolatilityLab", "Compare tickers |
  VolatilityLab" or just "VolatilityLab" on the quick start. The favicon is `web/public/favicon.svg`
  (copied to the root of `web/dist` by the build): an original volatility-burst mark in the teal token
  on the canvas colour, drawn again as the header mark. Internal identifiers keep the `aqrt` prefix
  (`AQRT_*` settings, the `aqrt.*` storage keys, the `aqrt-web` package, the `aqrt_dark` chart template).

## Any stock or ETF

### Symbol search

The ticker fields (quick start, research setup, and Compare through the same component) search
any stock or ETF by name or symbol. `components/TickerSearchInput.tsx` is an ARIA 1.2 combobox:

* The built-in list's matches appear at once; `GET /api/tickers/search` runs about 250 ms after
  the last keystroke, a newer query aborts the older request, and answers are cached per query for
  10 minutes (`useTickerSearch` in `api/hooks.ts`; ranking and merging in `lib/tickerSearch.ts`).
* Online rows are appended below the built-in ones; a built-in row only gains its type and
  exchange, so nothing moves under the pointer. Each row shows the symbol, the name, a "Stock" or
  "ETF" tag (text, with a different outline shape) and the exchange.
* A footer line under the rows is always present while the list is open (so the popup does not
  jump): "Searching stocks and ETFs online…", the server's note when online search is unavailable
  ("Online search is unavailable right now; showing the built-in list. You can still type any
  symbol.") or the source. The number of suggestions is announced politely once the search settles.
* Keys: Down opens the list and moves, Up moves, Enter picks the highlighted row (or starts the
  analysis when none is highlighted), Escape closes only the list, Tab leaves. `aria-activedescendant`
  marks the highlighted row.
* Free typing of any symbol stays possible and is never rewritten: a picked row sets the provider's
  symbol exactly; any other text is checked with `GET /api/tickers/validate` and the result is
  shown under the field (a status line that keeps its height). While the list is open the text may
  be a name being searched, so a symbol-format error waits until the list closes (it still blocks a
  run). A picked row also names its listing ("Vodafone Group Plc · Stock · London").

### Analysis tiers

Every run is a **full**, **short-history** or **basic** analysis (decided by the pipeline from
the usable history, `RunHeader.tier`). The interface never hides it:

* The status strip's "Analysis" field shows a badge (bars icon filled 3 / 2 / 1 plus the label,
  never colour alone) whose tooltip carries the server's explanation, and the number of sessions.
* `components/TierCallout.tsx` (placed by the views; Overview puts it at the top of a short or
  basic analysis) gives the title ("Less reliable: fewer test points" / "No machine-learning
  model"), the server's explanation, what is included and not included, and a next-tier hint:
  "About 18 more months of trading history would allow a short-history analysis with a tested
  model ..." for a young listing, or "An earlier start date (under More settings) would allow ..."
  when the chosen start date limits the history.
* Views a tier has no content for are disabled in the nav and explained on a direct link (see
  "Views and routing").

### Currencies

Prices and amounts are shown in the listing's own currency, from the provider's code
(`StatusStrip.currency`, `GlanceView.currency`, `WatchlistRow.currency`), with `lib/money.ts`:

* ISO codes use `Intl.NumberFormat` (en-US, symbols that are never ambiguous: "$" only for US
  dollars, "CA$", "A$", "HK$") and the currency's own decimals ("¥1,235", "₹1,234.50", "€1,234.50").
* Prices quoted in minor units stay as quoted: "122.70p" for British pence (GBp) with the tooltip
  "British pence (1/100 of a pound)"; South African cents (ZAc) and Israeli agorot (ILA) likewise.
  A calculation that needs the major currency (the sizing calculator) converts explicitly with
  `toMajorUnits` (GBp -> GBP / 100, ZAc -> ZAR / 100, ILA -> ILS / 100) and states it.
* A code the browser does not know is written after the number ("1,234.50 XYZ"), never guessed;
  synthetic runs show plain numbers in "simulated price units".
* `MetricTable currency={...}` formats money columns in the listing currency (backtest amounts are
  in the listing currency, in units of the initial capital) and names the unit under the table when
  it needs words; `<Money>` does the same for a single amount.

## Design tokens

`design/tokens.json` is the single source of colour, type scale, line heights, weights, spacing,
radii, motion and chart tokens:

* The Vite plugin `web/build/tokensPlugin.ts` turns it into CSS custom properties at build time
  (`--color-*`, `--regime-0..7`, `--prov-*`, `--fs-*` in rem, `--space-0..9`, `--radius-*`,
  `--ease`, `--dur-*`, `--tilt-max`) and a typed module (`src/tokens`) for places CSS cannot
  reach (three.js materials, canvas).
* `src/visualization/theme.py` reads the same file to build the `aqrt_dark` Plotly template, so
  server-built charts use the panel colours and fonts of the page. The Dockerfile copies
  `design/` into both build stages for this reason.
* Palette: graphite canvas `#121417`, panel `#1A1D22`, ink `#E6E8EB`; teal `#2EC4B6` for
  forecasts, blue `#5B9BF0` for observed data, amber `#F2A93B` for simulated results and
  caveats; green and red for gains and losses; violet and slate are for marks only, never text.
* Type: Fira Sans with tabular figures for text and numbers; Fira Code only for formulas and
  hashes.
* Components never contain hex values; they use the custom properties.
* `tests/test_design_tokens.py` computes WCAG contrast from the file: text colours at least
  4.5:1 on the canvas and both surfaces; grid, axis and strong borders at least 3:1 on the chart
  surface; accent marks at least 3:1.

## Provenance marks

Every value says where it comes from with a `ProvenanceMark`: a glyph, a sentence-case label and
a colour, so colour is never the only cue. Kinds (from `tokens.provenance`):

| Kind | Label | Glyph | Colour | Meaning |
|---|---|---|---|---|
| `observed` | Observed | filled disc | blue | historical end-of-day data |
| `forecast` | Forecast | ring | teal | a prediction about sessions that had not happened |
| `out_of_sample` | Tested on unseen data (tooltip: out-of-sample) | ring with dot | teal | historical forecasts scored against unseen outcomes |
| `simulated` | Simulated | square | amber | backtests and synthetic demo data |
| `model_probability` | Model probability | diamond | violet | membership probability inside the fitted mixture |
| `retrospective` | Retrospective | open diamond | violet | in-sample fit that used later data |
| `warning` | Caveat | triangle | amber | a limitation that affects the reading |

The mark's label is always text-coloured, so contrast holds for every kind. On synthetic runs
observed series are shown as simulated. Cards carry the backend's badge mapped to a kind. The
labels come from `design/tokens.json` except "Tested on unseen data", a plain-words display label
set in `ProvenanceMark` (`PLAIN_LABELS`); server-built charts keep the token label.

## Honesty rules in the interface

* Numbers are the API's; the frontend rounds only for display (`lib/format.ts`) and renders
  backend display strings unchanged.
* Negative results, warnings and disclaimers are never removed: `WarningGroups` lists every
  item (the model-performance group is open by default) and verdict callouts show "worse" as
  prominently as "better".
* Gains and losses carry a sign and an icon in addition to colour.
* Missing values show as "n/a" (announced as "not available"), never as 0.
* The retrospective regime chart appears only when the display toggle is on and is labelled
  Retrospective.

## Motion

* One easing curve, `cubic-bezier(0.22, 1, 0.36, 1)`, and durations from the tokens (fast 160 ms,
  base 240, view 320, slow 420, stagger 60).
* Only `transform` and `opacity` are animated.
* View changes: a 320 ms depth crossfade (`ViewTransition`: opacity, scale 0.985 and a few pixels
  of vertical movement).
* KPI cards: a staged entrance once per run (60 ms stagger, capped) and a pointer tilt of at most
  4 degrees, only for fine pointers that can hover.
* Scroll reveals (`Reveal`) are used on section headers only, never on numbers, tables or charts.
* Charts never animate: Plotly transitions are removed before rendering, and the chart area is
  reserved at its final height while loading.
* `prefers-reduced-motion: reduce` turns motion off: every animated component renders its end
  state, a global rule removes CSS transitions and animations, and the 3D cameras are static.

## 3D scenes and their flat twins

* **Volatility landscape** (Overview): trailing realised volatility for 5, 10, 20 and 60-session
  windows over the last 504 sessions (every second session) as a surface, with the latest
  forecast and its interval at the front edge.
* **Regime state space** (Regimes): causal out-of-sample regime assignments in (volatility,
  60-session momentum, drawdown) space, with shape and colour per state and the current session
  highlighted.

Rules implemented by `three/SceneHero.tsx` and `components/SceneHeroSlot.tsx`:

* The scene code (three.js and react-three-fiber) is a separate chunk loaded only when the stage
  comes within 300 px of the viewport; the stage height is reserved from the first paint.
* The frame loop runs only while the stage is on screen and the tab is visible.
* The camera swings slowly around the default view (a sinusoidal yaw with a 90-second period)
  with a small pointer parallax; under reduced motion the camera is static. A "Pause motion"
  button and keyboard camera buttons (rotate left, rotate right, reset) are provided.
* Every scene is paired with a flat twin that is always rendered right after it, never hidden
  behind a toggle, and fed by the same scene payload. Volatility landscape: a readout of the latest
  values next to the scene, and further down the Overview a heatmap (`vol_landscape_heatmap`) with
  a table of every sampled value. Regime state space: the 2D scatter (`regime_scatter`), the
  session count per state and the coordinates of the last session; the state profiles table is in
  the same view. The 3D stage is a labelled image (`role="img"` with the payload's text
  alternative).
* Without WebGL, after a lost WebGL context or if the scene fails, the flat view takes over.
* No remote assets: no drei `Environment`, `Stage`, `Text`, `Text3D` or remote models; labels are
  HTML.

## Readability

* Plain words first, the technical term second ("forecast error score (QLIKE)", "final test
  period (holdout)"); volatility in "% a year"; horizons in trading days (one market session
  each, explained once).
* Prose, captions and callouts wrap at about 70 characters (`--prose-max`); callout, verdict and
  section subtitles use the base size; labels that used the 12 px step (facts, table headers and
  captions, KPI sub-lines, status labels, field hints and errors, chart captions) use 14 px.
* Key numbers are larger (KPI values up to 36 px); level-2 section titles are 24 px from 768 px;
  sections are separated by 32 px and a rule.
* Tables have slightly taller rows and zebra striping (a 40 % step from the surface towards
  surface_alt). Every text colour keeps at least 4.5:1 on the stripe, the hover and the
  highlighted row; the new colour pairs were checked against `design/tokens.json`.

## Accessibility

* WCAG AA contrast for text, chart text, gridlines and marks (enforced from the tokens by tests).
* Visible focus on every control (2 px focus colour, 2 px offset); skip link to the main content;
  landmarks (`main`, `nav` with `aria-current`); one `h1`, section titles `h2`.
* Tooltips open on hover and focus and close with Escape; the phone setup sheet is a modal
  dialog that keeps focus inside and returns it on close.
* Charts have a text alternative (`ChartRef.alt`) and an HTML title, subtitle and provenance.
* Tabular figures everywhere; sentence case; no information by colour alone.
* Wide tables scroll inside their own region (`overflow-x: auto`) instead of widening the page,
  so the layout can work from phone width to wide desktops.

## Offline behaviour

Fonts, plotly.js and three.js are bundled at build time; the built `index.html` and CSS
reference no other origin, and nothing is fetched from a CDN at runtime. The only network traffic
is to VolatilityLab's own API (and from the API to Yahoo Finance when market data must be
downloaded).

## Adding a view

1. Add the payload type to `web/src/api/types.ts`, the matching Pydantic model to
   `src/api/models.py`, a builder in `src/api/views.py` that only reads the `ResearchResult`, and
   the route in `src/api/app.py` (plus tests in `tests/test_api.py`).
2. Register the id in `web/src/lib/routes.ts` (`VIEWS`, with label and description) and in
   `web/src/shell/viewRegistry.ts` (lazy import in both `VIEW_COMPONENTS` and `preloadView`).
3. Create `web/src/views/<id>/index.tsx` with a default export taking `ViewProps`. Load data with
   `useView`, show `ErrorPanel` on error and `ViewSkeleton` while loading. The shell already shows
   the disclaimers, synthetic banner and status strip.
4. Build it from shared components: `Section` (with a provenance), `KpiGrid`, `MetricTable`,
   `FactList`, `Chart` (with a `ChartRef` from the payload), `SceneHeroSlot` for any 3D content
   (always with a flat twin), `WarningGroups` for caveats.
5. Follow the rules above: tokens instead of literal colours, a provenance mark on every value,
   sign and icon for gains and losses, motion only through `motion/`, no data inside `Reveal`.
6. Run `npm --prefix web run typecheck`, `npm --prefix web test` and a build, and add the new
   component states to the gallery (`#/gallery`) if they are new.
