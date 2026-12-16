# Web frontend: structure and conventions

React 19 + TypeScript (strict) + Vite 8. FastAPI serves the built `web/dist`; in development
Vite proxies `/api` to the backend. Everything works offline at runtime: fonts, plotly.js and
three.js are bundled, nothing is fetched from a CDN.

The [intraday view](views/intraday/index.tsx) and [industry view](views/industry/index.tsx)
also ship as portable HTML. See [study routes and browser checks](../../docs/frontend.md#intraday-study).

## Run it

```bash
# terminal 1, project root: the API on 127.0.0.1:8000
python -m src.api

# terminal 2, web/  (Node is in "C:/Program Files/nodejs" on this machine)
npm run dev            # http://127.0.0.1:5173, proxies /api -> AQRT_API_URL (default :8000)
npm run typecheck      # tsc --noEmit (TypeScript 7)
npm test               # node --test on the pure libs (format, markdown, routes, validation, view mode,
                       # presets, progress steps, watchlist helpers, money, ticker search, tiers)
npm run intraday       # build the portable study in ../artifacts
npm run test:intraday  # exercise it offline with Playwright
npm run build          # typecheck + vite build -> web/dist
```

`AQRT_API_URL` and `AQRT_WEB_PORT` override the proxy target and the dev port. The component
gallery with fixture data lives at `#/gallery` (not linked from the app).

## Layout of `src/`

| Path | What it holds |
| --- | --- |
| `api/types.ts` | The API contract (read-only here; the backend mirrors it). |
| `api/client.ts` | `apiGet`, `submitRun`, `postForStatus`, `validateTicker`, `searchTickers`, URL builders (`urls`, `chartUrl`, `sceneUrl`), `ApiRequestError`, `toMessage`. |
| `api/cache.ts`, `api/hooks.ts` | Shared keyed cache and the data hooks (below). |
| `api/stream.ts` | `useStreamedTask`: snapshot + Server-Sent Events + polling fallback, shared by jobs and watchlist batches. |
| `api/watchlist.ts` | Compare / watchlist API: `submitWatchlist`, `watchlistRequest`, `useWatchlistBatch`, `useWatchlistIndex`. |
| `state/AppState.tsx` | Context: meta, runs index, active run and its header, `openRun`, display settings, Simple / Detailed `viewMode`, current job, messages, `submit`. |
| `state/viewMode.ts` | The Simple / Detailed store and `useViewMode()` (also exported from `components`). |
| `state/ResearchForm.tsx` | The research-form draft shared by the quick blocks, the desktop rail and the phone sheet, plus `useResearchActions()`. |
| `shell/` | App shell: rail + `ControlRail` (quick block + "More settings"), `QuickStart` (empty state), `TickerCombobox` (the setup's ticker field on `TickerSearchInput`), disclaimers, synthetic banner, header with the mode switch, status strip (with the analysis tier and the listing), view nav (tier-aware), `UnavailableView` (a direct link to a view the tier lacks), bottom sheet, plain-step progress, view registry. |
| `components/` | Shared components (barrel: `components/index.ts`). |
| `motion/` | Easing/durations, `useReducedMotion`, `Reveal`, `Tilt`, `ViewTransition`, stagger helpers, `useParallax`. |
| `lib/` | Pure helpers: `format.ts`, `markdownParse.ts` + `markdown.tsx`, `routes.ts` + `useRoute.ts`, `validation.ts`, `glossary.ts`, `storage.ts`, `useMediaQuery.ts`, `viewMode.ts`, `presets.ts` (quick-start presets and example tickers), `progressSteps.ts` (plain progress steps), `watchlist.ts` (ticker lists, level / evidence labels, row sorting), `money.ts` (money in the listing currency), `tickerSearch.ts` (search ranking, merging, labels), `tier.ts` (analysis tiers: labels, view availability, reasons, hints), `brand.ts` (the product name `APP_NAME` = "VolatilityLab", tab titles via `documentTitle`, the wordmark split). |
| `tokens/` | Typed tokens from `design/tokens.json` (via the `virtual:aqrt-tokens` module). |
| `styles/` | `global.css`, `shell.css`, `components.css`, `form.css`. |
| `three/` | `<SceneHero>` (stable, lazy) and the scene implementation(s). |
| `views/<id>/index.tsx` | One view per route; default export, lazy-loaded. `views/compare` takes `CompareViewProps` (no run needed). |
| `dev/` | Gallery, fixtures, payload summary, placeholder view scaffolding. |

## Design tokens

`design/tokens.json` is the single source for colour, type, spacing, radii, motion and chart
tokens (the Python Plotly template reads the same file). `build/tokensPlugin.ts` turns it into
CSS custom properties at build time (`import "virtual:aqrt-tokens.css"` in `main.tsx`):

- colours `--color-bg`, `--color-surface`, `--color-surface-alt`, `--color-text`, `--color-text-muted`,
  `--color-text-faint`, `--color-teal`, `--color-blue`, `--color-amber`, `--color-red`, `--color-green`,
  `--color-violet`, `--color-slate`, `--color-border(-strong)`, `--color-grid`, `--color-axis`,
  `--color-focus`, `--color-on-accent`; regimes `--regime-0` ... `--regime-7`; provenance
  `--prov-observed`, `--prov-forecast`, `--prov-out-of-sample`, ...
- type `--fs-xs` (12) `--fs-sm` (14) `--fs-base` (16) `--fs-md` (18) `--fs-lg` (21) `--fs-xl` (24)
  `--fs-2xl` (36) `--fs-3xl` (48) in rem; `--lh-tight|snug|body`; `--fw-regular|medium|semibold`;
  `--font-sans` (Fira Sans), `--font-mono` (Fira Code: formulas and hashes only)
- spacing `--space-0` ... `--space-9` (0 4 8 12 16 24 32 48 64 96 px)
- radii `--radius-sm` (controls), `--radius-md` (panels), `--radius-lg` (KPI cards only), `--radius-pill`
- motion `--ease`, `--dur-fast|base|view|slow|stagger`, `--tilt-max`

In TypeScript use `tokens`, `color` (hex, only for canvas/WebGL), `cssColor()`, `provenance`,
`regimeColors`/`regimeCssColor()`, `motionTokens`, `chartTokens` from `src/tokens`. Never write a
hex value in a component or stylesheet. Only `text`, `text_muted`, `text_faint`, `teal`, `blue`,
`amber`, `red` and `green` may colour text; violet and slate are for marks only.

## Honesty rules in the UI

- Show the API's numbers; round only for display (`lib/format.ts`). Display strings from the
  backend (`Card.value`, `Fact.value`, messages) are rendered unchanged.
- Never hide a negative result, a warning or a disclaimer. `WarningGroups` lists every item.
- Every value gets a provenance mark: Observed, Forecast, Tested on unseen data (out-of-sample;
  the tooltip names the term), Simulated, Model probability, Retrospective or Caveat. On synthetic runs, observed data are simulated: pass
  `provenance="simulated"` (or `provenanceLabel="Simulated"`).
- Gains and losses need a sign AND an icon (`MetricTable` does it for `signed` columns; `KpiCard`
  and `FactList` add a `ToneIcon` from the tone and the value's sign). Never colour alone.
- Missing values show as "n/a" (and "not available" to screen readers), never as 0.
- Money is in the listing's own currency (`Money`, `formatMoney`, `MetricTable currency`): never "$"
  for a non-USD listing, pence as quoted ("122.70p"), synthetic runs in "simulated price units".
- The analysis tier is never silent: a short-history result says "less reliable: fewer test
  points"; a basic analysis has no model and says so; simple estimates are "simple estimates
  (EWMA)", never forecasts from a tested model.

## Writing a view

A view is `src/views/<id>/index.tsx` with a default export receiving `ViewProps`
(`shell/viewTypes.ts`): `{ runId, header, meta, display, params, navigate, viewId }`. The shell
already shows the disclaimers, the synthetic banner and the status strip, and it handles the
loading and error states of the run header, view transitions and error boundaries.

```tsx
import type { ViewProps } from "../../shell/viewTypes";
import { useView } from "../../api/hooks";
import { Chart, ErrorPanel, KpiGrid, MetricTable, Section, WarningGroups } from "../../components";
import { ViewSkeleton } from "../../shell/StateViews";

export default function OverviewView({ runId, header }: ViewProps) {
  const view = useView(runId, "overview");               // Resource<OverviewView>
  if (view.status === "error") return <ErrorPanel error={view.error} title="The overview could not be loaded" onRetry={view.reload} />;
  if (!view.data) return <ViewSkeleton label="Loading the overview" />;
  const v = view.data;
  const observed = header.is_synthetic ? "simulated" : "observed";
  return (
    <div className="view">
      <KpiGrid items={v.cards.slice(0, 3)} entranceKey={runId} label="Observed history (end-of-day)" />
      <KpiGrid items={v.cards.slice(3)} entranceKey={runId} indexOffset={3} label="Model outputs" />
      <Section title="Price history" provenance={observed} subtitle="Split- and dividend-adjusted close, end-of-day">
        <Chart runId={runId} chart={v.charts.price} showHeader={false} />
      </Section>
      <Section title="Warnings and caveats" provenance="warning">
        <WarningGroups groups={v.warning_groups} />
      </Section>
    </div>
  );
}
```

Heading levels: the app name is the only `h1`; `Section` titles are `h2` (`level={3}` for
sub-sections); `Chart`, `MetricTable` (`showTitle`) and `KpiGrid` labels default to `h3`.

### Simple and Detailed modes (every view must follow this)

A global switch in the header chooses the reading level. It is stored per browser
(`localStorage["aqrt.viewMode.v1"]`) and is **Simple** for first-time visitors.

- **Simple**: the view's plain summary, its key charts and its key numbers.
- **Detailed**: everything the view showed before Simple mode existed. Nothing is ever deleted,
  and negative results, warnings and disclaimers are never Detailed-only.

Wrap research evidence (development period, per-fold tables, refit schedules, tuning, protocol
details, full metric tables, label rules, transition counts, manifest ...) in `<Detail>`:

```tsx
import { Detail, ShowEvidenceButton, useViewMode } from "../../components";

<Detail label="Per-fold results" id="fc-folds">        {/* id optional: the scroll target */}
  <Section id="fc-folds-section" title="Per-fold results">...</Section>
</Detail>

<Detail>{/* Detailed only, nothing at all in Simple */}</Detail>
<Detail label="Refit schedule" summary="The model was refitted every 21 trading days." >...</Detail>

const { simple, detailed, mode, setMode, showEvidence } = useViewMode();
<ShowEvidenceButton label="Development period" targetId="fc-development" />  {/* Simple only */}
```

| API | Behaviour |
| --- | --- |
| `<Detail label? id? summary? className?>` | Detailed: renders the children (inside `<div id class="detail-block">` when `label`, `id` or `summary` is given; that div is the scroll target, with scroll margin for the sticky nav). Simple: renders `summary` (a short plain line) and, when `label` is given, the button "Show full evidence: {label}", which switches to Detailed, scrolls to the block and focuses its first heading. Without `label` and `summary`: nothing. |
| `<ShowEvidenceButton label? targetId? children?>` | The same button on its own; renders nothing in Detailed mode. Its text ends "(Detailed view)", and it carries `data-evidence-key` so focus can return to it. Always pass `targetId` when the button unmounts on the switch (otherwise the section around it is used). |
| `<SimpleOnly>` | Children in Simple mode only (a plain restatement shown in full elsewhere in Detailed mode). |
| `useViewMode()` | `{ mode: "simple" | "detailed", simple, detailed, setMode(mode), showEvidence(targetId?, returnKey?) }`. Works outside the providers too. `showEvidence` from Simple mode raises the evidence notice (`shell/EvidenceModeNotice.tsx`): a polite announcement and a sticky "Showing the Detailed view on every page. [Back to the simple view]", which switches back and refocuses the control whose `data-evidence-key` is `returnKey`. `setMode` (an explicit choice on the switch) closes the notice. |
| `<ViewModeSwitch label? size?>` | The segmented switch (the shell shows it in the header; do not add a second one). |
| `useAppState().viewMode` / `.setViewMode` | The same value, for code that already reads the app state. |

Rules: keep a view's headline numbers, key chart and every caveat visible in both modes; use one
`<Detail label>` per block of evidence rather than per table; labels are plain words ("Per-fold
results", "Model settings and protocol"); never animate the switch (content just appears).

### Plain words and units

Plain words first, the technical term second, e.g. "forecast error score (QLIKE)", "final test
period (holdout)", "tested on data the model had not seen (out-of-sample)". Volatility is "% a
year"; horizons are "trading days" (one market session each; `TRADING_DAYS_NOTE` in
`lib/presets.ts` explains it once); horizon names come from `presetLabel(h)`. No buy / sell / hold,
"you should", price targets or direction: the model forecasts the size of moves, not their
direction.

### Data hooks (`api/hooks.ts`)

| Hook | Returns |
| --- | --- |
| `useMeta()` | `Resource<Meta>` |
| `useRunsIndex()` / `invalidateRunsIndex()` | `Resource<RunsIndex>` |
| `useRunHeader(runId)` | `Resource<RunHeader>` |
| `useView(runId, view, params?)` | `Resource<OverviewView | ForecastsView | ...>` typed by `view`; e.g. `useView(runId, "forecasts", { horizon: 5 })` |
| `useTradeLog(runId, strategy)` | `Resource<TradeLog>` |
| `useScene(runId, "volatility_landscape" | "regime_space")` | `Resource<VolatilityLandscapeScene | RegimeSpaceScene>` |
| `useChartFigure(url)` | Plotly figure JSON (Chart uses it) |
| `useJob(jobId)` | `{ job, transport, error, lost }` (SSE, polling fallback, stall watchdog) |
| `useGlance(runId, horizon?)` | `Resource<GlanceView>`: GET /api/runs/{id}/glance[?horizon=]; omit `horizon` for the run's selected horizon (a horizon the run did not compute answers 400) |
| `useTickerSearch(text, builtin, options?)` | Ticker suggestions: built-in at once, GET /api/tickers/search after 250 ms (see "Any stock or ETF" below) |
| `useTickerValidation(symbol, enabled)` | GET /api/tickers/validate after 450 ms: `{ status, result, symbol }` |
| `useAppState()`, `useDisplaySettings()` | App context (`state/AppState.tsx`), including `openRun(runId)` and `viewMode` |
| `useViewMode()` | Simple / Detailed (see above) |

Watchlist / compare (`api/watchlist.ts`):

| API | Returns |
| --- | --- |
| `submitWatchlist(request)` | `Promise<{ httpStatus, body: WatchlistResponse }>` for 202 `queued` (`batch_id`), 409 `busy` (`batch_id` or `job_id`), 422 `invalid` (`errors`; nothing ran); throws `ApiRequestError` otherwise (show it with `toMessage`) |
| `watchlistRequest(tickers, settings, horizon?)` | A `WatchlistRequest` from the research form's settings (`CompareViewProps.settings`); the server replaces the ticker per row |
| `useWatchlistBatch(batchId)` | `{ batch, transport, error, lost, running }`: SSE on `/api/watchlist/{id}/events`, polling fallback, 404 = lost. When the batch ends the runs index, notes lists and watchlist index refresh |
| `useWatchlistIndex()` / `invalidateWatchlistIndex()` | `Resource<WatchlistIndex>` (`{ active, recent }`) |

Pure helpers in `lib/watchlist.ts`: `parseTickerList(text)` (split on commas, spaces, semicolons;
upper-case; de-duplicate; never substitutes), `mergeTickers(list, added, max = 10)`,
`MAX_WATCHLIST`, `VOL_LEVEL_LABELS`, `EVIDENCE_LABELS`, `sortWatchlistRows(rows, key, dir)`
(missing values and "not available" always last), `isBatchTerminal`, `batchCounts`.

### The compare view (`#/compare`)

It works without an active run, so the shell renders it with `CompareViewProps`
(`shell/viewTypes.ts`): `{ meta, settings, activeRunId, header, display, params, navigate,
openRun(runId), busy }`. `openRun` activates the run (GET /api/runs/{id}, which also makes it the
server's active run) and navigates to Overview. `busy` is true while a single-ticker analysis runs
or is being submitted. The run's synthetic banner and status strip are not shown on this route
(they describe the active run); every row must carry its own provenance and synthetic label.

`Resource<T>` is `{ status: "idle" | "loading" | "success" | "error", data, error, loading, reload }`.
Responses are cached per URL for the page lifetime (run data never changes for a run id).

### Components (`components/index.ts`)

| Component | Key props |
| --- | --- |
| `Section` | `title`, `level?: 2 | 3`, `provenance?`, `provenanceLabel?`, `subtitle?`, `actions?`, `id?`, `reveal?` (header scroll reveal, default on) |
| `KpiCard` | `label`, `value` (display string), `sub?`, `help?`, `provenance?`, `provenanceLabel?`, `tone?`, `index?`, `entranceKey?`, `wrapValue?`, `headingLevel?`, `footer?`; `kpiFromCard(card)` |
| `KpiGrid` | `items: (Card | KpiCardProps)[]`, `entranceKey?` (pass the run id), `label?`, `labelLevel?`, `minCardWidth?` (220), `indexOffset?` |
| `MetricTable` | `table: Table`, `caption?`, `showTitle?`, `sortable?`, `maxHeight?` (sticky header + vertical scroll), `rowHeader?`, `highlightRow?(row, i)`, `dense?`, `provenanceLabel?`, `synthetic?`, `currency?` (listing currency of `currency` columns), `emptyText?` |
| `FactList` | `facts: Fact[]`, `layout?: "grid" | "rows"`, `minColumn?`, `label?` |
| `Chart` | `runId`, `chart: ChartRef`, `params?` (extra query, e.g. `{ metric }`), `display?`, `height?`, `headingLevel?`, `showHeader?`, `provenanceLabel?`, `actions?`, `note?`, `keepFigureTitle?` |
| `SceneHeroSlot` | `scene`, `runId`, `title`, `alt`, `flat` (the flat twin with exact numbers), `provenance?`, `caption?`, `flatTitle?`, `height?`, `headingLevel?` |
| `Callout` | `kind?`, `title?`, `children?` or `message?: Message`, `extra?`, `details?` |
| `TierCallout` / `TierBadge` | `info`, `ticker`, `requestedStart?`, `headingLevel?`, `variant?`, `showFull?` / `tier`, `label?`, `explanation?`, `size?` (see "Any stock or ETF") |
| `Money` | `value`, `currency`, `digits?`, `signed?`, `synthetic?`, `explain?` |
| `TickerSearchInput` | `id`, `value`, `onChange`, `onPick`, `builtin`, `onEnter?`, ... (see "Any stock or ETF") |
| `VerdictCallout` | `verdict: ComparisonVerdict` ("worse" is as prominent as "better") |
| `MessageList` | `messages`, `onDismiss?` |
| `WarningGroups` | `groups: WarningGroup[]`, `defaultOpen?` (default `["Model performance"]`) |
| `Disclosure` | `summary`, `children`, `defaultOpen?`, `count?`, `leading?`, `variant?: "panel" | "inline"` |
| `GlossaryTerm` / `HelpTip` | `term`, `children?`, `definition?` / `text`, `label` |
| `ProvenanceMark` / `ProvenanceLegend` | `kind`, `label?`, `glyphOnly?`, `size?`, `interactive?` / `kinds?` |
| `SegmentedControl` / `Switch` | `label`, `value`, `options`, `onChange`, `size?` / `label`, `checked`, `onChange` |
| `Markdown` | `source`, `inline?`, `headingOffset?` (safe subset; never raw HTML) |
| `Detail` / `ShowEvidenceButton` / `SimpleOnly` / `ViewModeSwitch` | Simple / Detailed (see above) |
| `ErrorPanel`, `Skeleton`, `ExportLink`, `Icon`, `ToneIcon`, `DirectionIcon`, `Tooltip`, `ErrorBoundary` | see the files |

### Charts

`<Chart runId chart={ref} />` requests `GET /api/runs/{runId}/charts/{ref.id}` with `ref.params`
plus the display settings listed in `ref.display` (`window`, `log`, `baselines` as
`window=All&log=false&baselines=true`) plus `params`. plotly.js loads once, lazily, in its own
chunk. The component reserves `ref.height ?? 380` px while loading, renders the title, subtitle
and provenance in HTML, names the native `figure` with `ref.alt` so toolbar controls stay accessible, removes Plotly transitions
and follows container resizes. A figure title identical to `ref.title` is blanked in the plot to
avoid showing it twice (the title band is removed only if no annotation sits on it). Charts never
animate. Views show the retrospective regime chart only when `display.retrospective` is on.

### Motion

- Easing `cubic-bezier(0.22, 1, 0.36, 1)` only; animate `transform` and `opacity` only.
- `Reveal` is for section headers only (`Section` uses it). Never wrap numbers, tables or charts.
- `KpiCard` tilts (<= 4 deg, fine pointers only) and enters once per `entranceKey` with a 60 ms
  stagger. Views switch with a 320 ms depth crossfade (`ViewTransition`, in the shell).
- `useReducedMotion()` true means no animation at all: components render their end state and a
  global CSS rule removes transitions and animations.
- `useParallax(factor)` returns a MotionValue for decorative layers only.

### 3D scenes

`three/index.ts` exports `<SceneHero scene runId height />`. It lazy-loads `three/SceneHeroImpl.tsx`
(default export, props `SceneImplProps`: `{ scene, runId, active, reducedMotion, height }`) only
near the viewport, passes `active = false` when off-screen or the tab is hidden (stop the frame
loop then), and `reducedMotion` (static camera). No drei `Environment`, `Stage`, `Text`,
`Text3D` or remote `useGLTF`: they fetch from the internet. Labels are HTML (drei `Html` or
plain DOM). Colours come from `tokens.color` / `regimeColors`. Always pair a scene with its flat
twin via `SceneHeroSlot`.

## Any stock or ETF: tiers, currencies and symbol search

Any stock or ETF Yahoo Finance lists can be analysed. How deep the analysis goes depends on its
history (`RunHeader.tier: AnalysisTierInfo`): a **full**, **short-history** or **basic**
analysis. Prices come in the listing's own currency (`StatusStrip.currency`, `GlanceView.currency`,
`WatchlistRow.currency`: the provider's code, unchanged). The shell already shows the tier (status
strip badge), disables the views a tier has no content for, and explains a direct link to one;
views place the callout, format money, and word their summaries by tier.

### What views must use

| API | Use it for |
| --- | --- |
| `<TierCallout info={header.tier} ticker={header.status.ticker} requestedStart={header.inputs.start} headingLevel? variant? showFull? id? />` (components) | The tier callout: title ("Less reliable: fewer test points" / "No machine-learning model"), the server's explanation unchanged, "Included" / "Not included" lists and the next-tier hint ("About 18 more months of trading history would allow ..." or, when the history starts at the chosen start date, "An earlier start date (under More settings) would allow ..."). Renders nothing for a full analysis unless `showFull`. `variant="compact"` puts the lists in a closed disclosure (use it outside Overview). Overview places it at the top for short / basic. |
| `<TierBadge tier label? explanation? size? />` (components) | Tier as icon (3 / 2 / 1 filled bars) + label, never colour alone. `explanation` (a string, or `true` for the built-in one-liner) makes it a button with a tooltip. Use it in compare rows (`row.tier`) and anywhere results are summarised. |
| `<Money value currency digits? price? signed? synthetic? explain? />` (components) | One money amount in its listing currency: `$1,234.50`, `¥1,235`, `122.70p`. `price` for a quoted price (a last close): at least two decimals, `¥2,845.50`, never rounded to whole yen. Pence and other minor units, unknown codes and synthetic runs explain their unit (default: tooltip "British pence (1/100 of a pound)"; `explain="inline"` writes it after the amount; `"none"` when you say it nearby). `null` value: "n/a" (read as "not available"). Pair `signed` with a direction icon. |
| `MetricTable currency={header.status.currency}` (+ `synthetic`) | `kind: "currency"` columns in the listing currency (default decimals: the column's `digits`, else 0). The unit is named under the table when it needs words. Omit `currency` for the former US-dollar formatting. Backtest money is in the listing currency (units of the initial capital). |
| `formatMoney(value, currency, { digits?, signed?, synthetic? })` (lib/money.ts) | The same as a string, for sentences and charts' HTML text. ISO codes via `Intl.NumberFormat` (en-US, unambiguous symbols: `CA$`, `A$`), the currency's own decimals (JPY 0, USD 2, KWD 3); minor units as quoted (`GBp` / `GBX` -> `122.70p`, `ZAc` -> `12,345.00c`, `ILA` -> `1,234.00 ag.`); an unknown code after the number (`1,234.50 XYZ`); synthetic or missing currency: a plain number. Never "$" for a non-USD listing. |
| `formatPrice(value, currency, { digits?, signed?, synthetic? })` (lib/money.ts) | A quoted price (last close, trade price): `formatMoney` with at least two decimals (more when the currency has more, KWD 3), so a Tokyo close quoted with a 0.5-yen tick reads `¥2,845.50` (`formatMoney` gives `¥2,846`). Use it for every displayed close (Compare rows, the glance, the sizing calculator, the Overview's latest-close card); moves, account sizes and costs stay on `formatMoney`. |
| `currencyLabel(code, { synthetic? })`, `currencyInfo(code, synthetic?)` | Unit words: "US Dollar (USD)", "British pence (1/100 of a pound)", "simulated price units" (synthetic), "price units (currency not reported by the data provider)". `currencyInfo` also gives `kind` ("iso" / "minor" / "unknown" / "synthetic" / "none"), `iso`, `divisor`, `digits`, `short`, `needsExplanation`. |
| `toMajorUnits(value, code)` | Explicit conversion for calculations in the major currency (the sizing calculator): GBp -> GBP / 100, ZAc -> ZAR / 100, ILA -> ILS / 100, with `note` ("Prices are quoted in British pence ...; amounts here are converted to pounds (GBP): 100 pence = 1 pound.") to show next to the result. Other codes come back unchanged (`converted: false`). |
| `isMinorUnitCurrency(code)`, `isIsoCurrency(code)`, `moneyDigits(code)`, `SIMULATED_UNITS` | Helpers. |
| `tierOf(header)`, `tierLabel(tier, serverLabel?)`, `TIER_LABELS`, `TIER_DESCRIPTIONS`, `SHORT_TIER_CAVEAT`, `BASIC_TIER_CAVEAT` (lib/tier.ts) | Tier and wording. `tierOf` is "full" for older servers. |
| `isRunViewAvailable(header, view)`, `availableRunViews(header)`, `unavailableViewReason(header.tier, ticker)` | View availability (from `available_views`; Overview always; older servers: every view) and its plain reason ("Not available in a basic analysis: needs about 2.2 years of history; DEMO.L has 187 sessions (trading days)."). A short-history analysis gets `SHORT_TIER_UNAVAILABLE` with no requirement number (each part has its own limit: the regime model's rows, the holdout size, the forecast count); `shell/UnavailableView` fetches the view once and shows the server's own 404 reason instead. |
| `tierContents(info, ticker)`, `nextTierHint(info, ticker, requestedStart?)`, `historyText(sessions)`, `sessionsText(sessions)` | The callout's pieces, for a summary line of your own ("about 2.2 years", "764 sessions (trading days)"). |
| `<TickerSearchInput id value onChange onPick builtin ... />` (components) | The ticker search combobox for any other ticker input (Compare). See below. |
| `useTickerSearch(text, builtin, { enabled?, debounceMs?, limit?, emptyShowsAll? })` (api/hooks.ts) | The suggestions alone, for a custom UI: `{ query, suggestions: TickerSuggestion[], status: "idle" \| "searching" \| "done" \| "unavailable", source, note }`. |
| `searchTickers(q, { limit?, signal? })`, `urls.tickerSearch(q, limit?)` (api/client.ts) | GET /api/tickers/search. |
| `typeLabel(type)`, `instrumentTypeLabel(providerType)`, `suggestionSummary(s)`, `suggestionAccessibleName(s)`, `SEARCH_OFFLINE_NOTE`, `SEARCH_NO_MATCH` (lib/tickerSearch.ts) | "Stock" / "ETF" words, "EQUITY" -> "Stock", "Vodafone Group Plc · Stock · LSE". |

### Tier-aware views (shared pieces)

| API | Use it for |
| --- | --- |
| `ViewSummary` `callout` slot (views/common/Summary.tsx) | The "In short" block shows the tier callout first, under its heading, in both reading modes. Pass `callout={<ViewTierCallout header={header} />}`. |
| `ViewTierCallout({ header, id? })` (views/common/tier.tsx) | The compact `TierCallout` for a view's "In short" block (heading level 3); nothing for a full analysis. |
| `NotAvailablePanel({ header, what, reason, extra?, headingLevel? })` (views/common/tier.tsx) | A view, or part of one, this analysis does not include: "{what}: not included in this analysis", the API's plain reason and the tier callout. Calm (no alert role, no retry): nothing failed. |
| `ViewError({ error, header, title, what, onRetry?, headingLevel? })` (views/common/tier.tsx) | Use instead of `ErrorPanel` for a view or part request: a 404 of kind "info" (not available in this analysis) becomes a `NotAvailablePanel` with the server's reason; anything else stays an `ErrorPanel` with "Try again". |
| `notAvailableMessage(error)`, `isTierCaveat(text)`, `splitTierCaveats(items)`, `isNoModelLabel(label)`, `runKindText(tier, horizon, model)`, `missingExports(tier, names, notIncluded)` (views/common/tierText.ts) | Pure helpers: read a "not available" answer; recognise the server's tier caveat in a caveat list (shown as the tier caveat, not as e.g. the development / holdout flip); word what a run computed ("computed simple volatility estimates ... No model was tested"); name the export groups a tier lacks and why. |
| `parseManifest(text)`, `notIncludedOf(manifest)`, `notIncludedFacts(notIncluded)`, `tierFacts(manifest, header)` (views/notes/manifestFacts.ts) | The manifest's tier and listing facts for Notes & downloads (tier, sessions, effective settings, what is not included and why, currency / exchange as recorded), with the run header as the fallback for older manifests. |

### What the shell does (nothing to add in views)

- **Status strip**: the "Analysis" field (tier badge with the server's explanation in its tooltip,
  and "764 sessions (trading days) since 2023-09-14"), the listing under the ticker ("Stock ·
  NasdaqGS · prices in USD", "Stock · LSE · prices in British pence (1/100 of a pound)", or
  "prices in simulated price units" on synthetic runs), and "No model" instead of a training
  cutoff in a basic analysis. Visible in Simple mode.
- **Navigation** follows `RunHeader.available_views`: a view the run has no content for stays in
  the nav, disabled (`aria-disabled`, no href, an "unavailable" icon and a hidden "(not available
  for this analysis)"), focusable, with the reason in its tooltip. Compare is always enabled.
- **Direct links** to such a view (`#/forecasts` on a basic analysis) render `shell/UnavailableView`
  (the view's name, the reason, a compact `TierCallout`, links to Overview, Notes & downloads and
  Compare) instead of the view: never an error. For a short-history analysis it asks the view's
  endpoint once and shows the server's own reason from the 404 answer ("Market regimes are not
  included: ..."). Views are therefore only rendered when available,
  but a view that is available can still lack a part (e.g. a short analysis without importance):
  explain it with the payload's own reason.

### Ticker search input

`TickerSearchInput` is an ARIA 1.2 combobox: built-in matches (`Meta.options.tickers`) at once,
then GET /api/tickers/search 250 ms after the last keystroke (a newer query aborts the older
request; answers are cached 10 minutes per query). Online rows are appended below the built-in
ones, and a built-in row only gains its type and exchange, so nothing moves under the pointer.
Each row: symbol, name, a "Stock" / "ETF" tag (text) and the exchange. A footer line under the
rows (always present while open, so the popup does not jump) says "Searching stocks and ETFs
online…", shows the server's note (e.g. "Online search is unavailable right now; showing the
built-in list. You can still type any symbol.") or names the source. The number of suggestions is
announced politely 300 ms after the list changes, built-in matches included, without waiting for
the online answer ("3 suggestions. Searching online for more."). Keys: Down opens / moves, Up
moves, Enter picks the highlighted row; with no row highlighted, Enter calls `onEnter` when the
typed text is one of the listed symbols (or the list is closed or empty), and otherwise (a name
being searched, such as "toyota") only highlights the first match and announces "No listed symbol
TOYOTA. First match highlighted: ... Press Return to pick it, or Escape to keep what you typed.":
a second Enter picks it, Escape then Enter uses the text as typed. While nothing is listed yet
because the online answer is on its way, Enter waits for it the same way ("Still searching stocks
and ETFs for ..."). Escape closes the list (only the
list: a surrounding dialog stays open), Tab leaves. What was typed is never rewritten: `onPick`
hands you the provider's symbol and you decide what to do with it. `shell/TickerCombobox` shows
"Searching by name or symbol: pick a match, or press Escape and then Return to use "TOYOTA" as a
symbol." under the field (the copy says "Return", never "Enter": the language guard rejects it) while the list is open (not a live region then: the list announces its
own count), and the symbol check only once the list has closed.

| Prop | Meaning |
| --- | --- |
| `id`, `value`, `onChange(text)` | The input (controlled). |
| `onPick(suggestion: TickerSuggestion)` | A row was chosen (`{ symbol, name, type, exchange, currency, builtin }`). |
| `builtin` | `meta.options.tickers`. |
| `onEnter?()` | Enter with no highlighted row and the typed text one of the listed symbols, or the list closed or empty (quick start: run; Compare: add the typed symbol as a chip). Text that is not a listed symbol gets the first match highlighted first. |
| `onKeyDown?(event)` | Runs first; `event.preventDefault()` skips the built-in handling (e.g. Backspace on an empty chip input). |
| `onPaste?`, `onBlur?`, `onOpenChange?(open)` | Passed through / notified. |
| `query?` | Search text when it differs from `value` (e.g. the unfinished chip). |
| `decorations?` (true) | Search icon and show-list button; turn off inside a chip box. |
| `popupAnchor?` ("self") | `"container"`: the list opens under the nearest positioned ancestor (give the chip box `position: relative`), full width of that box. |
| `inputClassName?`, `className?`, `ariaLabel?`, `ariaDescribedBy?`, `ariaInvalid?`, `placeholder?`, `disabled?`, `size?` ("md" / "lg") | Presentation and accessibility. |
| `chosen?` | Symbols already in the list (marked "Added"). |
| `emptyShowsAll?` (true), `limit?` (10), `listLabel?`, `inputRef?`, `currentSymbol?` | Details. |

Compare example (chips + search in one box; this is what `views/compare/TickerListInput.tsx`
does). The reducer is `tickerDraftReducer` in `views/compare/compareModel.ts`. `input` with
`keepSpaces: true` splits on commas and semicolons only while typing, so a name with spaces
("toyota motor") can be searched; `pick` adds the provider's symbol exactly and clears the typed
search text; `blur` commits what is typed except text that looks like a name (inner spaces, no
comma: kept in the field with a notice, never the chips TOYOTA and MOTOR); `commit` (Return with
the list closed) splits on spaces too. A submission uses `draftTickers(draft)` and passes
`pendingName(draft)` to `compareBlockReason`, which then asks for a pick instead of starting.

```tsx
<div className="cmp-tickers__box" style={{ position: "relative" }}>
  {/* chips ... */}
  <TickerSearchInput
    id={id}
    value={draft.text}
    onChange={(text) => dispatch({ type: "input", text, keepSpaces: true })}
    onPick={(s) => dispatch({ type: "pick", symbol: s.symbol })}
    onEnter={() => dispatch({ type: "commit" })}
    onKeyDown={(e) => { if (e.key === "Backspace" && draft.text === "" && count > 0) { e.preventDefault(); dispatch({ type: "removeLast" }); } }}
    onPaste={(e) => { const text = e.clipboardData.getData("text"); if (text) { e.preventDefault(); dispatch({ type: "paste", text }); } }}
    onBlur={() => { if (draft.text.trim() !== "") dispatch({ type: "blur" }); }}
    builtin={meta.options.tickers}
    chosen={draft.tickers}
    decorations={false}
    popupAnchor="container"
    inputClassName="cmp-tickers__input"
    ariaDescribedBy={hintId}
  />
</div>
```

## Quick start, research setup and progress

- Without an active run, `#/overview` shows the quick start (`shell/QuickStart.tsx`): a big
  search for any stock or ETF by name or symbol (`TickerCombobox size="lg"`, same validation), the presets "Next 5 trading
  days" / "Next 20 trading days (about a month)" (horizon 5 / 20, `lib/presets.ts`), example
  chips, "Analyse", "Try the offline demo (synthetic data)" (switches the draft to synthetic
  and runs) and a link to Compare.
- The rail starts with the same quick block (`QuickFields variant="rail"`); every other control
  is under "More settings" (data source, benchmark, dates, model, backtest target and costs,
  Advanced settings, Refresh data, Retrain models, captions). Both blocks submit through
  `useResearchActions().run(action, { overrides?, scope })`: a blocked run opens the disclosure
  holding the faulty field and focuses the error summary of the block that was used.
- The progress panel maps the pipeline's messages to seven plain steps
  (`lib/progressSteps.ts`): Downloading prices (Generating simulated prices on synthetic runs),
  Building features, Training forecasts, Finding market regimes, Measuring what the model relies
  on, Simulating the backtest, Saving results; with the ticker and the percentage, and the
  current step in a polite live region.

## Accessibility checklist

Visible focus (2 px `--color-focus`, offset 2 px) on every control; tabular figures everywhere;
sentence case; no information by colour alone; semantic landmarks (skip link, `main`, `nav` with
`aria-current`); tooltips open on hover and focus and close with Esc; the phone sheet is a modal
`<dialog>` (focus stays inside, Esc closes, focus returns); tables scroll inside their own region
at 360 px, so the page never scrolls sideways.

## Backend assumptions (documented where the contract is silent)

- SSE events on `/api/jobs/{id}/events` carry a `Job` JSON body (named events such as `job`,
  `progress` or unnamed `message` events are all accepted; `{job: Job}` wrappers too).
- `Table.notes` keys: `"<row index>:<column key>"` is preferred; `"<row index>.<key>"`, a row
  label prefix, or a bare column key (header note) also work. Unmatched notes are still listed.
- A 404 from `GET /api/jobs/{id}` means the job is gone (server restart): the form unlocks.
