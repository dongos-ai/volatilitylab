/**
 * Component gallery for visual QA: #/gallery (not linked from the app). Every shared component
 * with fixture data, plus the token swatches and type scale. Works without a run; the chart
 * examples use a local fixture figure and a deliberately failing request. The ticker search asks
 * the real server (GET /api/tickers/search); without one it shows the offline note.
 */
import { useState } from "react";
import {
  Callout,
  Chart,
  Disclosure,
  ErrorPanel,
  ExportLink,
  FactList,
  GlossaryTerm,
  HelpTip,
  KpiGrid,
  Markdown,
  MessageList,
  MetricTable,
  Money,
  ProvenanceLegend,
  ProvenanceMark,
  SceneHeroSlot,
  Section,
  SegmentedControl,
  Skeleton,
  Switch,
  TickerSearchInput,
  TierBadge,
  TierCallout,
  VerdictCallout,
  WarningGroups,
} from "../components";
import { PROVENANCE_ORDER, tokens } from "../tokens";
import { StatusStrip, SyntheticBanner } from "../shell/Chrome";
import { ProgressPanel } from "../shell/StateViews";
import { TickerCombobox } from "../shell/TickerCombobox";
import { UnavailableView } from "../shell/UnavailableView";
import { ViewNav } from "../shell/ViewNav";
import { suggestionSummary, type TickerSuggestion } from "../lib/tickerSearch";
import * as fx from "./fixtures";
import { PayloadSummary } from "./PayloadSummary";

const COLOR_NAMES = Object.keys(tokens.color) as (keyof typeof tokens.color)[];

export default function Gallery() {
  const [horizon, setHorizon] = useState<5 | 20>(20);
  const [segment, setSegment] = useState("development");
  const [log, setLog] = useState(false);
  const [entranceKey, setEntranceKey] = useState("gallery-1");
  const [searchText, setSearchText] = useState("");
  const [picked, setPicked] = useState<TickerSuggestion | null>(null);
  const [comboValue, setComboValue] = useState("SPY");

  return (
    <div className="gallery">
      <header className="gallery__head">
        <h1 className="app-header__name">Component gallery</h1>
        <p className="app-header__purpose">{fx.FIXTURE_NOTICE}</p>
        <p>
          <a href="#/overview">Back to VolatilityLab</a>
        </p>
      </header>

      <Section title="Colour tokens" subtitle="design/tokens.json, as CSS custom properties">
        <ul className="gallery__swatches">
          {COLOR_NAMES.map((name) => (
            <li key={name}>
              <span className="gallery__swatch" style={{ background: `var(--color-${name.replace(/_/g, "-")})` }} aria-hidden="true" />
              <code className="md-code">--color-{name.replace(/_/g, "-")}</code>
              <span className="muted">{tokens.color[name]}</span>
            </li>
          ))}
          {tokens.regime.map((hex, i) => (
            <li key={`regime-${i}`}>
              <span className="gallery__swatch" style={{ background: `var(--regime-${i})` }} aria-hidden="true" />
              <code className="md-code">--regime-{i}</code>
              <span className="muted">{hex}</span>
            </li>
          ))}
        </ul>
      </Section>

      <Section title="Type scale" subtitle="Fira Sans with tabular, lining figures; Fira Code for formulas and hashes">
        <div className="gallery__type">
          {(Object.keys(tokens.type_scale_px) as (keyof typeof tokens.type_scale_px)[]).map((k) => (
            <p key={k} style={{ fontSize: `var(--fs-${k})`, lineHeight: "var(--lh-snug)" }}>
              {k} {tokens.type_scale_px[k]} px: Realised volatility 15.8 % on 2026-09-29, 1,234,567.89
            </p>
          ))}
          <p>
            <code className="md-code">sigma_(t,h) = sqrt((252/h) * sum r²)</code>
          </p>
        </div>
      </Section>

      <Section title="Provenance marks" subtitle="Glyph + label + colour, never colour alone">
        <p className="gallery__row">
          {PROVENANCE_ORDER.map((k) => (
            <ProvenanceMark key={k} kind={k} interactive />
          ))}
        </p>
        <p className="gallery__row">
          {PROVENANCE_ORDER.map((k) => (
            <ProvenanceMark key={k} kind={k} size="md" />
          ))}
        </p>
        <ProvenanceLegend />
      </Section>

      <Section title="Synthetic banner and status strip" provenance="simulated">
        <SyntheticBanner header={fx.runHeader} />
        <StatusStrip header={fx.runHeader} />
      </Section>

      <Section title="Analysis tiers" subtitle="Badge (icon + label, tooltip), status strip, callout, nav and the panel of a view the tier lacks">
        <p className="gallery__row">
          <TierBadge tier="full" />
          <TierBadge tier="short" />
          <TierBadge tier="basic" />
          <TierBadge tier="short" explanation={fx.shortTier.explanation} />
          <TierBadge tier="basic" explanation size="md" />
        </p>
        <StatusStrip header={fx.shortRunHeader} />
        <StatusStrip header={fx.basicRunHeader} />
        <TierCallout info={fx.shortTier} ticker="SHRT" requestedStart="2016-01-01" headingLevel={3} />
        <TierCallout info={fx.basicTier} ticker="DEMO.L" requestedStart="2016-01-01" headingLevel={3} variant="compact" />
        <TierCallout info={{ ...fx.basicTier, first_session: "2016-01-04" }} ticker="SPY" requestedStart="2016-01-01" headingLevel={3} variant="compact" />
        <TierCallout info={fx.runHeader.tier} ticker="SPY" headingLevel={3} showFull />
        <div style={{ overflow: "hidden" }}>
          <ViewNav current="overview" synthetic={false} hasRun header={fx.basicRunHeader} />
          <ViewNav current="regimes" synthetic={false} hasRun header={fx.shortRunHeader} />
        </div>
        <UnavailableView viewId="forecasts" header={fx.basicRunHeader} />
      </Section>

      <Section title="Money in the listing currency" subtitle="lib/money.ts: Intl for ISO codes, pence as quoted, unknown codes after the number">
        <ul className="gallery__money">
          <li>
            USD: <Money value={1234.5} currency="USD" />
          </li>
          <li>
            EUR: <Money value={1234.5} currency="EUR" />
          </li>
          <li>
            JPY (no decimals): <Money value={1234.5} currency="JPY" />
          </li>
          <li>
            INR: <Money value={1234.5} currency="INR" />
          </li>
          <li>
            GBp (pence, tooltip): <Money value={122.7} currency="GBp" />
          </li>
          <li>
            GBp (unit inline): <Money value={122.7} currency="GBp" explain="inline" />
          </li>
          <li>
            ZAc: <Money value={12345} currency="ZAc" />
          </li>
          <li>
            Unknown code: <Money value={1234.5} currency="XYZ" />
          </li>
          <li>
            Synthetic: <Money value={571.04} currency={null} synthetic />
          </li>
          <li>
            Signed loss: <Money value={-3589.3} currency="USD" signed digits={0} />
          </li>
          <li>
            Missing: <Money value={null} currency="USD" />
          </li>
        </ul>
        <MetricTable table={fx.moneyTable} currency="GBp" caption="Listing in pence (GBp): amounts as quoted, the unit named under the table" />
        <MetricTable table={{ ...fx.moneyTable, id: "fixture_money_jpy" }} currency="JPY" caption="Listing in Japanese yen (no decimals by default)" />
        <MetricTable table={{ ...fx.moneyTable, id: "fixture_money_syn" }} currency={null} synthetic caption="Synthetic run: simulated price units" />
      </Section>

      <Section title="Ticker search" subtitle="Built-in matches at once, online stocks and ETFs after 250 ms (asks the real server)">
        <div className="gallery__controls">
          <div className="field">
            <label className="field__label" htmlFor="gallery-search">
              Search input on its own (type e.g. "vod" or "toyota")
            </label>
            <TickerSearchInput
              id="gallery-search"
              value={searchText}
              onChange={setSearchText}
              onPick={(s) => {
                setPicked(s);
                setSearchText(s.symbol);
              }}
              builtin={fx.builtinTickers}
            />
            <p className="field__hint" aria-live="polite">
              {picked ? `Picked ${picked.symbol}: ${suggestionSummary(picked)}` : "Nothing picked yet."}
            </p>
          </div>
          <TickerCombobox id="gallery-combo" label="The research setup's ticker field" value={comboValue} onChange={setComboValue} options={fx.builtinTickers} />
        </div>
      </Section>

      <Section
        title="KPI cards"
        subtitle="The only raised elements: tilt on hover, staged entrance once per key"
        actions={
          <button type="button" className="btn btn--secondary btn--sm" onClick={() => setEntranceKey(`gallery-${Date.now()}`)}>
            Replay the entrance
          </button>
        }
      >
        <KpiGrid key={entranceKey} items={fx.cards.slice(0, 3)} entranceKey={entranceKey} label="Observed history (end-of-day)" />
        <KpiGrid key={`${entranceKey}-b`} items={fx.cards.slice(3)} entranceKey={entranceKey} indexOffset={3} label="Model outputs" />
      </Section>

      <Section title="Metric table" provenance="simulated" subtitle="Sortable, signed values with sign and icon, better-direction hints, footnotes">
        <MetricTable table={fx.metricsTable} sortable highlightRow={(_, i) => i === 2} />
        <MetricTable table={{ ...fx.metricsTable, id: "fixture_scroll", title: "Same table, scrolling body" }} maxHeight={150} dense />
      </Section>

      <Section title="Facts" subtitle="Backend display strings, unchanged">
        <FactList facts={fx.facts} />
        <FactList facts={fx.facts.slice(0, 3)} layout="rows" />
        <FactList facts={fx.facts.slice(0, 3)} layout="rows" synthetic label="The same facts on a synthetic run (marks read as simulated)" />
      </Section>

      <Section title="Callouts and messages">
        <MessageList messages={fx.messages} onDismiss={() => undefined} />
        <div className="gallery__verdicts">
          {fx.verdicts.map((v, i) => (
            <VerdictCallout key={i} verdict={v} />
          ))}
        </div>
        <Callout kind="info" title="A plain callout">
          With <GlossaryTerm term="QLIKE" definition="A variance-based forecast loss; lower is better." /> in the text and a help tip{" "}
          <HelpTip text="Help texts accept **Markdown**." label="this example" />.
        </Callout>
      </Section>

      <Section title="Warnings and caveats" provenance="warning">
        <WarningGroups groups={fx.warningGroups} />
      </Section>

      <Section title="Markdown" subtitle="Safe subset: no HTML, only http(s), mailto and relative links">
        <Markdown source={fx.markdownSample} />
      </Section>

      <Section title="Controls">
        <div className="gallery__controls">
          <SegmentedControl label="Horizon" value={horizon} onChange={setHorizon} options={[{ value: 5, label: "5 sessions" }, { value: 20, label: "20 sessions (backtest horizon)" }]} />
          <SegmentedControl
            label="Evaluation segment (long labels wrap, never clip)"
            size="sm"
            value={segment}
            onChange={setSegment}
            options={[
              { value: "development", label: "Development" },
              { value: "holdout", label: "Holdout" },
              { value: "all", label: "Development and holdout combined" },
            ]}
          />
          <Switch label="Log price scale" checked={log} onChange={setLog} />
          <Disclosure summary="A disclosure" count={3}>
            <p>Hidden details.</p>
          </Disclosure>
        </div>
      </Section>

      <Section title="Chart" provenance="simulated" subtitle="A local fixture figure, then the error state of a failing request">
        <Chart runId="gallery" chart={fx.chartRef} figure={fx.fixtureFigure()} note="Fixture figure: the lines are sine waves." />
        <Chart runId="gallery-missing-run" chart={{ ...fx.chartRef, id: "equity", title: "A chart that cannot load" }} />
      </Section>

      <Section title="3D hero slot" provenance="observed" subtitle="Lazy three.js placeholder with its flat twin">
        <SceneHeroSlot
          scene="volatility_landscape"
          runId="gallery"
          title="Volatility landscape"
          alt="Placeholder scene: a slowly orbiting grid."
          provenance="observed"
          height={260}
          headingLevel={3}
          caption="Trailing realised volatility by window and date; the forecast slab sits at the front edge."
          flat={<MetricTable table={fx.metricsTable} />}
        />
      </Section>

      <Section title="Progress, loading and errors">
        <ProgressPanel job={fx.runningJob} action="run" previousRunId="r-fixture-0000" />
        <Skeleton lines={3} />
        <Skeleton height={120} radius="md" />
        <ErrorPanel error="The server answered HTTP 500." title="The forecasts could not be loaded" onRetry={() => undefined} />
      </Section>

      <Section title="Exports and payload summary">
        <ExportLink file={fx.exportFile} description="One row per forecast date with realised, forecast and interval columns." />
        <ExportLink file={{ ...fx.exportFile, description: "Described by the server (ExportFile.description)." }} />
        <PayloadSummary data={fx.runHeader} label="Run header fixture" />
      </Section>
    </div>
  );
}
