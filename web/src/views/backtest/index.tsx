/**
 * Backtest and risk view: a SIMULATED long-only volatility-targeting experiment on historical
 * out-of-sample forecasts, compared with buy-and-hold on identical dates.
 *
 * Order: the head-to-head of the two volatility-targeting rules in words (shown as a caution when
 * the API's comparison_level says so, e.g. a lower Sharpe ratio with the ML forecast), the backtest
 * warnings, net results by strategy, how
 * to read them (lower exposure is not forecasting skill), assumptions and conventions, equity and
 * risk charts, metrics (net, risk sizing, gross versus net, holdout), calendar years, cost
 * sensitivity and the trade log. Every value is simulated and marked so.
 *
 * Simple mode: "In short" (what was tested, the head-to-head in one sentence, why lower risk is
 * not proof of skill), the per-strategy key numbers and every warning, the assumptions, and the
 * equity and drawdown charts. Detailed mode adds the full head-to-head text, the interpretation,
 * the conventions, the exposure and rolling-volatility charts, every metric table, the holdout
 * sub-period, calendar years, cost sensitivity and the trade log.
 *
 * Money (costs, portfolio value, final equity, trade prices) is in the listing currency (units of
 * the initial capital): currency columns are formatted with the run's StatusStrip.currency, and
 * the assumptions and charts name the unit. A short-history analysis shows its tier callout in
 * "In short"; its tier caveat leads the backtest warnings (both modes).
 */
import { useMemo, type ReactNode } from "react";
import { useGlance, useView } from "../../api/hooks";
import type { BacktestView as BacktestPayload, DisplaySettings } from "../../api/types";
import {
  Callout,
  Chart,
  Detail,
  Disclosure,
  FactList,
  GlossaryTerm,
  KpiGrid,
  Markdown,
  MetricTable,
  Section,
  useViewMode,
} from "../../components";
import type { KpiCardProps } from "../../components";
import { fmtDate, fmtInt, formatCell } from "../../lib/format";
import { lookupTerm } from "../../lib/glossary";
import type { ViewProps } from "../../shell/viewTypes";
import { ViewSkeleton } from "../../shell/StateViews";
import { CostSensitivity } from "./CostSensitivity";
import { EmptyNote } from "../common/blocks";
import { JumpList, type JumpItem } from "../common/nav";
import { ViewError, ViewTierCallout } from "../common/tier";
import { CellValue, StrategyMetricsTable } from "./StrategyMetricsTable";
import { TradeLog } from "./TradeLog";
import { columnOf, moneyUnitSentence, pricesAndCostsParagraph, strategyRow } from "./backtestData";
import { BacktestSummary, MoreBacktestSummary } from "./Summary";
import "./backtest.css";

const IDS = {
  summary: "bt-summary",
  headline: "bt-headline",
  assumptions: "bt-assumptions",
  charts: "bt-charts",
  metrics: "bt-metrics",
  sizing: "bt-sizing",
  gross: "bt-gross",
  holdout: "bt-holdout",
  years: "bt-years",
  costs: "bt-costs",
  trades: "bt-trades",
  more: "bt-more",
} as const;

const JUMPS: JumpItem[] = [
  { id: IDS.summary, label: "In short" },
  { id: IDS.headline, label: "Results by strategy" },
  { id: IDS.assumptions, label: "Assumptions" },
  { id: IDS.charts, label: "Account value and risk" },
  { id: IDS.metrics, label: "Metrics" },
  { id: IDS.sizing, label: "Risk sizing" },
  { id: IDS.gross, label: "Before and after costs" },
  { id: IDS.holdout, label: "Final test period" },
  { id: IDS.years, label: "Calendar years" },
  { id: IDS.costs, label: "Higher costs" },
  { id: IDS.trades, label: "Trade log" },
];

/** The listing currency of the run's money amounts (StatusStrip.currency; null on synthetic runs). */
interface MoneyProps {
  currency: string | null;
  synthetic: boolean;
}

function periodText(view: BacktestPayload): string {
  const { start, end, n_days } = view.period;
  return `${fmtDate(start)} to ${fmtDate(end)}, ${fmtInt(n_days)} trading days`;
}

/** Key figures under each strategy's Sharpe ratio: CAGR, maximum drawdown, realised vol, trades. */
function StrategyFacts({ view, strategyKey }: { view: BacktestPayload; strategyKey: string }) {
  const net = strategyRow(view.metrics_net, strategyKey);
  const sizing = strategyRow(view.risk_sizing, strategyKey);
  const items: { label: string; node: ReactNode }[] = [];
  for (const [key, label] of [
    ["cagr", "Growth per year (CAGR)"],
    ["max_drawdown", "Worst fall from a peak (max drawdown)"],
  ] as const) {
    const col = columnOf(view.metrics_net, key);
    if (col && net) items.push({ label, node: <CellValue value={net[key]} column={col} /> });
  }
  const volCol = columnOf(view.risk_sizing, "realized_vol");
  const targetCol = columnOf(view.risk_sizing, "target_vol");
  if (volCol && sizing) {
    const target =
      targetCol && sizing.target_vol !== null && sizing.target_vol !== undefined
        ? `target ${formatCell(sizing.target_vol, targetCol).text}`
        : "no target";
    items.push({
      label: "Actual volatility (realised)",
      node: (
        <>
          <CellValue value={sizing.realized_vol} column={volCol} /> <span className="bt-kpi-facts__aside">({target})</span>
        </>
      ),
    });
  }
  const tradesCol = columnOf(view.metrics_net, "n_trades");
  if (tradesCol && net) items.push({ label: "Trades", node: <CellValue value={net.n_trades} column={tradesCol} /> });
  if (items.length === 0) return null;
  return (
    <dl className="bt-kpi-facts">
      {items.map((it) => (
        <div key={it.label}>
          <dt>{it.label}</dt>
          <dd>{it.node}</dd>
        </div>
      ))}
    </dl>
  );
}

function Headline({ view, runId, sharpeHelp }: { view: BacktestPayload; runId: string; sharpeHelp: string | null }) {
  // Simple mode states the head-to-head and the interpretation in the summary above (short form).
  // The API says how prominent the head-to-head must be ("warning" when the ML-sized rule did worse).
  const level = view.comparison_level === "warning" ? "warning" : "info";
  const sharpeCol = columnOf(view.metrics_net, "sharpe");
  const cards: KpiCardProps[] = view.metrics_net.rows.map((row) => ({
    label: String(row.strategy ?? row.strategy_key ?? "Strategy"),
    value: sharpeCol ? formatCell(row.sharpe, sharpeCol).text : "n/a",
    sub: "Sharpe ratio (return per unit of risk), net of costs, full period",
    help: sharpeHelp,
    provenance: "simulated",
    footer: <StrategyFacts view={view} strategyKey={String(row.strategy_key ?? "")} />,
  }));
  return (
    <Section
      id={IDS.headline}
      title="Results by strategy"
      provenance="simulated"
      subtitle={
        <>
          A simulated long-only <GlossaryTerm term="Volatility targeting">volatility-targeting</GlossaryTerm> test on past
          forecasts made without seeing the outcome (out-of-sample), against staying fully invested on the same dates:{" "}
          {periodText(view)}.
        </>
      }
    >
      {/* A negative head-to-head (the ML-sized rule did worse) stays visible in Simple mode too. */}
      {level === "warning" ? (
        <Callout kind="warning" title="Model forecast versus historical volatility, on the same dates">
          {view.comparison_sentence}
        </Callout>
      ) : (
        <Detail>
          <Callout kind={level} title="Model forecast versus historical volatility, on the same dates">
            {view.comparison_sentence}
          </Callout>
        </Detail>
      )}
      {view.warnings.length > 0 ? (
        <ul className="bt-warnings" aria-label="Backtest warnings">
          {view.warnings.map((w, i) => (
            <li key={i}>
              <Callout message={{ kind: "warning", text: w }} />
            </li>
          ))}
        </ul>
      ) : (
        <EmptyNote>
          {level === "warning"
            ? "No other backtest warnings were raised; the head-to-head result above is the main caveat."
            : "No backtest warnings were raised for this run."}
        </EmptyNote>
      )}
      {cards.length > 0 ? (
        <KpiGrid items={cards} entranceKey={runId} label="Results by strategy, net of costs, full period" minCardWidth={250} />
      ) : (
        <EmptyNote>No net metrics are available for this run.</EmptyNote>
      )}
      <Detail>
        <Callout kind="info" title="How to read these results">
          {view.interpretation}
        </Callout>
      </Detail>
    </Section>
  );
}

function Assumptions({ view, currency, synthetic }: { view: BacktestPayload } & MoneyProps) {
  const pricesAndCosts = pricesAndCostsParagraph(view.conventions_md);
  return (
    <Section
      id={IDS.assumptions}
      title="Assumptions"
      provenance="simulated"
      subtitle="Illustrative settings of this simulation; costs and the cash rate are assumptions, not measurements"
    >
      <FactList facts={view.assumptions} minColumn={210} label="Backtest assumptions" />
      <p className="vw-note">{moneyUnitSentence("Money amounts (costs, portfolio value, trade prices)", currency, synthetic)}</p>
      {pricesAndCosts ? <Markdown source={pricesAndCosts} className="vw-prose" /> : null}
      <Detail>
        <Disclosure summary="All backtest conventions (full text)">
          <Markdown source={view.conventions_md} className="vw-prose" />
        </Disclosure>
      </Detail>
    </Section>
  );
}

function EquityAndRisk({ view, runId, display, currency, synthetic }: { view: BacktestPayload; runId: string; display: DisplaySettings } & MoneyProps) {
  const { detailed } = useViewMode();
  const unit = moneyUnitSentence("Portfolio values", currency, synthetic);
  return (
    <Section
      id={IDS.charts}
      title="Simulated account value and risk"
      provenance="simulated"
      subtitle="Net of illustrative costs, same dates for every strategy. The chart period setting does not apply here: the whole backtest is shown."
    >
      <Chart
        runId={runId}
        chart={view.charts.equity}
        note={
          display.log
            ? `Log scale (display setting): equal vertical distances are equal percentage changes. ${unit}`
            : `Linear scale; turn on the log scale in the display settings to compare percentage changes. ${unit}`
        }
      />
      <div className={detailed ? "bt-pair" : undefined}>
        <Chart runId={runId} chart={view.charts.drawdown} />
        <Detail>
          <Chart runId={runId} chart={view.charts.exposure} />
        </Detail>
      </div>
      <Detail>
        <Chart runId={runId} chart={view.charts.rolling_vol} />
      </Detail>
    </Section>
  );
}

function Metrics({ view, currency, synthetic }: { view: BacktestPayload } & MoneyProps) {
  return (
    <Section
      id={IDS.metrics}
      title="Performance and risk metrics"
      provenance="simulated"
      subtitle={`Full period, net of illustrative costs: ${periodText(view)}`}
    >
      <StrategyMetricsTable table={view.metrics_net} currency={currency} synthetic={synthetic} />
      <Disclosure summary="What the metrics mean" count={view.metric_definitions.length} variant="inline">
        <dl className="bt-defs">
          {view.metric_definitions.map((d) => (
            <div key={d.key}>
              <dt>{d.label}</dt>
              <dd>{d.definition}</dd>
            </div>
          ))}
        </dl>
      </Disclosure>
    </Section>
  );
}

function RiskSizing({ view }: { view: BacktestPayload }) {
  return (
    <Section
      id={IDS.sizing}
      title="Risk sizing: how much each rule invested"
      provenance="simulated"
      subtitle="How much of the account each rule put in the stock (exposure), and how close its actual volatility stayed to the target"
    >
      <StrategyMetricsTable table={view.risk_sizing} />
    </Section>
  );
}

function GrossVersusNet({ view, currency, synthetic }: { view: BacktestPayload } & MoneyProps) {
  return (
    <Section id={IDS.gross} title="Before and after costs (gross versus net)" provenance="simulated" subtitle="Gross = the same trades with zero costs">
      <StrategyMetricsTable table={view.gross_vs_net} currency={currency} synthetic={synthetic} />
      <Disclosure summary="All metrics gross of costs" variant="inline">
        <StrategyMetricsTable table={view.metrics_gross} currency={currency} synthetic={synthetic} />
      </Disclosure>
    </Section>
  );
}

function Holdout({ view, currency, synthetic }: { view: BacktestPayload } & MoneyProps) {
  const holdoutMetrics = view.metrics_holdout;
  return (
    <Section
      id={IDS.holdout}
      title="Final test period only (holdout)"
      provenance="simulated"
      subtitle={
        view.period.holdout_start
          ? `From ${fmtDate(view.period.holdout_start)} to ${fmtDate(view.period.end)}: the forecasts’ final test period on its own`
          : "The forecasts’ final test period on its own"
      }
    >
      {holdoutMetrics ? (
        <>
          <StrategyMetricsTable
            table={holdoutMetrics}
            caption={`Net of illustrative costs, from ${fmtDate(view.period.holdout_start)} to ${fmtDate(view.period.end)}.`}
            currency={currency}
            synthetic={synthetic}
          />
          {view.holdout_note ? (
            <Callout kind="info" title="How the final test period is measured">
              {view.holdout_note}
            </Callout>
          ) : null}
        </>
      ) : (
        <EmptyNote>No metrics for the final test period were computed for this run.</EmptyNote>
      )}
    </Section>
  );
}

function AnnualReturns({ view, runId }: { view: BacktestPayload; runId: string }) {
  return (
    <Section id={IDS.years} title="Calendar-year returns" provenance="simulated" subtitle="Net of illustrative costs; the first and last years are partial">
      <div className="bt-split">
        {/* One chart in this section: the section heading is its title (no second header). */}
        <Chart runId={runId} chart={view.charts.annual_returns} showHeader={false} className="bt-split__main" />
        <div className="bt-split__side">
          <MetricTable table={view.annual_returns} dense emptyText="No calendar-year returns are available." />
        </div>
      </div>
    </Section>
  );
}

export default function BacktestView({ runId, header, meta, display, params, navigate, viewId }: ViewProps) {
  const res = useView(runId, "backtest");
  const glance = useGlance(runId);
  const sharpeHelp = lookupTerm(meta.glossary, "Sharpe ratio")?.[1] ?? null;
  const data = res.data;
  const costMetric = useMemo(() => {
    const options = data?.cost_metrics.map((m) => m.value) ?? [];
    const wanted = params.cost;
    if (wanted && options.includes(wanted)) return wanted;
    const fallback = data?.charts.cost_sensitivity.params?.metric;
    return typeof fallback === "string" && options.includes(fallback) ? fallback : (options[0] ?? "sharpe");
  }, [data, params.cost]);
  const tradeStrategy = useMemo(() => {
    const options = data?.strategies.map((s) => s.value) ?? [];
    const wanted = params.trades;
    if (wanted && options.includes(wanted)) return wanted;
    return options.includes("vt_ml") ? "vt_ml" : (options[0] ?? "vt_ml");
  }, [data, params.trades]);

  if (res.status === "error") {
    return (
      <div className="view view--backtest">
        <ViewError error={res.error} header={header} title="The backtest could not be loaded" what="Backtest" onRetry={res.reload} />
      </div>
    );
  }
  if (!data) return <ViewSkeleton label="Loading the backtest" />;
  const money: MoneyProps = { currency: header.status.currency ?? null, synthetic: header.is_synthetic };

  // Selector choices live in the address (shareable, survive reloads) without new history entries.
  const setParam = (key: string, value: string): void => navigate(viewId, { ...params, [key]: value }, { replace: true });

  return (
    <div className="view view--backtest">
      <BacktestSummary id={IDS.summary} view={data} glance={glance} callout={<ViewTierCallout header={header} id="bt-tier" />} />
      <JumpList items={data.strategies.length > 0 ? JUMPS : JUMPS.filter((j) => j.id !== IDS.trades)} />
      <Headline view={data} runId={runId} sharpeHelp={sharpeHelp} />
      <Assumptions view={data} {...money} />
      <EquityAndRisk view={data} runId={runId} display={display} {...money} />
      <Detail label="All metrics, costs and trades" id={IDS.more} summary={<MoreBacktestSummary />}>
        <Metrics view={data} {...money} />
        <RiskSizing view={data} />
        <GrossVersusNet view={data} {...money} />
        <Holdout view={data} {...money} />
        <AnnualReturns view={data} runId={runId} />
        <CostSensitivity
          id={IDS.costs}
          runId={runId}
          view={data}
          metric={costMetric}
          onMetric={(m) => setParam("cost", m)}
          {...money}
        />
        {data.strategies.length > 0 ? (
          <TradeLog
            id={IDS.trades}
            runId={runId}
            strategies={data.strategies}
            strategy={tradeStrategy}
            onStrategy={(s) => setParam("trades", s)}
            header={header}
          />
        ) : null}
      </Detail>
    </div>
  );
}
