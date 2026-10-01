/**
 * "At a glance": the top of Overview, in plain words, from GET /api/runs/{id}/glance.
 *
 * A headline; four cards (volatility outlook with a percentile bar against the stock's own
 * history, typical move in % and price, market state, evidence strength); the sizing
 * calculator; and the caveats. Decision support, never a trade signal: every sentence is the
 * API's (src/reporting/glance.py), numbers are only formatted here, and the fixed wording in
 * glanceModel.ts is checked against the backend's list of banned phrases in the tests.
 *
 * Analysis tiers:
 * - full: as before.
 * - short-history: the same cards, plus the tier line "Less reliable: fewer test points" under the
 *   headline (the server's headline, evidence sentence and first caveat carry it too).
 *   In Simple mode the tier line is left out when the tier callout sits directly above
 *   (`tierShownAbove`, Overview): fewer, shorter paragraphs, and the headline, evidence sentence
 *   and first caveat still say it. Detailed mode always shows it.
 * - basic: no model. The outlook is the simple EWMA estimate ("Simple estimate", never
 *   "forecast"), with no range; the typical move comes from it; the market state and the evidence
 *   read "Not available" with the server's reason; the calculator shows the historical-volatility
 *   rule only; there is no link to Forecasts (that view has no content).
 *
 * Money is in the listing currency (GlanceView.currency, lib/money.ts): "$19.50", "122.70p"
 * (pence, explained in a tooltip), "¥2,845.50" (a quoted close keeps two decimals; moves use the
 * currency's own); synthetic runs show simulated price units.
 */
import "./glance.css";
import { useId, useState, type ReactNode } from "react";
import { useGlance } from "../../../api/hooks";
import type { GlanceView, Provenance, RunHeader } from "../../../api/types";
import {
  Detail,
  Disclosure,
  ErrorPanel,
  Icon,
  Money,
  NoWrapDates,
  ProvenanceMark,
  Section,
  SegmentedControl,
  Skeleton,
  TierBadge,
  useViewMode,
} from "../../../components";
import { fmtDate, fmtFractionPct, fmtInt } from "../../../lib/format";
import { presetLabel } from "../../../lib/presets";
import { isRunViewAvailable, tierOf } from "../../../lib/tier";
import {
  COPY,
  fmtPlusMinusPct,
  fmtPlusMinusPrice,
  fmtPrice,
  fmtVolYear,
  glanceSubtitle,
  glanceTier,
  glanceTierNote,
  gradeStyle,
  isSimpleEstimate,
  moveCaveatShort,
  outlookCardLabel,
  outlookMarkerLabel,
  priceUnitNote,
} from "./glanceModel";
import { PercentileBar } from "./PercentileBar";
import { SizingCalculator } from "./SizingCalculator";

/** The backtest's volatility-targeting rule always uses the 20-session forecast (src/config.py). */
const BACKTEST_HORIZON = 20;

export interface AtAGlanceProps {
  runId: string;
  header: RunHeader;
  /** Open Forecasts & evaluation at this horizon. */
  onOpenForecasts: (horizon: number) => void;
  /**
   * The tier callout is shown directly above (Overview, short-history and basic analyses): Simple
   * mode then leaves out the tier line under the headline, which would repeat it.
   */
  tierShownAbove?: boolean;
}

interface CardProps {
  label: string;
  period?: string;
  /** Where the value comes from; null when there is no value (e.g. "Not available"). */
  provenance: Provenance | null;
  synthetic: boolean;
  value: ReactNode;
  valueClass?: string;
  className?: string;
  children?: ReactNode;
}

function GlanceCard({ label, period, provenance, synthetic, value, valueClass, className, children }: CardProps) {
  const id = useId();
  return (
    <article className={["glance-card", className].filter(Boolean).join(" ")} aria-labelledby={id}>
      <div className="glance-card__top">
        <h3 id={id} className="glance-card__label">
          <span>{label}</span>
          {period ? <span className="glance-card__period">{period}</span> : null}
        </h3>
        {provenance ? <ProvenanceMark kind={provenance} synthetic={synthetic} className="glance-card__prov" /> : null}
      </div>
      <p className={["glance-card__value", valueClass].filter(Boolean).join(" ")}>{value}</p>
      {children}
    </article>
  );
}

function Facts({ items }: { items: { label: string; value: ReactNode }[] }) {
  return (
    <dl className="glance-facts">
      {items.map((item) => (
        <div key={item.label} className="glance-facts__row">
          <dt>{item.label}</dt>
          <dd>{item.value}</dd>
        </div>
      ))}
    </dl>
  );
}

/** Observed history's provenance ("simulated" on synthetic runs). */
function observedKind(g: GlanceView): Provenance {
  return g.is_synthetic ? "simulated" : "observed";
}

function OutlookCard({ g, estimate }: { g: GlanceView; estimate: boolean }) {
  const o = g.outlook;
  const coverage = fmtFractionPct(o.coverage, 0);
  const facts: { label: string; value: ReactNode }[] = estimate
    ? // A simple estimate has no forecast range: say what it is instead.
      [{ label: COPY.estimateSource, value: o.source_label?.trim() ? o.source_label : "Simple estimate (EWMA), not a tested model" }]
    : [{ label: `${coverage} forecast range`, value: `${fmtFractionPct(o.lower, 1)} to ${fmtVolYear(o.upper)}` }];
  facts.push(
    { label: "Last 20 trading days", value: fmtVolYear(o.trailing_vol_20) },
    { label: o.history_start ? `Typical level since ${fmtDate(o.history_start)}` : "Typical level", value: fmtVolYear(o.long_run_median_vol) },
  );
  return (
    <GlanceCard
      label={outlookCardLabel(estimate)}
      period={estimate ? COPY.estimatePeriod : presetLabel(g.horizon)}
      provenance={estimate ? observedKind(g) : "forecast"}
      synthetic={g.is_synthetic}
      value={
        <>
          <span className="glance-card__big">
            {fmtFractionPct(o.forecast_vol, 1)}
            <span className="glance-card__unit"> a year</span>
          </span>
          <span className="glance-card__second">{o.label}</span>
        </>
      }
      valueClass="glance-card__value--move"
      className="glance-card--outlook"
    >
      <Facts items={facts} />
      <PercentileBar
        ticker={g.ticker}
        forecastPercentile={o.forecast_percentile}
        trailingPercentile={o.trailing_percentile}
        historyStart={o.history_start}
        markerLabel={outlookMarkerLabel(estimate)}
        caption={estimate ? COPY.estimateBarCaption : COPY.barCaption}
      />
      <Detail>
        <p className="glance-card__note">
          <NoWrapDates text={o.sentence} />
        </p>
      </Detail>
    </GlanceCard>
  );
}

/** "±$19.50" / "±8.28p" (the unit explained in a tooltip) / "±19.50 simulated price units". */
function PriceMove({ value, g }: { value: number; g: GlanceView }) {
  if (g.is_synthetic) {
    return (
      <>
        {fmtPlusMinusPrice(value, null, true)}
        <span className="glance-card__unit"> simulated price units</span>
      </>
    );
  }
  return (
    <>
      ±<Money value={Math.abs(value)} currency={g.currency ?? null} />
    </>
  );
}

function MoveCard({ g, estimate }: { g: GlanceView; estimate: boolean }) {
  const m = g.expected_move;
  const synthetic = g.is_synthetic;
  const currency = g.currency ?? null;
  const units = synthetic ? " simulated units" : "";
  const coverage = fmtFractionPct(g.outlook.coverage, 0);
  const facts: { label: string; value: ReactNode }[] = [];
  // A simple estimate has no forecast range, so there is no range of moves either.
  if (!estimate) {
    facts.push({
      label: `Across the ${coverage} forecast range`,
      value: `${fmtPlusMinusPct(m.low_pct)} to ${fmtPlusMinusPct(m.high_pct)}`,
    });
  }
  if (m.price_low !== null && m.price_high !== null) {
    facts.push({
      label: "Same range in price",
      value: `${fmtPlusMinusPrice(m.price_low, currency, synthetic)} to ${fmtPlusMinusPrice(m.price_high, currency, synthetic)}${units}`,
    });
  }
  if (m.price_basis !== null) {
    facts.push({
      label: `${synthetic ? "Based on the simulated close of" : "Based on the close of"} ${fmtDate(g.last_session)}`,
      value: `${fmtPrice(m.price_basis, currency, synthetic)}${units}`,
    });
  }
  const unitNote = priceUnitNote(currency, synthetic);
  if (unitNote && m.price_move !== null) facts.push({ label: "Prices in", value: unitNote });
  return (
    <GlanceCard
      label={COPY.moveLabel}
      period={`${presetLabel(m.horizon)}, either direction`}
      provenance={estimate ? observedKind(g) : "forecast"}
      synthetic={synthetic}
      value={
        <>
          <span className="glance-card__big">{fmtPlusMinusPct(m.sigma_pct)}</span>
          {m.price_move !== null ? (
            <span className="glance-card__second">
              <PriceMove value={m.price_move} g={g} />
            </span>
          ) : null}
        </>
      }
      valueClass="glance-card__value--move"
    >
      {facts.length > 0 ? <Facts items={facts} /> : null}
      <p className="glance-card__caveat">
        <ProvenanceMark kind="warning" glyphOnly />
        <span>{moveCaveatShort(estimate)}</span>
      </p>
      <Disclosure summary={COPY.moveCaveatMore} variant="inline" className="glance-card__more">
        <p className="vw-note">
          <NoWrapDates text={m.caveat} />
        </p>
      </Disclosure>
    </GlanceCard>
  );
}

function RegimeCard({ g }: { g: GlanceView }) {
  const r = g.regime;
  const available = r.display !== null && r.display !== undefined && r.display.trim() !== "";
  return (
    <GlanceCard
      label={COPY.regimeLabel}
      period={available ? `Last session, ${fmtDate(g.last_session)}` : COPY.regimeNoModel}
      provenance={available ? "model_probability" : null}
      synthetic={g.is_synthetic}
      value={available ? r.display : COPY.notAvailable}
      valueClass={["glance-card__value--text", available ? "" : "glance-card__value--na"].filter(Boolean).join(" ")}
    >
      {/* When not available, `plain` is the server's reason (e.g. the regime model needs a longer history). */}
      <p className="glance-card__text">{r.plain}</p>
      {r.probability !== null ? (
        <Facts items={[{ label: "Model probability of this state", value: fmtFractionPct(r.probability, 0) }]} />
      ) : null}
      {/* Visible in both modes: the probability is a fit inside the model, not a forecast of direction. */}
      {available && r.disclaimer ? (
        <p className="glance-card__caveat">
          <ProvenanceMark kind="warning" glyphOnly />
          <span>{r.disclaimer}</span>
        </p>
      ) : null}
      {available ? (
        <Detail>
          <p className="glance-card__note">
            <NoWrapDates text={r.sentence} />
          </p>
        </Detail>
      ) : null}
    </GlanceCard>
  );
}

function EvidenceCard({
  g,
  estimate,
  canOpenForecasts,
  onOpenForecasts,
}: {
  g: GlanceView;
  estimate: boolean;
  canOpenForecasts: boolean;
  onOpenForecasts: (h: number) => void;
}) {
  const e = g.evidence;
  const style = gradeStyle(e.grade);
  const tested = !estimate && e.grade !== "unavailable";
  return (
    <GlanceCard
      label={COPY.evidenceLabel}
      period={estimate ? COPY.evidenceNoModel : `Forecasts for the next ${fmtInt(g.horizon)} trading days`}
      provenance={tested ? "out_of_sample" : null}
      synthetic={g.is_synthetic}
      value={
        <span className={`glance-grade glance-grade--${style.tone}`}>
          <Icon name={style.icon} size={20} />
          <span>{e.label}</span>
        </span>
      }
      valueClass="glance-card__value--grade"
    >
      <p className="glance-card__text">
        <NoWrapDates text={e.sentence} />
      </p>
      {e.details.length > 0 ? (
        <Disclosure summary={COPY.evidenceDetails} count={e.details.length} variant="inline" className="glance-card__more">
          <ul className="glance-card__list">
            {e.details.map((d, i) => (
              <li key={i}>
                <NoWrapDates text={d} />
              </li>
            ))}
          </ul>
        </Disclosure>
      ) : null}
      {canOpenForecasts && !estimate ? (
        <button type="button" className="btn btn--secondary btn--sm glance-card__link" onClick={() => onOpenForecasts(g.horizon)}>
          <span>{COPY.evidenceLink}</span>
          <Icon name="chevron-right" size={14} />
        </button>
      ) : null}
    </GlanceCard>
  );
}

/** The tier line under the headline (short-history and basic analyses only). */
function TierNote({ g, label }: { g: GlanceView; label: string | null }) {
  const note = glanceTierNote(glanceTier(g));
  if (!note) return null;
  return (
    <p className={`glance__tier glance__tier--${note.tier}`}>
      <TierBadge tier={note.tier} label={label} />
      <span className="glance__tier-text">
        <strong>{note.title}.</strong> {note.text}
      </span>
    </p>
  );
}

function Caveats({ g }: { g: GlanceView }) {
  const id = useId();
  if (g.caveats.length === 0) return null;
  return (
    <div className="glance-caveats" role="group" aria-labelledby={id}>
      <h3 id={id} className="glance-caveats__title">
        {COPY.caveatsTitle}
      </h3>
      <ul className="glance-caveats__list" role="list">
        {g.caveats.map((c, i) => (
          <li key={i}>
            <ProvenanceMark kind="warning" glyphOnly />
            <span>
              <NoWrapDates text={c} />
            </span>
          </li>
        ))}
      </ul>
    </div>
  );
}

interface BodyProps {
  g: GlanceView;
  runId: string;
  header: RunHeader;
  busy: boolean;
  onOpenForecasts: (h: number) => void;
  tierShownAbove: boolean;
}

function Body({ g, runId, header, busy, onOpenForecasts, tierShownAbove }: BodyProps) {
  const { simple } = useViewMode();
  const ruleHorizon = header.horizons.includes(BACKTEST_HORIZON) ? BACKTEST_HORIZON : (header.inputs?.horizon ?? null);
  const estimate = isSimpleEstimate(g);
  const tier = glanceTier(g);
  const tierLabelText = header.tier?.tier === tier ? header.tier.label : null;
  return (
    <div className="glance__body" aria-busy={busy || undefined}>
      <p className="glance__headline">
        <NoWrapDates text={g.headline} />
      </p>
      {simple && tierShownAbove ? null : <TierNote g={g} label={tierLabelText} />}
      <p className="glance__note">
        <Icon name="clock" size={16} />
        <span>
          <NoWrapDates text={g.data_note} />
        </span>
      </p>
      <div className="glance__grid">
        <OutlookCard g={g} estimate={estimate} />
        <MoveCard g={g} estimate={estimate} />
        <RegimeCard g={g} />
        <EvidenceCard g={g} estimate={estimate} canOpenForecasts={isRunViewAvailable(header, "forecasts")} onOpenForecasts={onOpenForecasts} />
      </div>
      <SizingCalculator
        sizing={g.sizing}
        synthetic={g.is_synthetic}
        ruleHorizon={ruleHorizon}
        glanceHorizon={g.horizon}
        runId={runId}
        currency={g.currency ?? null}
        tier={estimate ? "basic" : tier}
      />
      <Caveats g={g} />
    </div>
  );
}

/** The horizons this run computed (ascending); the selected one alone when the list is empty. */
function runHorizons(header: RunHeader): number[] {
  const list = [...new Set(header.horizons)].filter((h) => Number.isInteger(h) && h > 0).sort((a, b) => a - b);
  return list.length > 0 ? list : [header.selected_horizon];
}

export function AtAGlance({ runId, header, onOpenForecasts, tierShownAbove = false }: AtAGlanceProps) {
  const horizons = runHorizons(header);
  const [choice, setChoice] = useState<{ runId: string; horizon: number } | null>(null);
  const horizon = choice && choice.runId === runId && horizons.includes(choice.horizon) ? choice.horizon : header.selected_horizon;
  // The run's own horizon is requested without ?horizon= (the server's default view of the run).
  const glance = useGlance(runId, horizon === header.selected_horizon ? undefined : horizon);

  // Keep showing the previous horizon's numbers (with aria-busy) while the other one loads.
  const [shown, setShown] = useState<{ runId: string; data: GlanceView } | null>(null);
  if (glance.data && (shown === null || shown.data !== glance.data)) setShown({ runId, data: glance.data });
  const data = glance.data ?? (shown && shown.runId === runId ? shown.data : null);
  const estimate = data ? isSimpleEstimate(data) : tierOf(header) === "basic";

  const switcher =
    horizons.length > 1 ? (
      <SegmentedControl<number>
        label={estimate ? COPY.horizonLabelEstimate : COPY.horizonLabel}
        value={horizon}
        options={horizons.map((h) => ({ value: h, label: presetLabel(h, true) }))}
        onChange={(h) => setChoice({ runId, horizon: h })}
        size="sm"
        className="glance__horizon"
      />
    ) : null;

  let body: ReactNode;
  if (glance.status === "error" && !glance.data) {
    body = (
      <ErrorPanel error={glance.error} title="The plain-language summary could not be loaded" onRetry={glance.reload}>
        <p className="vw-note">The rest of this overview below is not affected.</p>
      </ErrorPanel>
    );
  } else if (!data) {
    body = <Skeleton height={420} radius="md" label="Loading the plain-language summary" />;
  } else {
    body = <Body g={data} runId={runId} header={header} busy={glance.loading} onOpenForecasts={onOpenForecasts} tierShownAbove={tierShownAbove} />;
  }

  return (
    <Section id="ov-glance" title={COPY.title} className="glance" subtitle={glanceSubtitle(horizon, estimate)} actions={switcher}>
      {body}
      {switcher ? (
        <p className="visually-hidden" aria-live="polite">
          {choice === null
            ? ""
            : glance.loading
              ? `Loading the other ${estimate ? "" : "forecast "}period.`
              : data
                ? `Showing the ${fmtInt(data.horizon)}-trading-day summary.`
                : ""}
        </p>
      ) : null}
    </Section>
  );
}
