/**
 * The overview cards, exactly as the backend's src/reporting/summary.overview_cards made them:
 * seven for a full or short-history analysis in two groups (observed history, model outputs); six
 * for a basic analysis, whose second group is the simple estimates (EWMA, typical move, level
 * versus its own short history), labelled as such and never as model outputs. Values and sub-lines are the backend's
 * display strings (sub-parts arrive one per line). Card footers add what must be visible next to
 * a card: realised holdout coverage for the interval, a pointer to the membership-probability
 * disclaimer for the regime, and the verdict with its p-value for the out-of-sample card.
 *
 * Under the cards: the server's callouts (e.g. development and holdout pointing in opposite
 * directions), the regime-probability disclaimer (a disclosure, one click away) and what each
 * card means.
 *
 * One exception to "the backend's display strings": the latest close is formatted here from its
 * raw value with lib/money.ts formatPrice, so it reads exactly like the price in "At a glance",
 * the sizing calculator and Compare ("¥2,750.46", "€2,750.46", "122.70p"); the card's sub-line
 * still names the unit. The server's string is kept when the raw value is missing.
 */
import type { ReactNode } from "react";
import type { Card, Fact, Message, Provenance } from "../../api/types";
import {
  Callout,
  Disclosure,
  FactList,
  GlossaryTerm,
  Icon,
  KpiGrid,
  ProvenanceMark,
  kpiFromCard,
  resolveProvenanceLabel,
  type IconName,
  type KpiCardProps,
} from "../../components";
import { fmtFractionPct, fmtInt, fmtPValue } from "../../lib/format";
import { formatPrice } from "../../lib/money";
import { useViewMode } from "../../state/viewMode";
import { COPY, testResultsLabel } from "./glance/glanceModel";

export const HISTORY_CARD_KEYS: readonly string[] = ["latest_close", "latest_return", "trailing_rv"];
export const MODEL_CARD_KEYS: readonly string[] = ["forecast_vol", "forecast_interval", "regime", "oos_performance"];
/** A basic analysis's cards computed without a model (src/reporting/summary.py BASIC_CARD_KEYS). */
export const ESTIMATE_CARD_KEYS: readonly string[] = ["simple_estimate", "typical_move", "vs_history"];

const num = (v: unknown): number | null => (typeof v === "number" && Number.isFinite(v) ? v : null);
const str = (v: unknown): string | null => (typeof v === "string" && v.trim() !== "" ? v : null);
const strList = (v: unknown): string[] => (Array.isArray(v) ? v.filter((x): x is string => typeof x === "string" && x.trim() !== "") : []);
const textKey = (s: string): string => s.replace(/\s+/g, " ").trim().toLowerCase();

/** Card.sub parts: the backend puts each part on its own line. */
function subParts(sub: string | null | undefined): string[] {
  return (sub ?? "")
    .split("\n")
    .map((s) => s.trim())
    .filter((s) => s !== "");
}

const VERDICTS: Record<string, { label: string; icon: IconName; tone: "positive" | "negative" | "neutral" }> = {
  better: { label: "Better", icon: "check", tone: "positive" },
  worse: { label: "Worse", icon: "cross", tone: "negative" },
};

function verdictStyle(verdict: string) {
  const known = VERDICTS[verdict.toLowerCase()];
  if (known) return known;
  const label = verdict.toLowerCase() === "no clear difference" ? "No clear difference" : verdict.charAt(0).toUpperCase() + verdict.slice(1);
  return { label, icon: "flat" as IconName, tone: "neutral" as const };
}

function CardNote({ kind, children }: { kind: Provenance; children: ReactNode }) {
  return (
    <p className="ov-card-note">
      <ProvenanceMark kind={kind} glyphOnly />
      <span>{children}</span>
    </p>
  );
}

function intervalFooter(details: Record<string, unknown>): ReactNode {
  const realised = num(details.holdout_realized_coverage);
  const n = num(details.holdout_n);
  const warnings = strList(details.warnings);
  if (realised === null && warnings.length === 0) return null;
  return (
    <>
      {realised !== null ? (
        <p className="ov-card-fact">
          <span className="ov-card-fact__label">Realised on the holdout</span>{" "}
          <span className="ov-card-fact__value">
            {fmtFractionPct(realised, 1)}
            {n !== null ? ` of ${fmtInt(n)} forecasts` : ""}
          </span>
        </p>
      ) : null}
      {warnings.map((w, i) => (
        <CardNote key={i} kind="warning">
          {w}
        </CardNote>
      ))}
    </>
  );
}

function regimeFooter(details: Record<string, unknown>, raw: number | null): ReactNode {
  const disclaimer = str(details.disclaimer);
  // No probability ("Not included" in a short-history analysis): nothing to explain.
  if (!disclaimer || raw === null) return null;
  return (
    <p className="ov-card-fact">
      <GlossaryTerm term="Regime membership probability" definition={disclaimer}>
        What this probability is, and is not
      </GlossaryTerm>
    </p>
  );
}

function oosFooter(details: Record<string, unknown>): ReactNode {
  const verdict = str(details.verdict);
  const caveat = str(details.caveat);
  if (!verdict && !caveat) return null;
  const style = verdict ? verdictStyle(verdict) : null;
  return (
    <>
      {style ? (
        <p className={`ov-verdict ov-verdict--${style.tone}`}>
          <span className="ov-verdict__badge">
            <Icon name={style.icon} size={14} />
            <span>Verdict: {style.label.toLowerCase()}</span>
          </span>
          <span className="ov-verdict__p">
            <GlossaryTerm term="Diebold-Mariano test">DM p-value</GlossaryTerm> {fmtPValue(details.pvalue)}
          </span>
        </p>
      ) : null}
      {caveat ? <CardNote kind="warning">The development period points the other way: read the note below these cards.</CardNote> : null}
    </>
  );
}

/** How the latest close is formatted: the listing currency (StatusStrip.currency) and synthetic data. */
export interface CardMoney {
  /** RunHeader.status.currency (the card's own details.currency wins when present). */
  currency: string | null;
  synthetic: boolean;
}

/**
 * The latest-close card's value in the listing currency (lib/money.ts formatPrice), the same format
 * as every other price on the page; the server's display string when the raw value is missing.
 */
export function latestCloseText(card: Card, money: CardMoney): string {
  const raw = num(card.raw);
  if (raw === null) return card.value;
  const own = str(card.details?.currency);
  return formatPrice(raw, own ?? money.currency, { synthetic: money.synthetic });
}

/** KpiCard props for one overview card (backend strings unchanged; sub-parts on their own lines). */
export function overviewCardProps(card: Card, money?: CardMoney): KpiCardProps {
  const base = kpiFromCard(card);
  if (card.key === "latest_close" && money) base.value = latestCloseText(card, money);
  const details = card.details ?? {};
  let parts = subParts(card.sub);
  let footer: ReactNode = null;
  if (card.key === "forecast_interval") footer = intervalFooter(details);
  if (card.key === "regime") footer = regimeFooter(details, num(card.raw));
  if (card.key === "oos_performance") {
    footer = oosFooter(details);
    // The verdict and p-value are shown in the footer badge; do not repeat that sub-part.
    if (str(details.verdict)) parts = parts.filter((p) => !/^verdict:/i.test(p));
  }
  return { ...base, sub: parts.length > 0 ? parts.join("\n") : null, footer };
}

function pick(cards: Card[], keys: readonly string[]): Card[] {
  return keys.map((k) => cards.find((c) => c.key === k)).filter((c): c is Card => c !== undefined);
}

/**
 * Notes shown next to the cards: the server's callouts; an older server sends none, and then the
 * out-of-sample card's own caveat (details.caveat) is shown instead, so it is never lost.
 */
export function cardCallouts(cards: Card[], callouts: Message[] | undefined): Message[] {
  if (callouts !== undefined) return callouts;
  const caveat = str(cards.find((c) => c.key === "oos_performance")?.details?.caveat);
  return caveat ? [{ kind: "warning", title: "Read the out-of-sample card with care", text: caveat, extra: [] }] : [];
}

export interface CardCalloutsProps {
  cards: Card[];
  callouts: Message[] | undefined;
  horizon: number;
  onOpenForecasts: () => void;
  className?: string;
}

/**
 * The notes that belong next to the cards (e.g. development and holdout pointing in opposite
 * directions). Shown in both reading levels: under the cards in Detailed mode, on their own in
 * Simple mode, where the cards themselves are behind "Show full evidence".
 *
 * Simple mode keeps the development / holdout flip note visible but short and direction-neutral
 * (the glance's evidence card above names the specifics); Detailed mode shows the server's text.
 */
export function CardCallouts({ cards, callouts, horizon, onOpenForecasts, className }: CardCalloutsProps) {
  const { simple } = useViewMode();
  const oosCaveat = str(cards.find((c) => c.key === "oos_performance")?.details?.caveat);
  const notes = cardCallouts(cards, callouts);
  if (notes.length === 0) return null;
  return (
    <div className={["vw-stack ov-callouts", className].filter(Boolean).join(" ")}>
      {notes.map((m, i) => {
        const isFlip = oosCaveat !== null && textKey(m.text) === textKey(oosCaveat);
        const action = isFlip ? (
          <button type="button" className="btn btn--secondary btn--sm ov-callouts__action" onClick={onOpenForecasts}>
            {testResultsLabel(horizon)}
          </button>
        ) : null;
        if (isFlip && simple) {
          return (
            <Callout key={`${m.kind}-${i}`} kind={m.kind} title={COPY.flipTitle}>
              <p>{COPY.flipShort}</p>
              {action}
            </Callout>
          );
        }
        return (
          <Callout key={`${m.kind}-${i}`} message={m}>
            {action}
          </Callout>
        );
      })}
    </div>
  );
}

/** The one history value "At a glance" does not already show (the latest close and recent volatility are there). */
export const DIGEST_CARD_KEYS: readonly string[] = ["latest_return"];

/**
 * Simple mode's short form of the cards: only the latest daily return. The latest close and the
 * last-20-day volatility are already in "At a glance" (typical move, calculator and outlook card),
 * so they are not repeated here. The backend's display string, unchanged.
 */
export function HistoryDigest({ cards, isSynthetic }: { cards: Card[]; isSynthetic: boolean }) {
  const history = pick(cards, DIGEST_CARD_KEYS);
  if (history.length === 0) return null;
  const facts: Fact[] = history.map((c) => ({ label: c.label, value: c.value, provenance: c.provenance, tone: c.tone }));
  return (
    <FactList
      facts={facts}
      layout="grid"
      minColumn={180}
      synthetic={isSynthetic}
      label={isSynthetic ? "Simulated history, end-of-day" : "Observed history, end-of-day"}
      className="ov-history-digest"
    />
  );
}

export interface OverviewCardsProps {
  cards: Card[];
  callouts: Message[] | undefined;
  runId: string;
  isSynthetic: boolean;
  /** RunHeader.status.currency: the latest close is shown in it (like every other price). */
  currency?: string | null;
  horizon: number;
  onOpenForecasts: () => void;
}

export function OverviewCards({ cards, callouts, runId, isSynthetic, currency = null, horizon, onOpenForecasts }: OverviewCardsProps) {
  const money: CardMoney = { currency, synthetic: isSynthetic };
  const toProps = (card: Card): KpiCardProps => overviewCardProps(card, money);
  const history = pick(cards, HISTORY_CARD_KEYS);
  // A basic analysis: simple estimates computed without a model (never labelled as model outputs).
  const estimates = pick(cards, ESTIMATE_CARD_KEYS);
  const known = new Set([...HISTORY_CARD_KEYS, ...MODEL_CARD_KEYS, ...ESTIMATE_CARD_KEYS]);
  // Any card the backend adds later is shown with the model outputs rather than dropped.
  const model = [...pick(cards, MODEL_CARD_KEYS), ...cards.filter((c) => !known.has(c.key))];
  const regime = cards.find((c) => c.key === "regime");
  // A short-history analysis without regimes has a "Not included" card and no probability to explain.
  const disclaimer = regime && regime.raw !== null ? str(regime.details?.disclaimer) : null;

  return (
    <div className="ov-kpis">
      {history.length > 0 ? (
        <KpiGrid
          className="ov-kpis__group ov-kpis__group--history"
          items={history.map(toProps)}
          entranceKey={runId}
          label={isSynthetic ? "Simulated history (synthetic demo data, end-of-day)" : "Observed history (end-of-day)"}
          labelLevel={2}
          synthetic={isSynthetic}
        />
      ) : null}
      {estimates.length > 0 ? (
        <KpiGrid
          className="ov-kpis__group ov-kpis__group--estimates"
          items={estimates.map(toProps)}
          entranceKey={runId}
          indexOffset={history.length}
          label={
            isSynthetic
              ? "Simple estimates from the simulated history (no machine-learning model; not tested forecasts)"
              : "Simple estimates from the observed history (no machine-learning model; not tested forecasts)"
          }
          labelLevel={2}
          synthetic={isSynthetic}
        />
      ) : null}
      {model.length > 0 ? (
        <KpiGrid
          className="ov-kpis__group ov-kpis__group--model"
          items={model.map(toProps)}
          entranceKey={runId}
          indexOffset={history.length + estimates.length}
          label="Model outputs: forecast, interval, regime probability and out-of-sample performance"
          labelLevel={2}
          synthetic={isSynthetic}
        />
      ) : null}
      {cards.length === 0 ? <Callout kind="info">The server returned no summary cards for this run.</Callout> : null}

      <CardCallouts cards={cards} callouts={callouts} horizon={horizon} onOpenForecasts={onOpenForecasts} />

      {disclaimer || cards.length > 0 ? (
        <div className="ov-card-more">
          {disclaimer ? (
            <Disclosure
              summary="About the regime probability"
              variant="inline"
              leading={<ProvenanceMark kind="model_probability" synthetic={isSynthetic} glyphOnly />}
              className="ov-card-more__item"
            >
              <p className="vw-note">{disclaimer}</p>
            </Disclosure>
          ) : null}
          {cards.length > 0 ? (
            <Disclosure summary="What each card means" variant="inline" className="ov-card-more__item">
              <dl className="ov-card-help__list">
                {cards.map((c) => (
                  <div key={c.key} className="ov-card-help__item">
                    <dt>
                      <span className="ov-card-help__label">{c.label}</span>
                      <ProvenanceMark kind={c.provenance} synthetic={isSynthetic} />
                    </dt>
                    <dd>
                      {c.help ||
                        `No description was provided (${resolveProvenanceLabel(c.provenance, undefined, isSynthetic).toLowerCase()} value).`}
                    </dd>
                  </div>
                ))}
              </dl>
            </Disclosure>
          ) : null}
        </div>
      ) : null}
    </div>
  );
}
