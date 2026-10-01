/**
 * The "In short" block at the top of every run view: two to four short plain-English sentences,
 * optionally a few key numbers and the evidence grade, shown in BOTH reading modes (Simple and
 * Detailed). Everything in it comes from the API (the view payload or the run's glance): numbers
 * are the pipeline's values, formatted for display only. It never says buy, sell or hold.
 *
 * In Simple mode a last line says what the simple view shows and offers the full evidence.
 *
 * `callout` sits right under the heading, before the sentences: the analysis-tier callout of a
 * short-history or basic analysis (common/tier.tsx ViewTierCallout), so the tier is stated first
 * wherever a view summarises results, in both reading modes.
 */
import "./common.css";
import type { ReactNode } from "react";
import type { EvidenceGrade, Provenance } from "../../api/types";
import { HelpTip, Icon, ProvenanceMark, ShowEvidenceButton, SimpleOnly } from "../../components";
import { evidenceStyle } from "./summaryText";

/** One summary sentence, led by the provenance glyph of the values it quotes (if any). */
export interface SummaryPoint {
  kind?: Provenance | null;
  content: ReactNode;
}

export interface SummaryNumber {
  label: string;
  /** Display string (already formatted). */
  value: ReactNode;
  sub?: ReactNode;
  help?: string | null;
  provenance?: Provenance | null;
}

export interface ViewSummaryProps {
  /** id of the block (the heading gets `${id}-title`). */
  id: string;
  title?: string;
  /** Provenance of the numbers in the block (a mark next to the heading). */
  provenance?: Provenance | null;
  synthetic?: boolean;
  /** Short plain sentences, one per item (keep to four); null items are skipped. */
  points: (SummaryPoint | null | false | undefined)[];
  /** Key numbers (keep to four). */
  numbers?: SummaryNumber[];
  /** Accessible name of the numbers list. */
  numbersLabel?: string;
  /** Extra content under the sentences (e.g. an evidence line or a caution). */
  children?: ReactNode;
  /** Shown first, under the heading: the analysis-tier callout (null for a full analysis). */
  callout?: ReactNode;
  /** What the Simple view leaves out, in a few words ("the development period, folds and tables"). */
  simpleNote?: string;
  /**
   * Show the Simple-mode line ("Simple view: ... Show full evidence"). Default true; turn it off
   * when a "Show full evidence" stand-in follows the summary directly.
   */
  modeNote?: boolean;
}

export function ViewSummary({
  id,
  title = "In short",
  provenance,
  synthetic,
  points,
  numbers,
  numbersLabel,
  children,
  callout,
  simpleNote,
  modeNote = true,
}: ViewSummaryProps) {
  const headingId = `${id}-title`;
  const shown = points.filter((p): p is SummaryPoint => Boolean(p));
  return (
    <section id={id} className="vw-summary" aria-labelledby={headingId}>
      <h2 id={headingId} className="vw-summary__title">
        {title}
        {provenance ? (
          <>
            {" "}
            <ProvenanceMark kind={provenance} synthetic={synthetic} className="vw-summary__prov" />
          </>
        ) : null}
      </h2>
      {callout ?? null}
      {shown.length > 0 ? (
        <ul className="vw-summary__points" role="list">
          {shown.map((p, i) => (
            <li key={i} className="vw-summary__point">
              {p.kind ? (
                <ProvenanceMark kind={p.kind} synthetic={synthetic} glyphOnly className="vw-summary__mark" />
              ) : (
                <span className="vw-summary__mark vw-summary__mark--none" aria-hidden="true" />
              )}
              <span className="vw-summary__text">{p.content}</span>
            </li>
          ))}
        </ul>
      ) : null}
      {children}
      {numbers && numbers.length > 0 ? (
        <dl className="vw-summary__numbers" aria-label={numbersLabel}>
          {numbers.map((n, i) => (
            <div key={`${n.label}-${i}`} className="vw-summary__number">
              <dt>
                <span>{n.label}</span>
                {n.provenance ? <ProvenanceMark kind={n.provenance} synthetic={synthetic} glyphOnly /> : null}
                <HelpTip text={n.help} label={n.label} />
              </dt>
              <dd className="vw-summary__value">{n.value}</dd>
              {n.sub ? <dd className="vw-summary__sub">{n.sub}</dd> : null}
            </div>
          ))}
        </dl>
      ) : null}
      {modeNote ? (
        <SimpleOnly>
          <div className="vw-summary__mode">
            <p>
              Simple view: the summary, the key charts and the main caveats.
              {simpleNote ? ` The full evidence adds ${simpleNote}.` : null}
            </p>
            <ShowEvidenceButton targetId={id} />
          </div>
        </SimpleOnly>
      ) : null}
    </section>
  );
}

/** The strength of the out-of-sample evidence: icon + label (never colour alone). */
export function EvidenceBadge({ grade, label }: { grade: EvidenceGrade; label: string }) {
  const style = evidenceStyle(grade);
  return (
    <span className={`vw-evidence vw-evidence--${style.tone}`}>
      <Icon name={style.icon} size={16} className="vw-evidence__icon" />
      <span>{label}</span>
    </span>
  );
}

/** One summary sentence led by a short bold phrase ("Main result: ..."). */
export function Lead({ label, children }: { label: string; children: ReactNode }) {
  return (
    <>
      <strong className="vw-summary__lead">{label}</strong> {children}
    </>
  );
}
