import type { ReactNode } from "react";
import type { Card, Provenance, Tone } from "../api/types";
import { Tilt, clampEntranceMs, durationMs, staggerDelayMs, useEntrance, useEntranceOnce, useReducedMotion } from "../motion";
import { HelpTip } from "./GlossaryTerm";
import { ProvenanceMark } from "./ProvenanceMark";
import { ToneIcon } from "./ToneIcon";

export interface KpiCardProps {
  label: string;
  /** Display string (from the backend for overview cards); rendered unchanged. */
  value: string;
  sub?: string | null;
  help?: string | null;
  provenance?: Provenance | null;
  /** Override the provenance label (sentence case). */
  provenanceLabel?: string;
  /** The value derives from synthetic demo data: the mark says so (see ProvenanceMark). */
  synthetic?: boolean;
  tone?: Tone | null;
  /** Position in its group, for the staged entrance delay. */
  index?: number;
  /** Staged entrance plays once per key (pass the run id). Omit for no entrance. */
  entranceKey?: string;
  /** Long text values (e.g. a regime name) get a smaller, wrapping type size. Auto when omitted. */
  wrapValue?: boolean;
  /** Heading level of the card label (default 3; KpiGrid passes one below its group label). */
  headingLevel?: 3 | 4 | 5;
  /** Extra content under the sub-line (e.g. a caveat link). */
  footer?: ReactNode;
  className?: string;
}

/** Props for a KpiCard from an overview Card (value, sub, help, provenance, tone passed through). */
export function kpiFromCard(card: Card): KpiCardProps {
  return {
    label: card.label,
    value: card.value,
    sub: card.sub,
    help: card.help,
    provenance: card.provenance,
    tone: card.tone,
  };
}

const ENTRANCE_MS = clampEntranceMs(durationMs.view);

/**
 * A key figure: the only raised element of the interface. Depth tilt on hover (fine pointers,
 * no reduced motion) and a staged entrance once per run (320 ms, 60 ms stagger capped at 240 ms,
 * ends visible on a timer even if animation frames stop). The value is text-coloured by tone AND
 * carries a sign or icon, so meaning never depends on colour.
 */
export function KpiCard({
  label,
  value,
  sub,
  help,
  provenance,
  provenanceLabel,
  synthetic,
  tone,
  index = 0,
  entranceKey,
  wrapValue,
  footer,
  headingLevel = 3,
  className,
}: KpiCardProps) {
  const reduced = useReducedMotion();
  const play = useEntranceOnce(entranceKey) && !reduced;
  const entrance = useEntrance("rise", play, ENTRANCE_MS, staggerDelayMs(index, durationMs.stagger));
  const size = wrapValue ? "long" : value.length > 24 ? "xlong" : value.length > 10 ? "long" : "short";
  const toneClass = tone && tone !== "neutral" ? ` tone--${tone}` : "";
  const Heading = `h${headingLevel}` as "h3" | "h4" | "h5";
  return (
    <div className={["kpi", className].filter(Boolean).join(" ")} {...entrance}>
      <Tilt className={`kpi__surface${toneClass}`}>
        <div className="kpi__top">
          <Heading className="kpi__label">{label}</Heading>
          <HelpTip text={help} label={label} className="kpi__help" />
        </div>
        <p className={`kpi__value kpi__value--${size}`}>
          <ToneIcon tone={tone} value={value} size={size === "short" ? 18 : 14} />
          <span>{value}</span>
        </p>
        {sub ? <p className="kpi__sub">{sub}</p> : null}
        {provenance ? (
          <div className="kpi__prov">
            <ProvenanceMark kind={provenance} label={provenanceLabel} synthetic={synthetic} />
          </div>
        ) : null}
        {footer ? <div className="kpi__footer">{footer}</div> : null}
      </Tilt>
    </div>
  );
}
