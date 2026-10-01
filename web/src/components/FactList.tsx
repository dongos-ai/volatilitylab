import type { CSSProperties } from "react";
import type { Fact, Provenance } from "../api/types";
import { HelpTip } from "./GlossaryTerm";
import { ProvenanceMark } from "./ProvenanceMark";
import { ToneIcon } from "./ToneIcon";

export interface FactListProps {
  facts: Fact[];
  /** "grid" lays facts out in responsive columns; "rows" is a two-column label/value list. */
  layout?: "grid" | "rows";
  /** Minimum column width for the grid layout (px). */
  minColumn?: number;
  className?: string;
  /** Accessible label for the list (e.g. "Latest forecast facts"). */
  label?: string;
  /**
   * The facts derive from synthetic demo data: every provenance mark (glyph-only here, so this is
   * what screen readers hear) says so, e.g. "Simulated" instead of "Observed".
   */
  synthetic?: boolean;
  /**
   * Label override for the facts' provenance marks: one string for all, or per fact (return
   * undefined to keep the default). Wins over `synthetic`.
   */
  provenanceLabel?: string | ((fact: Fact, kind: Provenance) => string | undefined);
}

/**
 * Labelled values (a fact sheet) as a <dl>. Values are the backend's display strings, shown
 * unchanged with tabular figures; tone adds an icon, provenance a glyph-only mark whose label is
 * read to screen readers (pass `synthetic` on synthetic runs), help a tooltip.
 */
export function FactList({ facts, layout = "grid", minColumn = 200, className, label, synthetic = false, provenanceLabel }: FactListProps) {
  return (
    <dl
      className={["facts", `facts--${layout}`, className].filter(Boolean).join(" ")}
      style={layout === "grid" ? ({ "--facts-min": `${minColumn}px` } as CSSProperties) : undefined}
      aria-label={label}
    >
      {facts.map((f, i) => (
        <div key={`${f.label}-${i}`} className={`facts__item${f.tone && f.tone !== "neutral" ? ` tone--${f.tone}` : ""}`}>
          <dt className="facts__label">
            <span>{f.label}</span>
            {f.provenance ? (
              <ProvenanceMark
                kind={f.provenance}
                glyphOnly
                synthetic={synthetic}
                label={typeof provenanceLabel === "function" ? provenanceLabel(f, f.provenance) : provenanceLabel}
              />
            ) : null}
            <HelpTip text={f.help} label={f.label} />
          </dt>
          <dd className="facts__value">
            <ToneIcon tone={f.tone} value={f.value} />
            <span>{f.value}</span>
          </dd>
          {f.sub ? <dd className="facts__sub">{f.sub}</dd> : null}
        </div>
      ))}
    </dl>
  );
}
