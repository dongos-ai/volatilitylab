/**
 * Where a value comes from, encoded by glyph + sentence-case label + colour (never colour alone):
 *
 *   observed ● disc · forecast ○ ring · out-of-sample ◎ ring-dot · simulated ■ square ·
 *   model probability ◆ diamond · retrospective ◇ open diamond · caveat ▲ triangle
 *
 * Glyph and colour come from tokens.provenance. The label is always text-coloured (violet is a
 * marks-only colour), so contrast holds for every kind.
 *
 * Labels are plain words first: out-of-sample values read "Tested on unseen data", and the
 * tooltip keeps the technical term ("out-of-sample"). PLAIN_LABELS / PLAIN_MEANINGS override the
 * token text for display only; the kind names and colours are unchanged.
 */
import type { CSSProperties, Ref } from "react";
import type { Provenance } from "../api/types";
import { provenance as PROVENANCE, type ProvenanceGlyph } from "../tokens";
import { Tooltip } from "./Tooltip";

export function ProvenanceGlyphSvg({ glyph, size = 10 }: { glyph: ProvenanceGlyph; size?: number }) {
  const common = { width: size, height: size, viewBox: "0 0 10 10", "aria-hidden": true as const, focusable: "false" as const };
  switch (glyph) {
    case "disc":
      return (
        <svg {...common}>
          <circle cx="5" cy="5" r="4" fill="currentColor" />
        </svg>
      );
    case "ring":
      return (
        <svg {...common}>
          <circle cx="5" cy="5" r="3.6" fill="none" stroke="currentColor" strokeWidth="1.6" />
        </svg>
      );
    case "ring-dot":
      return (
        <svg {...common}>
          <circle cx="5" cy="5" r="3.9" fill="none" stroke="currentColor" strokeWidth="1.3" />
          <circle cx="5" cy="5" r="1.5" fill="currentColor" />
        </svg>
      );
    case "square":
      return (
        <svg {...common}>
          <rect x="1.2" y="1.2" width="7.6" height="7.6" rx="0.8" fill="currentColor" />
        </svg>
      );
    case "diamond":
      return (
        <svg {...common}>
          <path d="M5 0.6 9.4 5 5 9.4 0.6 5Z" fill="currentColor" />
        </svg>
      );
    case "diamond-open":
      return (
        <svg {...common}>
          <path d="M5 1.2 8.8 5 5 8.8 1.2 5Z" fill="none" stroke="currentColor" strokeWidth="1.4" strokeLinejoin="round" />
        </svg>
      );
    case "triangle":
      return (
        <svg {...common}>
          <path d="M5 0.9 9.5 9H0.5Z" fill="currentColor" />
        </svg>
      );
  }
}

export interface ProvenanceMarkProps {
  kind: Provenance;
  /** Override the label (e.g. "Simulated" on synthetic observed series). Sentence case. */
  label?: string;
  /**
   * The value derives from synthetic demo data. The glyph keeps its meaning (a disc is still a
   * reported series, a ring-dot still an out-of-sample score), but the label, shown or read to
   * screen readers, says the data were simulated (see syntheticProvenanceLabel). An explicit
   * `label` wins.
   */
  synthetic?: boolean;
  /** Hide the text label (glyph only). The meaning stays available to screen readers. */
  glyphOnly?: boolean;
  size?: "sm" | "md";
  /**
   * Make the mark a focusable button whose tooltip explains the provenance. Off by default (so
   * pages do not fill with tab stops); the ProvenanceLegend lists every meaning for keyboard users.
   */
  interactive?: boolean;
  className?: string;
}

/** Display labels that differ from design/tokens.json (plain words first). */
export const PLAIN_LABELS: Readonly<Partial<Record<Provenance, string>>> = {
  out_of_sample: "Tested on unseen data",
};

/** Tooltip meanings that differ from design/tokens.json (they name the technical term). */
export const PLAIN_MEANINGS: Readonly<Partial<Record<Provenance, string>>> = {
  out_of_sample: "Out-of-sample: historical forecasts scored against outcomes the model had not seen when it made them.",
};

export function provenanceLabel(kind: Provenance): string {
  return PLAIN_LABELS[kind] ?? PROVENANCE[kind]?.label ?? kind;
}

/** Plain-language meaning of a provenance kind (the tooltip and legend text). */
export function provenanceMeaning(kind: Provenance): string {
  return PLAIN_MEANINGS[kind] ?? PROVENANCE[kind]?.meaning ?? "";
}

/**
 * Label of a provenance kind for a value that derives from synthetic demo data, or undefined when
 * the default label is already right ("Simulated", "Caveat"). Observed -> "Simulated";
 * out-of-sample, forecast, model probability and retrospective keep their kind and add
 * ", simulated data" (the wording the views use).
 */
export function syntheticProvenanceLabel(kind: Provenance): string | undefined {
  switch (kind) {
    case "observed":
      return "Simulated";
    case "out_of_sample":
      return "Tested on unseen simulated data";
    case "forecast":
      return "Forecast, simulated data";
    case "model_probability":
      return "Model probability, simulated data";
    case "retrospective":
      return "Retrospective, simulated data";
    default:
      return undefined;
  }
}

/** The label a mark shows: explicit label, else the synthetic wording, else the token label. */
export function resolveProvenanceLabel(kind: Provenance, label?: string, synthetic?: boolean): string {
  return label ?? (synthetic ? syntheticProvenanceLabel(kind) : undefined) ?? provenanceLabel(kind);
}

export function ProvenanceMark({ kind, label, synthetic = false, glyphOnly = false, size = "sm", interactive = false, className }: ProvenanceMarkProps) {
  const spec = PROVENANCE[kind];
  if (!spec) return null;
  const text = resolveProvenanceLabel(kind, label, synthetic);
  const classes = ["prov", `prov--${kind.replace(/_/g, "-")}`, `prov--${size}`, glyphOnly ? "prov--glyph" : "", className]
    .filter(Boolean)
    .join(" ");
  const style = { "--prov-color": `var(--prov-${kind.replace(/_/g, "-")})` } as CSSProperties;
  const body = (
    <>
      <span className="prov__glyph">
        <ProvenanceGlyphSvg glyph={spec.glyph} size={size === "md" ? 12 : 10} />
      </span>
      {glyphOnly ? <span className="visually-hidden">{text}</span> : <span className="prov__label">{text}</span>}
    </>
  );
  const meaning = provenanceMeaning(kind);
  const tip = (
    <>
      <strong>{text}.</strong> {meaning}
    </>
  );
  return (
    <Tooltip content={tip} description={`${text}: ${meaning}`} toggleOnClick={interactive} describe={interactive}>
      {(props) =>
        interactive ? (
          <button type="button" className={`${classes} prov--interactive`} style={style} {...props} ref={props.ref as Ref<HTMLButtonElement>}>
            {body}
          </button>
        ) : (
          <span
            className={classes}
            style={style}
            ref={props.ref as Ref<HTMLSpanElement>}
            onMouseEnter={props.onMouseEnter}
            onMouseLeave={props.onMouseLeave}
          >
            {body}
          </span>
        )
      }
    </Tooltip>
  );
}

/** The key to all provenance marks (for keyboard and screen-reader users, and the gallery). */
export function ProvenanceLegend({ kinds }: { kinds?: Provenance[] }) {
  const list = kinds ?? (Object.keys(PROVENANCE) as Provenance[]);
  return (
    <dl className="prov-legend">
      {list.map((kind) => (
        <div key={kind} className="prov-legend__row">
          <dt>
            <ProvenanceMark kind={kind} />
          </dt>
          <dd>{provenanceMeaning(kind)}</dd>
        </div>
      ))}
    </dl>
  );
}
