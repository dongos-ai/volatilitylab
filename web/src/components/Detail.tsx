/**
 * Simple / Detailed content switches for view authors (see web/src/README.md, "Simple and
 * Detailed modes"):
 *
 *   <Detail label="Development period results">...</Detail>
 *     Detailed mode: the children (inside <div id class="detail-block">, the scroll target).
 *     Simple mode:   a compact "Show full evidence: Development period results" button that
 *                    switches to Detailed and scrolls to this block. Without `label`: nothing.
 *
 *   <ShowEvidenceButton label="..." targetId="..."/>   the same button on its own (Simple only)
 *   useViewMode()                                     { mode, simple, detailed, setMode, showEvidence }
 *
 * Nothing is removed in Detailed mode: it shows everything the views showed before Simple mode.
 */
import { useId, type ReactNode } from "react";
import { EVIDENCE_KEY_ATTR, useViewMode } from "../state/viewMode";
import { Icon } from "./Icon";

export { useViewMode } from "../state/viewMode";
export type { ViewModeApi } from "../state/viewMode";

export interface DetailProps {
  children: ReactNode;
  /**
   * What the hidden evidence is, in a few plain words ("Per-fold results"). In Simple mode it
   * becomes the button "Show full evidence: <label>". Omit it to show nothing in Simple mode.
   */
  label?: string;
  /**
   * id of the Detailed-mode wrapper, i.e. where "Show full evidence" scrolls to. Defaults to an
   * automatic id when `label` or `summary` is given. Pass your own to link to it from elsewhere.
   */
  id?: string;
  /** A short plain-language line shown in Simple mode above the button (e.g. the one-line result). */
  summary?: ReactNode;
  className?: string;
}

function autoTarget(raw: string): string {
  return `detail-${raw.replace(/[^a-zA-Z0-9_-]/g, "")}`;
}

/** Content for Detailed mode only (see the file comment). */
export function Detail({ children, label, id, summary, className }: DetailProps) {
  const { detailed } = useViewMode();
  const auto = useId();
  const needsTarget = Boolean(id || label || summary);
  const targetId = id ?? autoTarget(auto);

  if (detailed) {
    if (!needsTarget) return <>{children}</>;
    return (
      <div id={targetId} className={["detail-block", className].filter(Boolean).join(" ")}>
        {children}
      </div>
    );
  }
  if (!label && !summary) return null;
  return (
    <div className={["detail-more", className].filter(Boolean).join(" ")}>
      {summary ? <div className="detail-more__summary">{summary}</div> : null}
      {label ? <ShowEvidenceButton label={label} targetId={targetId} /> : null}
    </div>
  );
}

export interface ShowEvidenceButtonProps {
  /** Appended after "Show full evidence: ". Omit for just "Show full evidence". */
  label?: string;
  /** Element to scroll to (and focus the heading of) once Detailed mode has rendered it. */
  targetId?: string;
  /** Replace the whole button text. */
  children?: ReactNode;
  className?: string;
}

/**
 * "Show full evidence" (Simple mode only; renders nothing in Detailed mode): switches the whole
 * app to Detailed (the button says so: "(Detailed view)"), brings `targetId` into view, and
 * raises the notice whose "Back to the simple view" returns focus here (`data-evidence-key`).
 */
export function ShowEvidenceButton({ label, targetId, children, className }: ShowEvidenceButtonProps) {
  const { simple, showEvidence } = useViewMode();
  const auto = useId();
  if (!simple) return null;
  // Stable across the switch back to Simple (useId is not: a remounted button gets a new one).
  const key = targetId ? `target:${targetId}` : label ? `label:${label}` : `button:${auto}`;
  return (
    <button
      type="button"
      className={["evidence-btn", className].filter(Boolean).join(" ")}
      {...{ [EVIDENCE_KEY_ATTR]: key }}
      onClick={() => showEvidence(targetId, key)}
    >
      <Icon name="chevron-right" size={14} className="evidence-btn__icon" />
      <span>
        {children ?? (
          <>
            Show full evidence{label ? ": " : ""}
            {label ? <span className="evidence-btn__label">{label}</span> : null}
            <span className="evidence-btn__mode"> (Detailed view)</span>
          </>
        )}
      </span>
    </button>
  );
}

/** Content for Simple mode only (e.g. a plain restatement that Detailed mode shows in full elsewhere). */
export function SimpleOnly({ children }: { children: ReactNode }) {
  const { simple } = useViewMode();
  return simple ? <>{children}</> : null;
}
