import type { ReactNode } from "react";
import { Icon } from "./Icon";

export interface DisclosureProps {
  summary: ReactNode;
  children: ReactNode;
  defaultOpen?: boolean;
  /** Item count shown after the summary, e.g. warnings in a group. */
  count?: number;
  /** Optional leading element in the summary (icon or provenance mark). */
  leading?: ReactNode;
  className?: string;
  /** Visual weight: "panel" (bordered, default) or "inline" (text link style). */
  variant?: "panel" | "inline";
}

/** A native <details>/<summary> disclosure (keyboard and screen-reader support built in). */
export function Disclosure({ summary, children, defaultOpen = false, count, leading, className, variant = "panel" }: DisclosureProps) {
  return (
    <details className={["disclosure", `disclosure--${variant}`, className].filter(Boolean).join(" ")} open={defaultOpen || undefined}>
      <summary className="disclosure__summary">
        <Icon name="chevron-right" className="disclosure__chevron" />
        {leading ? <span className="disclosure__leading">{leading}</span> : null}
        <span className="disclosure__label">{summary}</span>
        {count !== undefined ? <span className="disclosure__count">{count}</span> : null}
      </summary>
      <div className="disclosure__body">{children}</div>
    </details>
  );
}
