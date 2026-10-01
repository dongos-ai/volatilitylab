import { useId, type ReactNode } from "react";
import type { Provenance } from "../api/types";
import { Reveal } from "../motion";
import { ProvenanceMark } from "./ProvenanceMark";

export interface SectionProps {
  title: ReactNode;
  /** Heading level: 2 for view sections (default), 3 for sub-sections. */
  level?: 2 | 3;
  /** Provenance of the section's values, shown next to the title. */
  provenance?: Provenance | null;
  /** Override the provenance label (e.g. "Simulated" for synthetic observed data). */
  provenanceLabel?: string;
  /** The section's values derive from synthetic demo data: the mark says so (see ProvenanceMark). */
  synthetic?: boolean;
  /** One line under the title: what the section measures and over which period. */
  subtitle?: ReactNode;
  /** Controls at the right of the heading (e.g. a horizon switch). */
  actions?: ReactNode;
  id?: string;
  className?: string;
  /** Scroll reveal of the header (default true; off under reduced motion). */
  reveal?: boolean;
  children?: ReactNode;
}

/**
 * A titled region of a view. Only the header takes part in the scroll reveal; the content
 * (numbers, tables, charts) is always rendered in place, never animated.
 */
export function Section({
  title,
  level = 2,
  provenance,
  provenanceLabel,
  synthetic,
  subtitle,
  actions,
  id,
  className,
  reveal = true,
  children,
}: SectionProps) {
  const autoId = useId();
  const headingId = `${id ?? autoId}-title`;
  const Heading = level === 2 ? "h2" : "h3";
  const head = (
    <div className="section__head">
      <div className="section__titles">
        <Heading id={headingId} className="section__title">
          {title}
          {provenance ? (
            <>
              {" "}
              <ProvenanceMark kind={provenance} label={provenanceLabel} synthetic={synthetic} className="section__prov" />
            </>
          ) : null}
        </Heading>
        {subtitle ? <p className="section__subtitle">{subtitle}</p> : null}
      </div>
      {actions ? <div className="section__actions">{actions}</div> : null}
    </div>
  );
  return (
    <section id={id} className={["section", `section--l${level}`, className].filter(Boolean).join(" ")} aria-labelledby={headingId}>
      {reveal ? <Reveal>{head}</Reveal> : head}
      {children !== undefined && children !== null ? <div className="section__body">{children}</div> : null}
    </section>
  );
}
