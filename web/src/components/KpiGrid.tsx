import type { CSSProperties, ReactNode } from "react";
import type { Card } from "../api/types";
import { KpiCard, kpiFromCard, type KpiCardProps } from "./KpiCard";

export interface KpiGridProps {
  /** Overview cards (Card[]) or explicit KpiCard props. */
  items: (Card | KpiCardProps)[];
  /** Staged entrance key (the run id): cards enter once per run, in order. */
  entranceKey?: string;
  /** Visible group label, e.g. "Observed history (end-of-day)". Rendered as a heading. */
  label?: ReactNode;
  /** Heading level of the group label (default 3). Card labels are one level below. */
  labelLevel?: 2 | 3;
  /** Minimum card width in px before the grid wraps (default 220). */
  minCardWidth?: number;
  /** Index offset for the stagger when several grids enter together. */
  indexOffset?: number;
  /** The cards derive from synthetic demo data (passed to every card unless it sets its own). */
  synthetic?: boolean;
  className?: string;
}

function isCard(item: Card | KpiCardProps): item is Card {
  return (item as Card).key !== undefined && (item as Card).badge !== undefined;
}

/** Responsive grid of KPI cards (one column on phones, as many as fit elsewhere). */
export function KpiGrid({ items, entranceKey, label, labelLevel = 3, minCardWidth = 220, indexOffset = 0, synthetic, className }: KpiGridProps) {
  const Heading = labelLevel === 2 ? "h2" : "h3";
  return (
    <div className={["kpi-group", className].filter(Boolean).join(" ")}>
      {label ? <Heading className="kpi-group__label">{label}</Heading> : null}
      <div className="kpi-grid" style={{ "--kpi-min": `${minCardWidth}px` } as CSSProperties}>
        {items.map((item, i) => {
          const props = isCard(item) ? kpiFromCard(item) : item;
          const key = isCard(item) ? item.key : `${props.label}-${i}`;
          return (
            <KpiCard
              key={key}
              headingLevel={label ? ((labelLevel + 1) as 3 | 4) : 3}
              synthetic={synthetic}
              {...props}
              index={indexOffset + i}
              entranceKey={entranceKey}
            />
          );
        })}
      </div>
    </div>
  );
}
