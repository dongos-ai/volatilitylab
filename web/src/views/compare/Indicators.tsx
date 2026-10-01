/**
 * Small, static indicators of the compare view. Each one repeats what its text already says
 * (never colour or shape alone), so they are hidden from screen readers. Nothing animates.
 */
import type { EvidenceGrade, WatchlistRow } from "../../api/types";
import { Icon, ProvenanceMark } from "../../components";
import { gradeStyle } from "../overview/glance/glanceModel";
import { LEVEL_THRESHOLDS, percentileMarker, type RowStatusView } from "./compareModel";

/**
 * Where the forecast sits in the stock's own history: a 0-100 track with ticks at the level
 * thresholds (25, 75, 90) and a marker at the forecast's percentile.
 */
export function LevelBar({ percentile }: { percentile: number | null }) {
  const at = percentileMarker(percentile);
  if (at === null) return null;
  return (
    <span className="cmp-level" aria-hidden="true">
      <span className="cmp-level__track">
        {LEVEL_THRESHOLDS.map((t) => (
          <span key={t} className="cmp-level__tick" style={{ left: `${t}%` }} />
        ))}
        <span className="cmp-level__marker" style={{ left: `${at}%` }} />
      </span>
    </span>
  );
}

/**
 * The evidence grade's icon, the same one as on the glance card and in the "In short" badges
 * (glanceModel GRADE_STYLE: stronger check, mixed dash, weak cross, not available info). Not a
 * strength meter: weak evidence means the model did worse, so it never reads as partial strength.
 */
export function GradeIcon({ grade }: { grade: EvidenceGrade | null }) {
  const style = gradeStyle(grade ?? "unavailable");
  return <Icon name={style.icon} size={14} className={`cmp-grade cmp-grade--${style.tone}`} />;
}

const STATUS_ICON = { waiting: "clock", running: "play", done: "check", failed: "error" } as const;

/** Per-row status: icon + words (+ a mini progress bar while running). */
export function RowStatusBadge({ status }: { status: RowStatusView }) {
  return (
    <span className={`cmp-status cmp-status--${status.tone}`}>
      <Icon name={STATUS_ICON[status.tone]} size={14} />
      <span>{status.label}</span>
      {status.tone === "running" && status.pct !== null ? (
        <span className="cmp-status__bar" aria-hidden="true">
          <span className="cmp-status__fill" style={{ transform: `scaleX(${status.pct / 100})` }} />
        </span>
      ) : null}
    </span>
  );
}

/**
 * The row's data source: "Simulated" in words on synthetic rows (the numbers say nothing about
 * the real stock); market rows carry the observed glyph with its name for screen readers.
 */
export function DataMark({ row }: { row: Pick<WatchlistRow, "is_synthetic"> }) {
  return row.is_synthetic ? (
    <ProvenanceMark kind="simulated" label="Simulated" className="cmp-datamark" />
  ) : (
    <ProvenanceMark kind="observed" label="Market data" glyphOnly className="cmp-datamark" />
  );
}
