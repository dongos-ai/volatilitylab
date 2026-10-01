/**
 * Plain-language definitions of the leading features (those whose permutation raised the holdout
 * QLIKE), each with its formula (Fira Code), lookback and the measured effect from the importance
 * table: mean increase, spread across repeats and relative increase, formatted like the table (a
 * change in loss, not a gain: no up/down icon unless the API marks the column as signed).
 */
import type { Cell, Column, ImportanceView, Table } from "../../api/types";
import { DirectionIcon, ProvenanceMark } from "../../components";
import { fmtInt, formatCell, toFiniteNumber } from "../../lib/format";

type Leading = ImportanceView["leading"][number];

/** Used only when the importance table lacks a column; same metadata as the API (unsigned, no "better"). */
const FALLBACK_COLUMNS: Record<string, Column> = {
  mean_increase: { key: "mean_increase", label: "Mean QLIKE increase", kind: "number", digits: 5 },
  std_increase: { key: "std_increase", label: "S.d. across repeats", kind: "number", digits: 5 },
  rel_increase_pct: { key: "rel_increase_pct", label: "Relative increase", kind: "percent_value", digits: 2 },
};

function columnOf(table: Table | null, key: string): Column {
  return table?.columns.find((c) => c.key === key) ?? (FALLBACK_COLUMNS[key] as Column);
}

function rowOf(table: Table | null, feature: string): Record<string, Cell> | null {
  return table?.rows.find((r) => r.feature === feature) ?? null;
}

function Figure({ value, column }: { value: Cell | undefined; column: Column }) {
  const f = formatCell(value, column);
  if (f.missing) {
    return (
      <>
        <span aria-hidden="true">n/a</span>
        <span className="visually-hidden">not available</span>
      </>
    );
  }
  return (
    <span className="imp-fig">
      {column.signed ? <DirectionIcon direction={f.direction} size={10} /> : null}
      <span>{f.text}</span>
    </span>
  );
}

export function LeadingFeatures({ leading, features }: { leading: Leading[]; features: Table | null }) {
  const meanCol = columnOf(features, "mean_increase");
  const sdCol = columnOf(features, "std_increase");
  const relCol = columnOf(features, "rel_increase_pct");
  return (
    <ol className="imp-leading" role="list">
      {leading.map((f, i) => {
        const row = rowOf(features, f.feature);
        const rank = toFiniteNumber(row?.rank) ?? i + 1;
        const mean = toFiniteNumber(f.mean_increase ?? row?.mean_increase);
        const sd = toFiniteNumber(row?.std_increase);
        // The same rule the backend uses for its noise caveat: spread at least as large as the mean.
        const noisy = mean !== null && sd !== null && sd >= mean;
        const lookback = toFiniteNumber(f.lookback);
        return (
          <li key={f.feature} className="imp-lead">
            <div className="imp-lead__id">
              <span className="imp-lead__rank">
                <span className="visually-hidden">Rank </span>
                {fmtInt(rank)}
              </span>
              <div className="imp-lead__names">
                <h3 className="imp-lead__name">{f.feature}</h3>
                {f.group ? <p className="imp-lead__group">{f.group} group</p> : null}
              </div>
            </div>
            <div className="imp-lead__body">
              <p className="imp-lead__desc">{f.description}</p>
              {f.formula ? (
                <p className="imp-lead__formula">
                  <span className="visually-hidden">Formula: </span>
                  <code>{f.formula}</code>
                </p>
              ) : null}
              <dl className="imp-lead__stats">
                <div>
                  <dt>Lookback</dt>
                  <dd>{lookback === null ? "n/a" : `${fmtInt(lookback)} trading days`}</dd>
                </div>
                <div>
                  <dt>{meanCol.label}</dt>
                  <dd>
                    <Figure value={f.mean_increase ?? row?.mean_increase} column={meanCol} />
                  </dd>
                </div>
                <div>
                  <dt>{sdCol.label}</dt>
                  <dd>
                    <Figure value={row?.std_increase} column={sdCol} />
                  </dd>
                </div>
                <div>
                  <dt>Rise relative to the unshuffled error score (QLIKE)</dt>
                  <dd>
                    <Figure value={row?.rel_increase_pct} column={relCol} />
                  </dd>
                </div>
              </dl>
              {noisy ? (
                <p className="imp-lead__noise">
                  <ProvenanceMark kind="warning" glyphOnly className="imp-lead__noise-mark" />
                  <span>
                    The spread across shuffling repeats is at least as large as the average effect, so this effect cannot be
                    told apart from shuffling noise.
                  </span>
                </p>
              ) : null}
            </div>
          </li>
        );
      })}
    </ol>
  );
}
