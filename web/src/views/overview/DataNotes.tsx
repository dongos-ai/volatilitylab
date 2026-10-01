/**
 * Data notes: the price-adjustment convention, what was loaded, and the data-quality table. The
 * synthetic-data stamp inside these notes ("SYNTHETIC DEMO DATA") is shown in sentence case; the
 * words are unchanged.
 */
import type { ReactNode } from "react";
import type { OverviewView, Provenance } from "../../api/types";
import { MetricTable, Section } from "../../components";
import { softenAllCaps } from "../../lib/synthetic";

const HASH = /\b[0-9a-f]{32,64}\b/gi;

/** Text with long hexadecimal hashes set in the code face (they wrap anywhere at phone width). */
export function WithHashes({ text }: { text: string }) {
  const out: ReactNode[] = [];
  let last = 0;
  for (const m of text.matchAll(HASH)) {
    const start = m.index ?? 0;
    if (start > last) out.push(text.slice(last, start));
    out.push(
      <code key={start} className="ov-hash">
        {m[0]}
      </code>,
    );
    last = start + m[0].length;
  }
  if (last < text.length) out.push(text.slice(last));
  return <>{out}</>;
}

export function DataNotes({ notes, observed, synthetic }: { notes: OverviewView["data_notes"]; observed: Provenance; synthetic: boolean }) {
  return (
    <Section
      title="Data notes and adjustment convention"
      provenance={observed}
      synthetic={synthetic}
      subtitle="How prices were adjusted, what was loaded, and any data-quality issues found while cleaning."
    >
      <div className="ov-data">
        <div className="ov-data__block">
          <h3 className="vw-subhead">Adjustment convention</h3>
          <p className="vw-note">{softenAllCaps(notes.adjustment)}</p>
        </div>
        {notes.notes.length > 0 ? (
          <div className="ov-data__block">
            <h3 className="vw-subhead">What was loaded</h3>
            <ul className="ov-bullets">
              {notes.notes.map((n, i) => (
                <li key={i}>
                  <WithHashes text={softenAllCaps(n)} />
                </li>
              ))}
            </ul>
          </div>
        ) : null}
      </div>
      <MetricTable table={notes.quality} showTitle synthetic={synthetic} emptyText="No data-quality issues to list." />
    </Section>
  );
}
