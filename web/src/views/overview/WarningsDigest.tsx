/**
 * Simple mode's short form of "Warnings and caveats": every non-empty group with its item count
 * and one fixed plain line (glanceModel.plainWarningLine, which names a negative result whenever
 * the group holds one), plus "Show full evidence", which switches to Detailed mode and lands on
 * the full grouped list (every item, unchanged). Nothing is dropped: the counts say how much more
 * there is, and negative results stay visible in short form.
 */
import type { WarningGroup } from "../../api/types";
import { ProvenanceMark, Section, ShowEvidenceButton } from "../../components";
import { fmtInt } from "../../lib/format";
import { warningDigest, warningTotal } from "./glance/glanceModel";

export interface WarningsDigestProps {
  groups: WarningGroup[];
  /** id of the Detailed-mode section holding every item (the "Show full evidence" target). */
  targetId: string;
}

export function WarningsDigest({ groups, targetId }: WarningsDigestProps) {
  const digest = warningDigest(groups);
  const total = warningTotal(groups);
  return (
    <Section
      title="Warnings and caveats"
      provenance="warning"
      subtitle={
        total > 0
          ? `Short form: one plain line per group. ${fmtInt(total)} ${total === 1 ? "item" : "items"} in all; negative results are listed, not hidden.`
          : undefined
      }
    >
      {digest.length === 0 ? (
        <p className="muted">No warnings were raised for this run.</p>
      ) : (
        <ul className="ov-warn-digest" role="list">
          {digest.map((d) => (
            <li key={d.group} className="ov-warn-digest__item">
              <p className="ov-warn-digest__head">
                <ProvenanceMark kind="warning" glyphOnly />
                <span className="ov-warn-digest__group">{d.group}</span>
                <span className="ov-warn-digest__count">
                  {fmtInt(d.count)} {d.count === 1 ? "item" : "items"}
                </span>
              </p>
              <p className="ov-warn-digest__first">{d.plain}</p>
            </li>
          ))}
        </ul>
      )}
      {total > 0 ? <ShowEvidenceButton label={`All ${fmtInt(total)} warnings and caveats`} targetId={targetId} /> : null}
    </Section>
  );
}
