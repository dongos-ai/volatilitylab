import type { WarningGroup } from "../api/types";
import { Markdown } from "../lib/markdown";
import { Disclosure } from "./Disclosure";
import { ProvenanceMark } from "./ProvenanceMark";

export interface WarningGroupsProps {
  groups: WarningGroup[];
  /** Groups open by default (the old UI opened "Model performance"). */
  defaultOpen?: string[];
}

/**
 * Warnings and caveats grouped by what they concern. Every item is listed (negative results are
 * not hidden); empty groups are named in one closing line so their absence is explicit too.
 */
export function WarningGroups({ groups, defaultOpen = ["Model performance"] }: WarningGroupsProps) {
  const filled = groups.filter((g) => g.items.length > 0);
  const empty = groups.filter((g) => g.items.length === 0).map((g) => g.group);
  return (
    <div className="warning-groups">
      {filled.length === 0 ? <p className="muted">No warnings were raised for this run.</p> : null}
      {filled.map((g) => (
        <Disclosure
          key={g.group}
          summary={g.group}
          count={g.items.length}
          leading={<ProvenanceMark kind="warning" glyphOnly />}
          defaultOpen={defaultOpen.includes(g.group)}
        >
          <ul className="warning-groups__list">
            {g.items.map((item, i) => (
              <li key={i}>
                <Markdown source={item} inline />
              </li>
            ))}
          </ul>
        </Disclosure>
      ))}
      {empty.length > 0 ? <p className="warning-groups__empty">No items in: {empty.join(", ")}.</p> : null}
    </div>
  );
}
