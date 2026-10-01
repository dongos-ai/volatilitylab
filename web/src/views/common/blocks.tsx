/**
 * Small building blocks shared by the views so that the same kind of content looks the same in
 * every view: a ruled list of caveats (each with the caveat glyph, every item visible), the
 * one-line note for an empty or unavailable part of a section, and a finding with its label tag.
 */
import "./common.css";
import type { ReactNode } from "react";
import type { Provenance } from "../../api/types";
import { Markdown, ProvenanceMark } from "../../components";
import { softenAllCaps } from "../../lib/synthetic";
import { splitLabelPrefix } from "./text";

export interface CaveatListProps {
  /** Items as sent by the API (inline Markdown). Every item is shown. */
  items: string[];
  /** Mark of each item (default: the caveat triangle). */
  kind?: Provenance;
  /** Accessible name of the list. */
  label?: string;
  className?: string;
}

export function CaveatList({ items, kind = "warning", label, className }: CaveatListProps) {
  return (
    <ul className={["vw-caveats", className].filter(Boolean).join(" ")} aria-label={label}>
      {items.map((item, i) => (
        <li key={i} className="vw-caveats__item">
          <ProvenanceMark kind={kind} glyphOnly className="vw-caveats__mark" />
          <span className="vw-caveats__text">
            <Markdown source={item} inline />
          </span>
        </li>
      ))}
    </ul>
  );
}

/** "Nothing to show here" for an optional part of a section (a missing table, an empty list). */
export function EmptyNote({ children }: { children: ReactNode }) {
  return <p className="vw-empty">{children}</p>;
}

/**
 * A backend finding, with a leading bracketed label ("[SYNTHETIC DEMO DATA] ...") shown as a tag in
 * sentence case. The words and numbers are unchanged; only an upper-case stamp is shown in
 * sentence case (lib/synthetic softenAllCaps).
 */
export function LabelledText({ text }: { text: string }) {
  const { label, rest } = splitLabelPrefix(text);
  if (!label) return <>{softenAllCaps(text)}</>;
  return (
    <>
      <span className="vw-tag">{label}</span> {softenAllCaps(rest)}
    </>
  );
}
