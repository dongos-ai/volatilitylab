/** Documentation files (present or missing in this checkout) and the searchable glossary. */
import { useId, useMemo, useState } from "react";
import type { NotesView } from "../../api/types";
import { Icon, Section } from "../../components";
import { fmtInt } from "../../lib/format";
import { EmptyNote } from "../common/blocks";

export function Docs({ id, docs }: { id: string; docs: NotesView["docs"] }) {
  const missing = docs.filter((d) => !d.present).length;
  return (
    <Section
      id={id}
      title="Documentation"
      subtitle={
        missing > 0
          ? `Project documents, as files in the project folder. ${fmtInt(missing)} of ${fmtInt(docs.length)} are not in this checkout.`
          : "Project documents, as files in the project folder."
      }
    >
      {docs.length === 0 ? (
        <EmptyNote>No documents are listed.</EmptyNote>
      ) : (
        <ul className="nt-docs" role="list">
          {docs.map((d) => (
            <li key={d.path} className={`nt-docs__item${d.present ? "" : " is-missing"}`}>
              <span className={`nt-docs__status nt-docs__status--${d.present ? "present" : "missing"}`}>
                <Icon name={d.present ? "check" : "warning"} />
                {d.present ? "Present" : "Not in this checkout"}
              </span>
              <span className="nt-docs__path">{d.path}</span>
              <span className="nt-docs__label">{d.label}</span>
            </li>
          ))}
        </ul>
      )}
    </Section>
  );
}

const normalise = (s: string): string => s.toLowerCase().normalize("NFKD").replace(/[\u0300-\u036f]/g, "");

export function Glossary({ id, entries }: { id: string; entries: NotesView["glossary"] }) {
  const [query, setQuery] = useState("");
  const inputId = useId();
  const countId = useId();
  const q = normalise(query.trim());
  // Terms that match come first (in glossary order), then entries whose definition mentions the text.
  const shown = useMemo(() => {
    if (q === "") return entries;
    const byTerm = entries.filter((e) => normalise(e.term).includes(q));
    const byDefinition = entries.filter((e) => !normalise(e.term).includes(q) && normalise(e.definition).includes(q));
    return [...byTerm, ...byDefinition];
  }, [entries, q]);
  const total = entries.length;
  const count =
    q === ""
      ? `${fmtInt(total)} terms`
      : shown.length === 0
        ? `No term matches “${query.trim()}”`
        : `${fmtInt(shown.length)} of ${fmtInt(total)} terms match “${query.trim()}”`;

  return (
    <Section
      id={id}
      title="Glossary"
      subtitle="Plain-language definitions of the terms used across VolatilityLab. The same text appears in the tooltips of the views."
    >
      <div className="nt-glossary-search" role="search" aria-label="Glossary">
        <label htmlFor={inputId} className="field__label">
          Search terms and definitions
        </label>
        <div className="nt-search">
          <Icon name="search" className="nt-search__icon" />
          <input
            id={inputId}
            type="search"
            className="input nt-search__input"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Escape" && query !== "") {
                e.preventDefault();
                setQuery("");
              }
            }}
            placeholder="For example QLIKE, drawdown or holdout"
            autoComplete="off"
            spellCheck={false}
            aria-describedby={countId}
          />
        </div>
        <p id={countId} className="nt-glossary-search__count" aria-live="polite">
          {count}
        </p>
      </div>
      {shown.length === 0 ? (
        <EmptyNote>Nothing in the glossary contains that text. Try a shorter word, or clear the search to see every term.</EmptyNote>
      ) : (
        <dl className="nt-glossary">
          {shown.map((e) => (
            <div key={e.term} className="nt-glossary__item">
              <dt>{e.term}</dt>
              <dd>{e.definition}</dd>
            </div>
          ))}
        </dl>
      )}
    </Section>
  );
}
