import type { ReactNode, Ref } from "react";
import { useAppState } from "../state/AppState";
import { lookupTerm } from "../lib/glossary";
import { Markdown } from "../lib/markdown";
import { Tooltip } from "./Tooltip";

export interface GlossaryTermProps {
  /** Glossary key (case-insensitive; aliases such as "DM" or "qlike" work). */
  term: string;
  /** Visible text (defaults to the term itself). */
  children?: ReactNode;
  /** Explicit definition (Markdown); overrides the Meta glossary lookup. */
  definition?: string;
}

/**
 * A technical term with its plain-language definition in a tooltip that opens on hover, focus
 * and tap, and closes with Esc. Unknown terms render as plain text (never an empty bubble).
 */
export function GlossaryTerm({ term, children, definition }: GlossaryTermProps) {
  const { meta } = useAppState();
  const entry: [string, string] | null =
    definition !== undefined ? [term, definition] : lookupTerm(meta.data?.glossary, term);
  const label = children ?? term;
  if (!entry) return <>{label}</>;
  const [name, text] = entry;
  return (
    <Tooltip
      content={
        <>
          <strong className="tooltip__title">{name}</strong>
          <Markdown source={text} className="tooltip__body" />
        </>
      }
      description={`${name}: ${text}`}
    >
      {(props) => (
        <button type="button" className="term" {...props} ref={props.ref as Ref<HTMLButtonElement>}>
          {label}
        </button>
      )}
    </Tooltip>
  );
}

export interface HelpTipProps {
  /** Help text (Markdown). Nothing renders when empty. */
  text: string | null | undefined;
  /** What the help is about, for the button's accessible name ("About Volatility target"). */
  label: string;
  className?: string;
}

/** A small "?" button with a help tooltip (hover, focus, tap; Esc closes). */
export function HelpTip({ text, label, className }: HelpTipProps) {
  if (!text) return null;
  return (
    <Tooltip content={<Markdown source={text} className="tooltip__body" />} description={text}>
      {(props) => (
        <button
          type="button"
          className={className ? `help-tip ${className}` : "help-tip"}
          aria-label={`About ${label}`}
          {...props}
          ref={props.ref as Ref<HTMLButtonElement>}
        >
          <svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true" focusable="false">
            <circle cx="8" cy="8" r="6.25" fill="none" stroke="currentColor" strokeWidth="1.5" />
            <path d="M6.3 6.3a1.8 1.8 0 1 1 2.5 1.65c-.48.2-.8.58-.8 1.08v.37" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
            <circle cx="8" cy="11.4" r="0.85" fill="currentColor" />
          </svg>
        </button>
      )}
    </Tooltip>
  );
}
