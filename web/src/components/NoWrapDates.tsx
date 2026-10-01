/**
 * Plain text from the API with every ISO date ("2024-09-16") kept on one line, so a sentence
 * never breaks a date at its hyphen ("2024-" / "09-16"). The text itself is unchanged.
 */
import type { ReactNode } from "react";
import { splitIsoDates } from "../lib/isoDates";

export { splitIsoDates };

/** `text` with its ISO dates wrapped in `<span class="nowrap">`. */
export function NoWrapDates({ text }: { text: string | null | undefined }): ReactNode {
  const source = text ?? "";
  const parts = splitIsoDates(source);
  if (!parts.some((p) => p.date)) return source;
  return parts.map((p, i) =>
    p.date ? (
      <span key={i} className="nowrap">
        {p.text}
      </span>
    ) : (
      p.text
    ),
  );
}
