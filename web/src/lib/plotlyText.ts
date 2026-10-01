/**
 * Plotly rich text (titles, subtitles) -> plain text lines for HTML captions. Pure: no DOM and no
 * innerHTML; the result is rendered as React text, so nothing in it is ever interpreted as markup.
 *
 * - `<br>` (any spelling: <br>, <br/>, <BR />) separates lines;
 * - every other tag (<b>, <i>, <sup>, <sub>, <span style=...>, <a ...>) is dropped, its text kept;
 * - character references (&amp; &lt; &#39; &#x2013; ...) are decoded;
 * - whitespace is collapsed and empty lines are removed.
 */

const NAMED_ENTITIES: Record<string, string> = {
  amp: "&",
  lt: "<",
  gt: ">",
  quot: '"',
  apos: "'",
  nbsp: " ",
  ndash: "–",
  mdash: "—",
  hellip: "…",
  middot: "·",
  times: "×",
  minus: "−",
  plusmn: "±",
  le: "≤",
  ge: "≥",
};

export function decodeEntities(text: string): string {
  return text.replace(/&(#[xX][0-9a-fA-F]{1,6}|#[0-9]{1,7}|[a-zA-Z]{2,8});/g, (match, body: string) => {
    if (body.startsWith("#")) {
      const hex = body[1] === "x" || body[1] === "X";
      const code = Number.parseInt(body.slice(hex ? 2 : 1), hex ? 16 : 10);
      if (!Number.isFinite(code) || code <= 0 || code > 0x10ffff || (code >= 0xd800 && code <= 0xdfff)) return match;
      return String.fromCodePoint(code);
    }
    return NAMED_ENTITIES[body.toLowerCase()] ?? match;
  });
}

/** Plain text lines of a Plotly rich-text string (see the module comment). */
export function plotlyTextLines(value: unknown): string[] {
  if (typeof value !== "string" && typeof value !== "number") return [];
  return String(value)
    .split(/<br\s*\/?>/i)
    .map((line) =>
      decodeEntities(line.replace(/<\/?[a-zA-Z][^<>]*>/g, ""))
        .replace(/\s+/g, " ")
        .trim(),
    )
    .filter((line) => line !== "");
}

/** Plotly rich text as one plain line (lines joined with a space). */
export function plotlyPlainText(value: unknown): string {
  return plotlyTextLines(value).join(" ");
}

/** The provenance glyphs the Python chart builders prefix to subtitle lines (coloured in SVG). */
const LEADING_GLYPH = /^[●○◉◎■◆◇▲]\s*/u;

/** A caption line without its leading provenance glyph (the glyph's colour does not survive). */
export function stripLeadingGlyph(line: string): string {
  return line.replace(LEADING_GLYPH, "");
}

/** Comparison key: case-, punctuation- and whitespace-insensitive. */
export function textKey(value: unknown): string {
  return plotlyPlainText(value)
    .toLowerCase()
    .replace(/[^\p{L}\p{N}]+/gu, "");
}
