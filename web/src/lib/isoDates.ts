/**
 * ISO dates inside running text (pure; tested in tests/readability.test.ts). The text is split
 * into plain parts and dates so a renderer can keep each date on one line.
 */

const ISO_DATE = /\d{4}-\d{2}-\d{2}/g;

/** The text split into plain parts and ISO dates ("2024-09-16"), in order. */
export function splitIsoDates(text: string): { text: string; date: boolean }[] {
  const out: { text: string; date: boolean }[] = [];
  let last = 0;
  for (const m of text.matchAll(ISO_DATE)) {
    const at = m.index ?? 0;
    if (at > last) out.push({ text: text.slice(last, at), date: false });
    out.push({ text: m[0], date: true });
    last = at + m[0].length;
  }
  if (last < text.length) out.push({ text: text.slice(last), date: false });
  return out;
}
