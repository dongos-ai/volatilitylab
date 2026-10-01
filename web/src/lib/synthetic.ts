/**
 * Wording of the synthetic-data banner (pure; tested in tests/). The server's
 * RunHeader.synthetic_banner starts with the ALL-CAPS stamp used inside charts and exports
 * ("SYNTHETIC DEMO DATA — simulated prices, not real market data. Every number ... seeded with 7;
 * the label 'SPY' does not refer to the real security."). The page shows ONE sentence-case title
 * and, once, the server's remaining sentences (the seed and the label), never an ALL-CAPS string.
 */

export const SYNTHETIC_TITLE = "Synthetic demo data: simulated prices, not real market data.";

const key = (text: string): string => text.toLowerCase().replace(/[^\p{L}\p{N}]+/gu, "");

/** A run of two or more ALL-CAPS words (3+ letters each), e.g. "SYNTHETIC DEMO DATA". */
const CAPS_RUN = /\b[A-Z]{3,}(?:[\s ]+[A-Z]{3,})+\b/g;

/** Lower-cases ALL-CAPS phrases (single upper-case tokens such as tickers are kept). */
export function softenAllCaps(text: string): string {
  return text.replace(CAPS_RUN, (run, offset: number) => {
    const lower = run.toLowerCase();
    const atStart = text.slice(0, offset).trim() === "" || /[.!?:]\s*$/.test(text.slice(0, offset));
    return atStart ? lower.charAt(0).toUpperCase() + lower.slice(1) : lower;
  });
}

/** Sentences of a short text ("... data. Every number ..." -> two sentences). */
export function splitSentences(text: string): string[] {
  return text
    .split(/(?<=[.!?])\s+(?=[A-Z0-9"'“‘(])/u)
    .map((s) => s.trim())
    .filter((s) => s !== "");
}

/**
 * What the server's banner adds to SYNTHETIC_TITLE, in sentence case: the banner without the
 * sentence(s) that repeat the title (with or without the ALL-CAPS stamp). Null when it adds
 * nothing (or there is no banner).
 */
export function syntheticBannerDetail(serverBanner: string | null | undefined): string | null {
  if (!serverBanner) return null;
  const titleKey = key(SYNTHETIC_TITLE);
  const kept = splitSentences(serverBanner.trim())
    .filter((sentence) => {
      const k = key(sentence);
      if (k === "" || k === titleKey) return false;
      // "SYNTHETIC DEMO DATA — ..." or "SYNTHETIC DEMO DATA" alone: only the stamp or part of the title.
      const withoutStamp = key(sentence.replace(CAPS_RUN, ""));
      const stampOnly = /^[\s\p{P}\p{S}]*[A-Z]{3,}(?:[\s ]+[A-Z]{3,})+/u.test(sentence);
      return !(stampOnly && (withoutStamp === "" || titleKey.includes(withoutStamp)));
    })
    .map(softenAllCaps);
  const text = kept.join(" ").trim();
  return text === "" ? null : text;
}
