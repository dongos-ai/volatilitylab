/**
 * Glossary lookups over Meta.glossary (plain-language definitions from the backend).
 * Case-insensitive, with the aliases the old UI accepted ("qlike", "DM", "sharpe", ...).
 */

const ALIASES: Readonly<Record<string, string>> = {
  "realized volatility": "Realised volatility",
  annualization: "Annualisation",
  dm: "Diebold-Mariano test",
  "diebold-mariano": "Diebold-Mariano test",
  gmm: "Gaussian mixture model",
  sharpe: "Sharpe ratio",
  sortino: "Sortino ratio",
  calmar: "Calmar ratio",
  es: "Expected shortfall",
  bps: "Basis points",
  "permutation importance": "Block permutation importance",
  interval: "Prediction interval",
  dev: "Development period",
};

/** The glossary entry for `term` as [canonical term, definition], or null. */
export function lookupTerm(glossary: Record<string, string> | undefined, term: string): [string, string] | null {
  if (!glossary) return null;
  const wanted = term.trim().toLowerCase();
  const keys = Object.keys(glossary);
  const find = (needle: string): [string, string] | null => {
    const key = keys.find((k) => k.toLowerCase() === needle);
    return key !== undefined ? [key, glossary[key] as string] : null;
  };
  return (
    find(wanted) ??
    (ALIASES[wanted] ? find(ALIASES[wanted].toLowerCase()) : null) ??
    (wanted.endsWith("s") ? find(wanted.slice(0, -1)) : null)
  );
}
