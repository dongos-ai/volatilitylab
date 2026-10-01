/**
 * Plain-words display labels for the latest-forecast headline figures (pure; tested in
 * plainLabels.test.ts). Only the LABEL changes, plain words first and the technical term second;
 * the value, its sub-line and its help text are the API's, unchanged. Unknown labels are kept.
 */

const EXACT: Readonly<Record<string, string>> = {
  "point forecast (annualised)": "Forecast volatility (% a year)",
  "realised holdout coverage": "Share inside the range, final test (holdout coverage)",
  "baselines at the same close": "Simple forecasts at the same close (baselines)",
};

/** "80% prediction interval" -> "80 % range (prediction interval)". */
const INTERVAL = /^(\d{1,3}(?:\.\d+)?)\s?%\s+prediction interval$/i;

export function plainFactLabel(label: string): string {
  const key = label.trim().toLowerCase();
  const exact = EXACT[key];
  if (exact) return exact;
  const m = INTERVAL.exec(label.trim());
  if (m && m[1] !== undefined) return `${m[1]} % range (prediction interval)`;
  return label;
}
