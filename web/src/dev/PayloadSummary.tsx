/**
 * Developer aid: a compact, JSON-safe summary of an API payload (top-level keys with their shape,
 * plus a truncated JSON preview). Used by placeholder views and the gallery.
 */

function shape(value: unknown): string {
  if (value === null) return "null";
  if (Array.isArray(value)) return `list of ${value.length}`;
  if (typeof value === "object") return `object with ${Object.keys(value as object).length} keys`;
  if (typeof value === "string") return value.length > 60 ? `text (${value.length} characters)` : `“${value}”`;
  if (typeof value === "number") return Number.isFinite(value) ? String(value) : "non-finite number";
  return typeof value;
}

/** JSON with long lists and strings shortened, safe to show in a <pre>. */
export function truncatedJson(value: unknown, maxItems = 4, maxString = 160): string {
  return JSON.stringify(
    value,
    (_key, v: unknown) => {
      if (Array.isArray(v) && v.length > maxItems) return [...v.slice(0, maxItems), `… ${v.length - maxItems} more`];
      if (typeof v === "string" && v.length > maxString) return `${v.slice(0, maxString)}… (${v.length} characters)`;
      return v;
    },
    2,
  );
}

export function PayloadSummary({ data, label = "Payload" }: { data: unknown; label?: string }) {
  const entries = typeof data === "object" && data !== null && !Array.isArray(data) ? Object.entries(data as Record<string, unknown>) : [];
  return (
    <div className="payload-summary">
      {entries.length > 0 ? (
        <dl className="facts facts--rows" aria-label={`${label} fields`}>
          {entries.map(([key, value]) => (
            <div key={key} className="facts__item">
              <dt className="facts__label">
                <code className="md-code">{key}</code>
              </dt>
              <dd className="facts__value facts__value--plain">{shape(value)}</dd>
            </div>
          ))}
        </dl>
      ) : (
        <p className="muted">{shape(data)}</p>
      )}
      <details className="disclosure disclosure--inline">
        <summary className="disclosure__summary">
          <span className="disclosure__label">{label} preview (shortened JSON)</span>
        </summary>
        <div className="disclosure__body">
          <pre className="md-pre payload-summary__pre">{truncatedJson(data)}</pre>
        </div>
      </details>
    </div>
  );
}
