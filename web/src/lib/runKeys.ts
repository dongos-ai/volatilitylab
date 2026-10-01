/**
 * Which cached API responses change when a pipeline job finishes (pure; tested in tests/).
 *
 * Run-scoped payloads (a run's header, views, charts, scenes, trades) are immutable per run id
 * and stay cached. Two responses list OTHER runs and go stale whenever any job finishes:
 * GET /api/runs (the runs index) and GET /api/runs/{id}/notes (its recent_runs table).
 */
export function isRunListKey(key: string, apiBase: string): boolean {
  const base = apiBase.replace(/\/+$/, "");
  const path = key.split("?", 1)[0] ?? "";
  if (path === `${base}/runs`) return true;
  if (!path.startsWith(`${base}/runs/`)) return false;
  const rest = path.slice(base.length + "/runs/".length).split("/");
  return rest.length === 2 && rest[0] !== "" && rest[1] === "notes";
}
