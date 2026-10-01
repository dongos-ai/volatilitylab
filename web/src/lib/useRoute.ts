import { useCallback, useEffect, useMemo, useState, useSyncExternalStore } from "react";
import { buildHash, isRouteHash, parseHash, type Route, type RouteId } from "./routes";

function subscribe(onChange: () => void): () => void {
  window.addEventListener("hashchange", onChange);
  window.addEventListener("popstate", onChange);
  return () => {
    window.removeEventListener("hashchange", onChange);
    window.removeEventListener("popstate", onChange);
  };
}

const getHash = (): string => window.location.hash;

export interface Navigate {
  (id: RouteId, params?: Record<string, string | number | boolean>, options?: { replace?: boolean }): void;
}

/**
 * The current hash route and a navigate function. Browser back/forward work (each navigation is
 * a history entry); non-canonical route hashes are rewritten in place without a new entry.
 * Fragments that are not routes (anything not starting with "#/", e.g. the skip link's "#main")
 * are ignored: the current view stays and the URL is left alone.
 */
export function useRoute(): [Route, Navigate] {
  const hash = useSyncExternalStore(subscribe, getHash, () => "");
  const routeHash = isRouteHash(hash);
  // The last hash that was a route: what a non-route fragment leaves on screen.
  const [lastRouteHash, setLastRouteHash] = useState(() => (routeHash ? hash : ""));
  if (routeHash && hash !== lastRouteHash) setLastRouteHash(hash);
  const effective = routeHash ? hash : lastRouteHash;
  const parsed = useMemo(() => parseHash(effective), [effective]);
  const rewrite = routeHash && !parsed.canonical;

  useEffect(() => {
    if (!rewrite) return;
    const url = `${window.location.pathname}${window.location.search}${buildHash(parsed.id, parsed.params)}`;
    window.history.replaceState(window.history.state, "", url);
    window.dispatchEvent(new HashChangeEvent("hashchange"));
  }, [rewrite, parsed]);

  const navigate = useCallback<Navigate>((id, params, options) => {
    const next = buildHash(id, params ?? {});
    if (next === window.location.hash) return;
    if (options?.replace) {
      window.history.replaceState(window.history.state, "", `${window.location.pathname}${window.location.search}${next}`);
      window.dispatchEvent(new HashChangeEvent("hashchange"));
    } else {
      window.location.hash = next;
    }
  }, []);

  const route = useMemo<Route>(() => ({ id: parsed.id, params: parsed.params }), [parsed]);
  return [route, navigate];
}
