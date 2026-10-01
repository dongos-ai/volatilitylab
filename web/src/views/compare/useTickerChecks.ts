/**
 * Check every chip with GET /api/tickers/validate (format only; the server contacts no provider).
 * Symbols from Meta's ticker list are known and need no request. Results are cached per symbol
 * for the page lifetime; "could not be checked" is retried whenever the list changes. The result
 * is shown, never applied: a symbol is not rewritten.
 */
import { useEffect, useMemo, useRef, useState } from "react";
import { validateTicker } from "../../api/client";
import type { Meta } from "../../api/types";
import { checkFromValidation, type TickerCheck } from "./compareModel";

const cache = new Map<string, TickerCheck>();
const inFlight = new Set<string>();

export function useTickerChecks(tickers: readonly string[], known: Meta["options"]["tickers"] | undefined): Record<string, TickerCheck> {
  const [version, setVersion] = useState(0);
  const mounted = useRef(true);
  const knownNames = useMemo(() => new Map((known ?? []).map((o) => [o.symbol.toUpperCase(), o.name])), [known]);
  const key = tickers.join("\u0000");

  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
    };
  }, []);

  useEffect(() => {
    const bump = (): void => {
      if (mounted.current) setVersion((v) => v + 1);
    };
    for (const symbol of key === "" ? [] : key.split("\u0000")) {
      if (knownNames.has(symbol) || inFlight.has(symbol)) continue;
      const cached = cache.get(symbol);
      if (cached && cached.status !== "unavailable") continue;
      inFlight.add(symbol);
      validateTicker(symbol)
        .then((result) => cache.set(symbol, checkFromValidation(result)))
        // The server checks the symbol again when the comparison runs.
        .catch(() => cache.set(symbol, { status: "unavailable" }))
        .finally(() => {
          inFlight.delete(symbol);
          bump();
        });
    }
  }, [key, knownNames]);

  return useMemo(() => {
    const out: Record<string, TickerCheck> = {};
    for (const symbol of key === "" ? [] : key.split("\u0000")) {
      const name = knownNames.get(symbol);
      if (name !== undefined) out[symbol] = { status: "ok", name };
      else if (inFlight.has(symbol)) out[symbol] = { status: "checking" };
      else out[symbol] = cache.get(symbol) ?? { status: "checking" };
    }
    return out;
    // `version` re-reads the module cache after a check settles.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, knownNames, version]);
}
