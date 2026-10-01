/**
 * The Simple / Detailed preference as a tiny external store (one value per browser, persisted in
 * localStorage, synchronised across tabs). AppState exposes it too (`viewMode`, `setViewMode`);
 * components use `useViewMode()`, which also works outside the providers (gallery, tests).
 *
 * "Show full evidence" switches the whole app to Detailed. So that this never happens silently,
 * it also raises an evidence notice (a second tiny store): the shell announces the switch and
 * shows "Showing the Detailed view on every page. [Back to the simple view]", which switches
 * back and returns focus to the button that started it (shell/EvidenceModeNotice.tsx).
 */
import { useCallback, useMemo, useSyncExternalStore } from "react";
import { DEFAULT_VIEW_MODE, VIEW_MODE_STORAGE_KEY, loadViewMode, saveViewMode, type ViewMode } from "../lib/viewMode";

let current: ViewMode | null = null;
const listeners = new Set<() => void>();

export function getViewMode(): ViewMode {
  if (current === null) current = loadViewMode();
  return current;
}

function emit(): void {
  for (const listener of [...listeners]) listener();
}

export function setViewMode(mode: ViewMode): void {
  if (mode === getViewMode()) return;
  current = mode;
  saveViewMode(mode);
  emit();
}

function subscribe(onChange: () => void): () => void {
  listeners.add(onChange);
  const onStorage = (event: StorageEvent): void => {
    if (event.key !== VIEW_MODE_STORAGE_KEY) return;
    const next = loadViewMode();
    if (next === current) return;
    current = next;
    emit();
  };
  if (typeof window !== "undefined") window.addEventListener("storage", onStorage);
  return () => {
    listeners.delete(onChange);
    if (typeof window !== "undefined") window.removeEventListener("storage", onStorage);
  };
}

const serverSnapshot = (): ViewMode => DEFAULT_VIEW_MODE;

/** Current mode (re-renders on change). */
export function useViewModeValue(): ViewMode {
  return useSyncExternalStore(subscribe, getViewMode, serverSnapshot);
}

// ---------------------------------------------------------------------------------------
// The evidence notice: raised by "Show full evidence", cleared by "Back to the simple view",
// by closing it, or by any explicit choice on the Simple / Detailed switch.
// ---------------------------------------------------------------------------------------
const REVEAL_POLL_MS = 50;
const REVEAL_TIMEOUT_MS = 2500;

export interface EvidenceNotice {
  /** `data-evidence-key` of the control that switched to Detailed (focus returns there), or null. */
  returnKey: string | null;
  /** Increments on every raise, so a repeated switch is announced again. */
  seq: number;
}

let notice: EvidenceNotice | null = null;
let noticeSeq = 0;
const noticeListeners = new Set<() => void>();

function emitNotice(): void {
  for (const listener of [...noticeListeners]) listener();
}

export function raiseEvidenceNotice(returnKey: string | null): void {
  noticeSeq += 1;
  notice = { returnKey, seq: noticeSeq };
  emitNotice();
}

export function clearEvidenceNotice(): void {
  if (notice === null) return;
  notice = null;
  emitNotice();
}

export function getEvidenceNotice(): EvidenceNotice | null {
  return notice;
}

function subscribeNotice(onChange: () => void): () => void {
  noticeListeners.add(onChange);
  return () => {
    noticeListeners.delete(onChange);
  };
}

const noNotice = (): EvidenceNotice | null => null;

/** The current evidence notice (null when none is shown). */
export function useEvidenceNotice(): EvidenceNotice | null {
  return useSyncExternalStore(subscribeNotice, getEvidenceNotice, noNotice);
}

/** Attribute that marks a "Show full evidence" control, so focus can return to it. */
export const EVIDENCE_KEY_ATTR = "data-evidence-key";

function findByEvidenceKey(key: string): HTMLElement | null {
  for (const el of document.querySelectorAll<HTMLElement>(`[${EVIDENCE_KEY_ATTR}]`)) {
    if (el.getAttribute(EVIDENCE_KEY_ATTR) === key) return el;
  }
  return null;
}

let returnTimer: ReturnType<typeof setTimeout> | undefined;

/**
 * "Back to the simple view": switch to Simple, clear the notice, then bring the control that
 * started the switch back into view and focus it once Simple mode has rendered it (the main
 * region when it cannot be found within 2.5 s).
 */
export function backToSimple(returnKey: string | null): void {
  clearEvidenceNotice();
  setViewMode("simple");
  if (returnTimer !== undefined) clearTimeout(returnTimer);
  const started = Date.now();
  const attempt = (): void => {
    returnTimer = undefined;
    const target = returnKey ? findByEvidenceKey(returnKey) : null;
    if (target) {
      target.scrollIntoView({ block: "center", inline: "nearest", behavior: "auto" });
      target.focus({ preventScroll: true });
      return;
    }
    if (returnKey && Date.now() - started < REVEAL_TIMEOUT_MS) {
      returnTimer = setTimeout(attempt, REVEAL_POLL_MS);
      return;
    }
    document.getElementById("main")?.focus({ preventScroll: true });
  };
  returnTimer = setTimeout(attempt, 0);
}

// ---------------------------------------------------------------------------------------
// "Show full evidence": switch to Detailed, then bring the section into view and focus it.
// ---------------------------------------------------------------------------------------
let revealTimer: ReturnType<typeof setTimeout> | undefined;

/** Scroll `id` into view (below the sticky nav, via scroll-margin) and focus its heading. */
export function revealSection(id: string): boolean {
  const target = document.getElementById(id);
  if (!target) return false;
  const heading =
    (target.matches("h2, h3, h4") ? target : null) ??
    document.getElementById(`${id}-title`) ??
    target.querySelector<HTMLElement>("h2, h3, h4");
  target.scrollIntoView({ block: "start", inline: "nearest", behavior: "auto" });
  const focusTarget = heading ?? target;
  if (!focusTarget.hasAttribute("tabindex")) focusTarget.setAttribute("tabindex", "-1");
  focusTarget.focus({ preventScroll: true });
  return true;
}

/**
 * Wait (plain timer, works in background tabs) until `id` exists after the switch to Detailed,
 * then reveal it. Gives up quietly after 2.5 s (the content is on the page either way).
 */
export function revealWhenReady(id: string): void {
  if (revealTimer !== undefined) clearTimeout(revealTimer);
  const started = Date.now();
  const attempt = (): void => {
    revealTimer = undefined;
    if (revealSection(id)) return;
    if (Date.now() - started < REVEAL_TIMEOUT_MS) revealTimer = setTimeout(attempt, REVEAL_POLL_MS);
  };
  // After React commits the Detailed content.
  revealTimer = setTimeout(attempt, 0);
}

export interface ViewModeApi {
  mode: ViewMode;
  simple: boolean;
  detailed: boolean;
  /** An explicit choice (the Simple / Detailed switch): also closes the evidence notice. */
  setMode: (mode: ViewMode) => void;
  /**
   * Switch to Detailed, say so (the evidence notice), and scroll to `targetId` and focus its
   * heading once it has rendered. Without `targetId`, the section around the focused control is
   * used, so focus never falls back to the page. `returnKey` is the control's
   * `data-evidence-key`, where "Back to the simple view" returns focus.
   */
  showEvidence: (targetId?: string, returnKey?: string | null) => void;
}

/** An explicit choice on the Simple / Detailed switch (closes the evidence notice). */
export function chooseViewMode(mode: ViewMode): void {
  clearEvidenceNotice();
  setViewMode(mode);
}

/** The reading level and the "Show full evidence" action. */
export function useViewMode(): ViewModeApi {
  const mode = useViewModeValue();
  const showEvidence = useCallback((targetId?: string, returnKey: string | null = null) => {
    // Safety net: without a target, land on the section that holds the pressed control.
    const active = typeof document !== "undefined" ? document.activeElement : null;
    const target = targetId ?? active?.closest<HTMLElement>("section[id]")?.id ?? undefined;
    const wasSimple = getViewMode() === "simple";
    setViewMode("detailed");
    if (wasSimple) raiseEvidenceNotice(returnKey);
    if (target) revealWhenReady(target);
  }, []);
  return useMemo(
    () => ({ mode, simple: mode === "simple", detailed: mode === "detailed", setMode: chooseViewMode, showEvidence }),
    [mode, showEvidence],
  );
}
