import { useEffect, useLayoutEffect, useRef, useState, type CSSProperties, type ReactNode } from "react";
import { useReducedMotion } from "./useReducedMotion";
import { durationMs } from "./ease";
import { clampEntranceMs, createDoneLatch, entranceFallbackMs, type DoneLatch } from "./fallback";
import { useEntrance } from "./useEntrance";

export interface ViewTransitionProps {
  /** Changing the key crossfades from the old view to the new one. */
  viewKey: string;
  children: ReactNode;
  className?: string;
}

const ENTER_MS = clampEntranceMs(durationMs.view);
const EXIT_MS = durationMs.fast;

interface Layer {
  key: string;
  node: ReactNode;
}

type LayerPhase = "static" | "entering" | "leaving";

function ViewLayer({ phase, children, onExitEnd }: { phase: LayerPhase; children: ReactNode; onExitEnd: () => void }) {
  const entrance = useEntrance("view-enter", phase === "entering", ENTER_MS);
  if (phase === "leaving") {
    return (
      <div
        className="view-transition__layer view-transition__layer--leaving"
        data-motion="view-exit"
        style={{ "--motion-duration": `${EXIT_MS}ms` } as CSSProperties}
        aria-hidden="true"
        inert
        onAnimationEnd={(event) => {
          if (event.target === event.currentTarget) onExitEnd();
        }}
      >
        {children}
      </div>
    );
  }
  return (
    <div className="view-transition__layer" {...entrance}>
      {children}
    </div>
  );
}

/**
 * Depth crossfade between views (320 ms, token easing, transform and opacity only). The new view
 * is rendered in place IMMEDIATELY; the old one stays behind it for at most 160 + 150 ms as an
 * absolutely positioned, inert, aria-hidden layer that fades and recedes (scale 0.985), and is
 * removed by a plain timer even if no animation frame ever runs. The new view's entrance ends
 * visible on its animationend event or on its own timer, whichever is first (see useEntrance).
 * Instant under reduced motion. The entering layer carries no transform once done, so sticky
 * and fixed descendants behave normally afterwards.
 */
export function ViewTransition({ viewKey, children, className }: ViewTransitionProps) {
  const reduced = useReducedMotion();
  const committed = useRef<Layer>({ key: viewKey, node: children });
  const [shownKey, setShownKey] = useState(viewKey);
  const [leaving, setLeaving] = useState<Layer | null>(null);
  const [enterKey, setEnterKey] = useState<string | null>(null);
  const exitLatch = useRef<DoneLatch | null>(null);

  // Key change: adjust state during render (no extra commit showing both views unanimated).
  if (shownKey !== viewKey) {
    const previous = committed.current;
    setShownKey(viewKey);
    setLeaving(!reduced && previous.key === shownKey ? previous : null);
    setEnterKey(reduced ? null : viewKey);
  }

  // Remember what was last shown for each key, so the outgoing view keeps its last content.
  useLayoutEffect(() => {
    committed.current = { key: viewKey, node: children };
  });

  // Timer-based upper bound for the old view: it never waits for an animation frame.
  useEffect(() => {
    if (!leaving) return;
    const latch = createDoneLatch(entranceFallbackMs(EXIT_MS), () => setLeaving(null));
    exitLatch.current = latch;
    return () => {
      latch.cancel();
      if (exitLatch.current === latch) exitLatch.current = null;
    };
  }, [leaving]);

  const layers: { key: string; node: ReactNode; phase: LayerPhase }[] = [];
  if (leaving && leaving.key !== viewKey) layers.push({ key: leaving.key, node: leaving.node, phase: "leaving" });
  layers.push({ key: viewKey, node: children, phase: enterKey === viewKey && !reduced ? "entering" : "static" });

  return (
    <div className={["view-transition", className].filter(Boolean).join(" ")}>
      {layers.map((layer) => (
        <ViewLayer key={layer.key} phase={layer.phase} onExitEnd={() => exitLatch.current?.complete()}>
          {layer.node}
        </ViewLayer>
      ))}
    </div>
  );
}
