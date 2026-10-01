/**
 * Stable entry point for the 3D hero scenes: <SceneHero scene="volatility_landscape" runId=... />.
 *
 * This wrapper (main bundle, no three.js) owns the rules every scene follows:
 * - the scene (three.js + react-three-fiber) is lazy-loaded in its own chunk, only once the stage
 *   is near the viewport; its height is reserved from the first paint (no layout shift);
 * - `active` is false while the stage is off-screen or the tab is hidden: the frame loop stops;
 * - prefers-reduced-motion means a static camera and no animation at all;
 * - a "3D view / Flat view" switch (buttons with aria-pressed): the flat view is the scene's
 *   flat twin with exact numbers (or a link to it when the page already shows it);
 * - camera buttons for keyboard users (rotate left/right, reset) and "Pause motion" (WCAG 2.2.2);
 * - without WebGL, after a lost WebGL context or if the scene throws, the flat view takes over.
 */
import { Suspense, lazy, useCallback, useEffect, useId, useLayoutEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { useScene } from "../api/hooks";
import type { RegimeSpaceScene, VolatilityLandscapeScene } from "../api/types";
import { ErrorBoundary } from "../components/ErrorBoundary";
import { ErrorPanel } from "../components/ErrorPanel";
import { Icon } from "../components/Icon";
import { readStorage, writeStorage } from "../lib/storage";
import { useReducedMotion } from "../motion/useReducedMotion";
import { ROTATE_STEP, createSceneControls, resetView, rotateBy, type SceneControls } from "./controls";
import { SceneFlatTwin, flatTwinDomId, useFlatTwinPresent } from "./flat";
import { SceneIcon } from "./icons";
import { landscapeCaption, landscapeLayout, regimeCaption, regimeLayout } from "./mapping";
import "./scene.css";

export type SceneId = "volatility_landscape" | "regime_space";
export type SceneData = VolatilityLandscapeScene | RegimeSpaceScene;

export interface SceneHeroProps {
  scene: SceneId;
  runId: string;
  /** Height of the 3D stage in px, reserved before the scene loads. Default 420. */
  height?: number;
  className?: string;
  /**
   * Text under the 3D stage. Default (undefined): how the scene maps the data to space (axes,
   * linear scales). `null` (or an empty string) renders no caption, e.g. when the page shows its own.
   */
  caption?: ReactNode;
  /**
   * Text alternative of the 3D view box (the canvas wrapper carries role="img"). Default: the
   * scene payload's `alt`. The toolbar is outside that element, so its buttons stay operable.
   */
  alt?: string;
  /**
   * Content of the "Flat view" mode. Default: the built-in flat twin, or a link to it when the
   * page already shows it (e.g. as SceneHeroSlot's `flat`).
   */
  flat?: ReactNode;
}

/** Props every scene implementation receives (the default export of ./SceneHeroImpl). */
export interface SceneImplProps {
  scene: SceneId;
  runId: string;
  /** On screen and tab visible: animate only while true. */
  active: boolean;
  /** prefers-reduced-motion: static camera, no animation. */
  reducedMotion: boolean;
  height: number;
  /** Text alternative of the view box; defaults to the payload's `alt`. */
  alt?: string;
  /** The scene payload, when already loaded (otherwise the implementation fetches it). */
  data?: SceneData;
  /** Camera commands from the toolbar. */
  controls?: SceneControls;
  /** The user paused the motion. */
  paused?: boolean;
  /** The WebGL context was lost: the wrapper switches to the flat view. */
  onContextLost?: () => void;
}

const SceneHeroImpl = lazy(() => import("./SceneHeroImpl"));

const MODE_KEY = "aqrt.scene-view.v1";
type Mode = "3d" | "flat";

let webglSupport: boolean | null = null;
/** WebGL availability, probed once per page (the probe context is released right away). */
function hasWebGL(): boolean {
  if (webglSupport !== null) return webglSupport;
  try {
    const canvas = document.createElement("canvas");
    const gl = (canvas.getContext("webgl2") ?? canvas.getContext("webgl")) as WebGLRenderingContext | null;
    webglSupport = Boolean(gl);
    gl?.getExtension("WEBGL_lose_context")?.loseContext();
  } catch {
    webglSupport = false;
  }
  return webglSupport;
}

/** The flat-twin section of the enclosing <SceneHeroSlot>, if any. */
function slotTwinElement(root: HTMLElement | null): HTMLElement | null {
  return root?.closest(".scene-slot")?.querySelector<HTMLElement>(".scene-slot__flat") ?? null;
}

function sceneName(scene: SceneId): string {
  return scene === "volatility_landscape" ? "volatility landscape" : "regime state space";
}

function defaultCaption(data: SceneData): string {
  return data.scene === "volatility_landscape" ? landscapeCaption(data, landscapeLayout(data)) : regimeCaption(data, regimeLayout(data));
}

export function SceneHero({ scene, runId, height = 420, className, caption, alt, flat }: SceneHeroProps) {
  const rootRef = useRef<HTMLDivElement>(null);
  const [near, setNear] = useState(false);
  const [inView, setInView] = useState(false);
  const [pageVisible, setPageVisible] = useState(() => typeof document === "undefined" || document.visibilityState !== "hidden");
  const reducedMotion = useReducedMotion();
  const webgl = useMemo(() => typeof document !== "undefined" && hasWebGL(), []);
  const [mode, setModeState] = useState<Mode>(() => (readStorage(MODE_KEY) === "flat" ? "flat" : "3d"));
  const [paused, setPaused] = useState(false);
  const [contextLost, setContextLost] = useState(false);
  const [attempt, setAttempt] = useState(0);
  const [controls] = useState(createSceneControls);
  const noteId = useId();
  const twinRegistered = useFlatTwinPresent(scene, runId);
  // Inside <SceneHeroSlot>, whose flat twin is always rendered after the stage.
  const [slotTwin, setSlotTwin] = useState(false);
  useLayoutEffect(() => {
    setSlotTwin(Boolean(slotTwinElement(rootRef.current)));
  }, []);
  const twinElsewhere = twinRegistered || slotTwin;

  const threeD = webgl && !contextLost && mode === "3d";
  const payload = useScene(near || !threeD ? runId : null, scene);

  const setMode = useCallback((next: Mode) => {
    setModeState(next);
    writeStorage(MODE_KEY, next);
  }, []);

  // Near the viewport (300 px ahead): load the chunk and the data. Intersecting: animate.
  useEffect(() => {
    const el = rootRef.current;
    if (!el) return;
    if (typeof IntersectionObserver === "undefined") {
      setNear(true);
      setInView(true);
      return;
    }
    const nearIo = new IntersectionObserver((entries) => {
      if (entries.some((e) => e.isIntersecting)) {
        setNear(true);
        nearIo.disconnect();
      }
    }, { rootMargin: "300px 0px" });
    const viewIo = new IntersectionObserver((entries) => {
      const last = entries[entries.length - 1];
      if (last) setInView(last.isIntersecting);
    });
    nearIo.observe(el);
    viewIo.observe(el);
    return () => {
      nearIo.disconnect();
      viewIo.disconnect();
    };
  }, []);

  useEffect(() => {
    const onChange = (): void => setPageVisible(document.visibilityState !== "hidden");
    document.addEventListener("visibilitychange", onChange);
    return () => document.removeEventListener("visibilitychange", onChange);
  }, []);

  // A new run or scene starts from the default view.
  useEffect(() => {
    controls.yaw = 0;
    controls.pitch = 0;
    controls.resetSeq += 1;
    controls.wake();
  }, [controls, scene, runId]);

  const onContextLost = useCallback(() => setContextLost(true), []);
  const retry3d = (): void => {
    setContextLost(false);
    setAttempt((a) => a + 1);
    setMode("3d");
  };
  const goToTwin = (): void => {
    const el = document.getElementById(flatTwinDomId(scene, runId)) ?? slotTwinElement(rootRef.current);
    if (!el) return;
    if (!el.hasAttribute("tabindex")) el.setAttribute("tabindex", "-1");
    el.scrollIntoView({ behavior: reducedMotion ? "auto" : "smooth", block: "start" });
    el.focus({ preventScroll: true });
  };

  const active = inView && pageVisible && threeD;
  const data = payload.data;
  const captionText = useMemo(() => (data ? defaultCaption(data) : null), [data]);

  let stage: ReactNode;
  if (!near) {
    stage = null; // reserved, empty until the stage comes near the viewport
  } else if (payload.status === "error") {
    stage = (
      <ErrorPanel error={payload.error} title={`The 3D ${sceneName(scene)} could not be loaded`} onRetry={payload.reload}>
        <p>The flat view shows the same data with exact numbers once the data loads.</p>
      </ErrorPanel>
    );
  } else if (!data) {
    stage = <p className="scene-hero__message">Loading the 3D view</p>;
  } else {
    stage = (
      <ErrorBoundary
        resetKey={`${scene}:${runId}:${attempt}`}
        fallback={(_, reset) => (
          <div className="scene-hero__message scene-hero__message--stack">
            <p>The 3D view could not be drawn. The flat view shows the same data with exact numbers.</p>
            <div className="scene-hero__actions">
              <button type="button" className="btn btn--secondary btn--sm" onClick={() => setMode("flat")}>
                Show the flat view
              </button>
              <button type="button" className="btn btn--quiet btn--sm" onClick={reset}>
                Try the 3D view again
              </button>
            </div>
          </div>
        )}
      >
        <Suspense fallback={<p className="scene-hero__message">Loading the 3D view</p>}>
          <SceneHeroImpl
            key={attempt}
            scene={scene}
            runId={runId}
            active={active}
            reducedMotion={reducedMotion}
            height={height}
            alt={alt}
            data={data}
            controls={controls}
            paused={paused}
            onContextLost={onContextLost}
          />
        </Suspense>
      </ErrorBoundary>
    );
  }

  // Flat mode always shows the exact-numbers twin IN PLACE of the stage (never an empty stage
  // with a pointer elsewhere). When the page also has a full flat section, link to it as well.
  let flatContent: ReactNode;
  if (flat !== undefined) flatContent = flat;
  else {
    flatContent = (
      <>
        <SceneFlatTwin scene={scene} runId={runId} register={false} data={data} />
        {twinElsewhere ? (
          <p className="scene-hero__note">
            Every sampled value of this {sceneName(scene)} is also listed further down.{" "}
            <button type="button" className="link-button" onClick={goToTwin}>
              Go to the full table
            </button>
          </p>
        ) : null}
      </>
    );
  }

  return (
    <div ref={rootRef} className={["scene-hero", className].filter(Boolean).join(" ")} data-mode={threeD ? "3d" : "flat"} data-active={active || undefined}>
      <div className="scene-hero__bar">
        <div className="scene-switch" role="group" aria-label={`Show the ${sceneName(scene)} as`}>
          <button
            type="button"
            className="scene-switch__btn"
            aria-pressed={threeD}
            disabled={!webgl}
            aria-describedby={!webgl ? noteId : undefined}
            onClick={() => (contextLost ? retry3d() : setMode("3d"))}
          >
            <Icon name="cube" />
            3D view
          </button>
          <button type="button" className="scene-switch__btn" aria-pressed={!threeD} onClick={() => setMode("flat")}>
            <Icon name="table" />
            Flat view
          </button>
        </div>
        {threeD && data ? (
          <div className="scene-cam" role="group" aria-label="Camera">
            {!reducedMotion ? (
              <button type="button" className="scene-cam__btn" aria-pressed={paused} onClick={() => setPaused((p) => !p)} title="Pause motion">
                <SceneIcon name={paused ? "play" : "pause"} />
                <span className="scene-cam__text">Pause motion</span>
              </button>
            ) : null}
            <button type="button" className="scene-cam__btn" onClick={() => rotateBy(controls, ROTATE_STEP)} title="Rotate left">
              <SceneIcon name="rotate-left" />
              <span className="scene-cam__text">Rotate left</span>
            </button>
            <button type="button" className="scene-cam__btn" onClick={() => rotateBy(controls, -ROTATE_STEP)} title="Rotate right">
              <SceneIcon name="rotate-right" />
              <span className="scene-cam__text">Rotate right</span>
            </button>
            <button type="button" className="scene-cam__btn" onClick={() => resetView(controls)} title="Reset view">
              <SceneIcon name="recenter" />
              <span className="scene-cam__text">Reset view</span>
            </button>
          </div>
        ) : null}
      </div>
      {threeD ? (
        <>
          <div className="scene-hero__stage" style={{ minHeight: height }}>
            {stage}
          </div>
          {caption !== undefined ? (
            caption ? <p className="scene-hero__caption">{caption}</p> : null
          ) : captionText ? (
            <p className="scene-hero__caption">
              {captionText} Drag or use the buttons to turn the view; the flat view has the exact numbers.
            </p>
          ) : null}
        </>
      ) : (
        <div className="scene-hero__flat">
          {!webgl ? (
            <p className="scene-hero__note" id={noteId}>
              The 3D view needs WebGL, which is not available in this browser. The flat view shows the same data with exact numbers.
            </p>
          ) : null}
          {webgl && contextLost ? (
            <p className="scene-hero__note">
              The 3D view stopped because the browser released its graphics context.{" "}
              <button type="button" className="link-button" onClick={retry3d}>
                Try the 3D view again
              </button>
            </p>
          ) : null}
          {flatContent}
        </div>
      )}
    </div>
  );
}
