/**
 * Accessible tooltip / toggletip used by GlossaryTerm, KpiCard help, ProvenanceMark and the status
 * strip. WCAG 1.4.13: opens on hover AND keyboard focus (and on click/tap), stays open while the
 * pointer is over the trigger or the bubble, and Esc closes it. The bubble is portalled to <body>
 * with fixed positioning so transformed ancestors never clip or offset it. Screen readers get the
 * same text through a hidden description element referenced by aria-describedby.
 */
import {
  useCallback,
  useEffect,
  useId,
  useLayoutEffect,
  useRef,
  useState,
  type FocusEvent,
  type KeyboardEvent,
  type MouseEvent,
  type ReactElement,
  type ReactNode,
  type Ref,
} from "react";
import { createPortal } from "react-dom";

export interface TooltipTriggerProps {
  ref: Ref<HTMLElement>;
  "aria-describedby": string | undefined;
  onMouseEnter: (event: MouseEvent<HTMLElement>) => void;
  onMouseLeave: (event: MouseEvent<HTMLElement>) => void;
  onFocus: (event: FocusEvent<HTMLElement>) => void;
  onBlur: (event: FocusEvent<HTMLElement>) => void;
  onKeyDown: (event: KeyboardEvent<HTMLElement>) => void;
  onClick: (event: MouseEvent<HTMLElement>) => void;
}

export interface TooltipProps {
  /** Bubble content. Keep it text-like: the bubble is not a dialog. */
  content: ReactNode;
  /** Plain-text version for screen readers (defaults to rendering `content` hidden). */
  description?: ReactNode;
  /** Render the trigger with the given props spread onto a focusable element. */
  children: (props: TooltipTriggerProps) => ReactElement;
  placement?: "top" | "bottom";
  maxWidth?: number;
  /** Click toggles the bubble (useful on touch screens). Default true. */
  toggleOnClick?: boolean;
  /**
   * Render the hidden screen-reader description and reference it from the trigger. Default true;
   * turn off for purely decorative, non-focusable triggers whose text already says enough.
   */
  describe?: boolean;
}

interface Position {
  top: number;
  left: number;
  placement: "top" | "bottom";
}

const GAP = 8;
const MARGIN = 8;
const OPEN_DELAY = 120;
const CLOSE_DELAY = 120;

export function Tooltip({
  content,
  description,
  children,
  placement = "top",
  maxWidth = 320,
  toggleOnClick = true,
  describe = true,
}: TooltipProps) {
  const id = useId();
  const descId = `${id}-desc`;
  const triggerRef = useRef<HTMLElement | null>(null);
  const bubbleRef = useRef<HTMLDivElement | null>(null);
  const openTimer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
  const closeTimer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
  const [open, setOpen] = useState(false);
  const [position, setPosition] = useState<Position | null>(null);
  const openedAt = useRef(0);

  const clearTimers = (): void => {
    if (openTimer.current !== undefined) clearTimeout(openTimer.current);
    if (closeTimer.current !== undefined) clearTimeout(closeTimer.current);
    openTimer.current = undefined;
    closeTimer.current = undefined;
  };

  const show = useCallback((delay = 0) => {
    if (closeTimer.current !== undefined) clearTimeout(closeTimer.current);
    closeTimer.current = undefined;
    if (delay === 0) setOpen(true);
    else openTimer.current = setTimeout(() => setOpen(true), delay);
  }, []);

  const hide = useCallback((delay = 0) => {
    if (openTimer.current !== undefined) clearTimeout(openTimer.current);
    openTimer.current = undefined;
    if (delay === 0) setOpen(false);
    else closeTimer.current = setTimeout(() => setOpen(false), delay);
  }, []);

  useEffect(() => clearTimers, []);

  const place = useCallback(() => {
    const trigger = triggerRef.current;
    const bubble = bubbleRef.current;
    if (!trigger || !bubble) return;
    const t = trigger.getBoundingClientRect();
    const b = bubble.getBoundingClientRect();
    const vw = document.documentElement.clientWidth;
    const vh = document.documentElement.clientHeight;
    let side = placement;
    if (side === "top" && t.top - b.height - GAP < MARGIN) side = "bottom";
    else if (side === "bottom" && t.bottom + b.height + GAP > vh - MARGIN && t.top - b.height - GAP >= MARGIN) side = "top";
    const top = side === "top" ? t.top - b.height - GAP : t.bottom + GAP;
    const centred = t.left + t.width / 2 - b.width / 2;
    const left = Math.min(Math.max(centred, MARGIN), Math.max(MARGIN, vw - b.width - MARGIN));
    setPosition({ top, left, placement: side });
  }, [placement]);

  useLayoutEffect(() => {
    if (open) openedAt.current = performance.now();
  }, [open]);

  useLayoutEffect(() => {
    if (!open) {
      setPosition(null);
      return;
    }
    place();
  }, [open, place]);

  useEffect(() => {
    if (!open) return;
    const onKey = (event: globalThis.KeyboardEvent): void => {
      if (event.key === "Escape") setOpen(false);
    };
    let frame = 0;
    const onMove = (): void => {
      cancelAnimationFrame(frame);
      frame = requestAnimationFrame(place);
    };
    const onPointerDown = (event: PointerEvent): void => {
      const target = event.target as Node | null;
      if (target && (triggerRef.current?.contains(target) || bubbleRef.current?.contains(target))) return;
      setOpen(false);
    };
    document.addEventListener("keydown", onKey);
    document.addEventListener("pointerdown", onPointerDown);
    window.addEventListener("scroll", onMove, true);
    window.addEventListener("resize", onMove);
    return () => {
      cancelAnimationFrame(frame);
      document.removeEventListener("keydown", onKey);
      document.removeEventListener("pointerdown", onPointerDown);
      window.removeEventListener("scroll", onMove, true);
      window.removeEventListener("resize", onMove);
    };
  }, [open, place]);

  const setTriggerRef = useCallback((node: HTMLElement | null) => {
    triggerRef.current = node;
  }, []);

  const triggerProps: TooltipTriggerProps = {
    ref: setTriggerRef,
    "aria-describedby": describe ? descId : undefined,
    onMouseEnter: () => show(OPEN_DELAY),
    onMouseLeave: () => hide(CLOSE_DELAY),
    onFocus: () => show(0),
    onBlur: () => hide(0),
    onKeyDown: (event) => {
      if (event.key === "Escape" && open) {
        event.stopPropagation();
        setOpen(false);
      }
    },
    onClick: () => {
      if (!toggleOnClick) return;
      // A click also focuses the trigger (which opens the bubble): keep it open in that case.
      if (open && performance.now() - openedAt.current < 400) return;
      clearTimers();
      setOpen((value) => !value);
    },
  };

  return (
    <>
      {children(triggerProps)}
      {describe ? (
        // hidden: never rendered or read in browse mode, but still used as the accessible
        // description (aria-describedby may reference hidden nodes), and it stays out of the
        // accessible name of the element that contains the trigger (e.g. a table header).
        <span id={descId} hidden>
          {description ?? content}
        </span>
      ) : null}
      {open
        ? createPortal(
            <div
              ref={bubbleRef}
              className="tooltip"
              data-placement={position?.placement ?? placement}
              aria-hidden="true"
              style={{
                maxWidth: `min(${maxWidth}px, calc(100vw - 16px))`,
                top: position?.top ?? -9999,
                left: position?.left ?? -9999,
                visibility: position ? "visible" : "hidden",
              }}
              onMouseEnter={() => show(0)}
              onMouseLeave={() => hide(CLOSE_DELAY)}
            >
              {content}
            </div>,
            document.body,
          )
        : null}
    </>
  );
}
