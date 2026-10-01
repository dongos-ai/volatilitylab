import { useCallback, useEffect, useRef, useState, type Ref } from "react";
import type { RunHeader } from "../api/types";
import { Icon } from "../components/Icon";
import { ProvenanceMark } from "../components/ProvenanceMark";
import { Tooltip } from "../components/Tooltip";
import { VIEWS, buildHash, isRunView, type ViewId } from "../lib/routes";
import { isRunViewAvailable, unavailableViewReason } from "../lib/tier";
import { preloadView } from "./viewRegistry";

export interface ViewNavProps {
  current: ViewId;
  /** The active run is synthetic (shows a "Synthetic data" chip on its views). */
  synthetic: boolean;
  /**
   * An analysis is active. Without one, the nav offers only the quick start (the Overview route
   * shows it) and Compare, which works without a run.
   */
  hasRun: boolean;
  /**
   * The active run's header: its `available_views` decide which run views have content. A view the
   * analysis tier does not have (e.g. Forecasts in a basic analysis) stays in the nav, disabled
   * (aria-disabled), with the reason in a tooltip. Compare is always available.
   */
  header?: RunHeader | null;
}

interface NavItem {
  id: ViewId;
  label: string;
  description: string;
  /** Why the view has no content for this run (null: available). */
  unavailable: string | null;
}

/**
 * The views as links (aria-current marks the open one; back/forward work). Sticky at the top
 * while scrolling. The six views of the active analysis come first; "Compare tickers" spans many
 * tickers and follows after a divider. On narrow screens the list scrolls sideways, with faded
 * edges and a chevron showing that more views exist.
 */
export function ViewNav({ current, synthetic, hasRun, header }: ViewNavProps) {
  const scroller = useRef<HTMLDivElement>(null);
  const [overflow, setOverflow] = useState({ left: false, right: false });

  const reason = (id: ViewId): string | null => {
    if (!hasRun || !header || !isRunView(id) || isRunViewAvailable(header, id)) return null;
    return unavailableViewReason(header.tier, header.status.ticker);
  };

  const items: NavItem[] = hasRun
    ? VIEWS.map((v) => ({ id: v.id, label: v.label, description: v.description, unavailable: reason(v.id) }))
    : [
        { id: "overview", label: "Quick start", description: "Start an analysis of one stock or ETF", unavailable: null },
        ...VIEWS.filter((v) => v.id === "compare").map((v) => ({ id: v.id, label: v.label, description: v.description, unavailable: null })),
      ];

  const measure = useCallback(() => {
    const el = scroller.current;
    if (!el) return;
    const left = el.scrollLeft > 2;
    const right = el.scrollLeft + el.clientWidth < el.scrollWidth - 2;
    setOverflow((prev) => (prev.left === left && prev.right === right ? prev : { left, right }));
  }, []);

  useEffect(() => {
    const el = scroller.current;
    if (!el) return;
    measure();
    if (typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
  }, [measure]);

  // Keep the current view's link visible inside the horizontal scroller (without page scroll).
  useEffect(() => {
    const el = scroller.current;
    const link = el?.querySelector<HTMLElement>('[aria-current="page"]');
    if (!el || !link) return;
    const start = link.offsetLeft;
    const end = start + link.offsetWidth;
    if (start < el.scrollLeft) el.scrollLeft = Math.max(0, start - 24);
    else if (end > el.scrollLeft + el.clientWidth) el.scrollLeft = end - el.clientWidth + 24;
    measure();
  }, [current, measure, hasRun]);

  return (
    <nav className="view-nav" aria-label="Views">
      <div
        ref={scroller}
        className="view-nav__scroller"
        data-overflow-left={overflow.left || undefined}
        data-overflow-right={overflow.right || undefined}
        onScroll={measure}
      >
        <ul className="view-nav__list">
          {items.map((view, i) => {
            const divider = !isRunView(view.id) && i > 0;
            return (
              <li key={view.id} className={divider ? "view-nav__item view-nav__item--divided" : "view-nav__item"}>
                {view.unavailable ? (
                  <UnavailableLink label={view.label} reason={view.unavailable} current={view.id === current} />
                ) : (
                  <a
                    className="view-nav__link"
                    href={buildHash(view.id)}
                    aria-current={view.id === current ? "page" : undefined}
                    title={view.description}
                    onMouseEnter={() => preloadView(view.id)}
                    onFocus={() => preloadView(view.id)}
                  >
                    {view.label}
                  </a>
                )}
              </li>
            );
          })}
        </ul>
      </div>
      {overflow.right ? (
        <span className="view-nav__more" aria-hidden="true">
          <Icon name="chevron-right" size={14} />
        </span>
      ) : null}
      {synthetic && hasRun && isRunView(current) ? (
        <span className="view-nav__chip">
          <ProvenanceMark kind="simulated" label="Synthetic data" />
        </span>
      ) : null}
    </nav>
  );
}

/**
 * A view the analysis has no content for: shown (not hidden), reachable by keyboard for its
 * explanation, but not a link (aria-disabled, no href). The reason opens on hover, focus and tap.
 */
function UnavailableLink({ label, reason, current }: { label: string; reason: string; current: boolean }) {
  return (
    <Tooltip content={reason} description={reason}>
      {(props) => (
        <a
          {...props}
          ref={props.ref as Ref<HTMLAnchorElement>}
          role="link"
          tabIndex={0}
          aria-disabled="true"
          aria-current={current ? "page" : undefined}
          className="view-nav__link is-unavailable"
          onClick={(event) => {
            event.preventDefault();
            props.onClick(event);
          }}
        >
          <Icon name="unavailable" size={12} />
          {label}
          <span className="visually-hidden"> (not available for this analysis)</span>
        </a>
      )}
    </Tooltip>
  );
}
