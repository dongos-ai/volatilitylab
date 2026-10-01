/**
 * In-view navigation shared by the views: the "On this page" index and focusSection(). Buttons,
 * not #anchors: the hash is the app's route. Moving to a section is instant (no smooth scroll),
 * lands the heading clear of the sticky view nav (scroll-margin in common.css) and moves focus to
 * the heading so keyboard and screen-reader users continue from there.
 *
 * The index is part of the full evidence: it is shown in Detailed mode only (the Simple view is
 * short enough to read top to bottom, and most of its targets are hidden there).
 */
import "./common.css";
import { useCallback } from "react";
import { useViewMode } from "../../components";

/** Scroll the section with this id (or its `${id}-title` heading) into view and focus its heading. */
export function focusSection(id: string): void {
  const section = document.getElementById(id);
  const heading =
    document.getElementById(`${id}-title`) ?? section?.querySelector<HTMLElement>("h2, h3") ?? null;
  const target = section ?? heading;
  if (!target) return;
  target.scrollIntoView({ block: "start", inline: "nearest", behavior: "auto" });
  if (heading) {
    heading.setAttribute("tabindex", "-1");
    heading.focus({ preventScroll: true });
  }
}

export interface JumpItem {
  id: string;
  label: string;
}

/** "On this page" (Detailed mode): one row of text buttons (wraps on wide views, scrolls in its own row on phones). */
export function JumpList({ items, label = "Sections of this view" }: { items: JumpItem[]; label?: string }) {
  const { detailed } = useViewMode();
  const jump = useCallback((id: string) => focusSection(id), []);
  if (!detailed || items.length === 0) return null;
  return (
    <nav className="vw-jump" aria-label={label}>
      <span className="vw-jump__label" aria-hidden="true">
        On this page
      </span>
      <ul className="vw-jump__list" role="list">
        {items.map((item) => (
          <li key={item.id}>
            <button type="button" className="vw-jump__link" onClick={() => jump(item.id)}>
              {item.label}
            </button>
          </li>
        ))}
      </ul>
    </nav>
  );
}
