import { useLayoutEffect, useRef, useState, type FocusEvent, type ReactNode } from "react";

// Native focus scrolling can leave a link partly clipped or entirely covered by the sticky heading.
function revealCell({ currentTarget, target }: FocusEvent<HTMLDivElement>) {
  if (!target.matches(":focus-visible")) return; // Do not move a clicked link before pointer-up.
  const heading = target.closest("tr")?.firstElementChild;
  if (!heading || heading.contains(target)) return;
  const cell = target.getBoundingClientRect();
  const left = heading.getBoundingClientRect().right + 4;
  const right = currentTarget.getBoundingClientRect().right - 4;
  if (cell.left < left) currentTarget.scrollLeft += Math.floor(cell.left - left);
  else if (cell.right > right) currentTarget.scrollLeft += Math.ceil(cell.right - right);
}

/** Keep the first column and keyboard access to the full measurements on narrow screens. */
export function Table({ title, children }: { title: string; children: ReactNode }) {
  const wrap = useRef<HTMLDivElement>(null);
  const [wide, setWide] = useState(false);
  useLayoutEffect(() => {
    const node = wrap.current!;
    const measure = () => setWide(node.scrollWidth > node.clientWidth + 1);
    const observer = new ResizeObserver(measure);
    observer.observe(node);
    observer.observe(node.firstElementChild!);
    measure();
    return () => observer.disconnect();
  }, []);
  return <>
    {wide && <span className="vl-scroll">Scroll table sideways to compare →</span>}
    <div className="vl-table" ref={wrap} tabIndex={wide ? 0 : undefined}
      onFocus={wide ? revealCell : undefined}
      role={wide ? "region" : undefined} aria-label={wide ? title + ", horizontally scrollable" : undefined}>
      <table aria-label={title}>{children}</table>
    </div>
  </>;
}
