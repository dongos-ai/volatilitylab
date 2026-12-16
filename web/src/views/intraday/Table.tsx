import { useLayoutEffect, useRef, useState, type ReactNode } from "react";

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
      role={wide ? "region" : undefined} aria-label={wide ? title + ", horizontally scrollable" : undefined}>
      <table aria-label={title}>{children}</table>
    </div>
  </>;
}
