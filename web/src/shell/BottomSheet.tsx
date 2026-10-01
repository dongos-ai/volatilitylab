import { useEffect, useId, useRef, type ReactNode, type RefObject } from "react";
import { Icon } from "../components/Icon";

export interface BottomSheetProps {
  open: boolean;
  onClose: () => void;
  title: string;
  /** Focus returns here when the sheet closes (the button that opened it). */
  returnFocusRef?: RefObject<HTMLElement | null>;
  children: ReactNode;
}

/**
 * A modal bottom sheet built on the native <dialog>: showModal() makes the page behind inert
 * (focus stays inside), Esc closes it, a click on the backdrop closes it, and focus returns to
 * the opener. The slide-up uses transform/opacity only and is off under reduced motion.
 */
export function BottomSheet({ open, onClose, title, returnFocusRef, children }: BottomSheetProps) {
  const ref = useRef<HTMLDialogElement>(null);
  const titleId = useId();
  const onCloseRef = useRef(onClose);
  onCloseRef.current = onClose;

  useEffect(() => {
    const dialog = ref.current;
    if (!dialog) return;
    if (open && !dialog.open) {
      if (typeof dialog.showModal === "function") dialog.showModal();
      else dialog.setAttribute("open", "");
    } else if (!open && dialog.open) {
      dialog.close();
    }
  }, [open]);

  useEffect(() => {
    const dialog = ref.current;
    if (!dialog) return;
    const handleClose = (): void => {
      onCloseRef.current();
      const target = returnFocusRef?.current;
      if (target) setTimeout(() => target.focus(), 0);
    };
    dialog.addEventListener("close", handleClose);
    return () => dialog.removeEventListener("close", handleClose);
  }, [returnFocusRef]);

  useEffect(
    () => () => {
      // Unmounting while open (e.g. the window grew past the phone breakpoint).
      if (ref.current?.open) ref.current.close();
    },
    [],
  );

  return (
    <dialog
      ref={ref}
      className="sheet"
      aria-labelledby={titleId}
      onClick={(event) => {
        const dialog = ref.current;
        if (!dialog || event.target !== dialog) return;
        const r = dialog.getBoundingClientRect();
        const inside = event.clientX >= r.left && event.clientX <= r.right && event.clientY >= r.top && event.clientY <= r.bottom;
        if (!inside) dialog.close();
      }}
    >
      <div className="sheet__head">
        <span className="sheet__grip" aria-hidden="true" />
        <h2 id={titleId} className="sheet__title">
          {title}
        </h2>
        <button type="button" className="icon-button" aria-label={`Close ${title.toLowerCase()}`} onClick={() => ref.current?.close()}>
          <Icon name="close" />
        </button>
      </div>
      <div className="sheet__body">{open ? children : null}</div>
    </dialog>
  );
}
