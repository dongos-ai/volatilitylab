/**
 * Says out loud and on screen that "Show full evidence" switched the whole app to the Detailed
 * view (it is remembered in this browser), and offers the way back next to the content:
 * "Back to the simple view" switches back and returns focus to the button that started it.
 *
 * The polite live region is always mounted, so the switch is announced; the notice itself sticks
 * to the bottom of the main column while it is open (above the phone's "Research setup" button).
 * It closes on "Back to the simple view", on its close button, or on any explicit choice on the
 * Simple / Detailed switch. Nothing animates.
 */
import { Icon } from "../components/Icon";
import { backToSimple, clearEvidenceNotice, useEvidenceNotice, useViewModeValue } from "../state/viewMode";

export const EVIDENCE_NOTICE_TEXT = "Showing the Detailed view on every page.";
export const EVIDENCE_NOTICE_BACK = "Back to the simple view";

export function EvidenceModeNotice() {
  const notice = useEvidenceNotice();
  const mode = useViewModeValue();
  const open = notice !== null && mode === "detailed";
  return (
    <>
      <p className="visually-hidden" aria-live="polite">
        {open ? `${EVIDENCE_NOTICE_TEXT} ${EVIDENCE_NOTICE_BACK} is at the bottom of the page.` : ""}
      </p>
      {open ? (
        <div className="evidence-notice" role="group" aria-label="Detail level">
          <Icon name="info" size={16} className="evidence-notice__icon" />
          <p className="evidence-notice__text">{EVIDENCE_NOTICE_TEXT}</p>
          <button type="button" className="btn btn--secondary btn--sm evidence-notice__back" onClick={() => backToSimple(notice.returnKey)}>
            {EVIDENCE_NOTICE_BACK}
          </button>
          <button type="button" className="icon-button evidence-notice__close" aria-label="Keep the Detailed view and close this note" onClick={clearEvidenceNotice}>
            <Icon name="close" size={14} />
          </button>
        </div>
      ) : null}
    </>
  );
}
