import type { ReactNode } from "react";
import { toMessage } from "../api/client";
import type { Message } from "../api/types";
import { STALE_BUILD_TEXT, STALE_BUILD_TITLE, isStaleChunkError } from "../lib/staleBuild";
import { Callout } from "./Callout";

export interface ErrorPanelProps {
  /** An ApiRequestError, Error, backend Message or plain text. */
  error: unknown;
  /** Heading that says what failed ("The forecasts could not be loaded"). */
  title?: string;
  onRetry?: () => void;
  retryLabel?: string;
  children?: ReactNode;
  className?: string;
}

function asMessage(error: unknown, title?: string): Message {
  if (typeof error === "string") return { kind: "error", title: title ?? "Something went wrong", text: error };
  if (typeof error === "object" && error !== null && "kind" in error && "text" in error) {
    const m = error as Message;
    return title ? { ...m, title } : m;
  }
  return toMessage(error, title);
}

/** An error state that says what failed and what to do; the server's message is shown as is. */
export function ErrorPanel({ error, title, onRetry, retryLabel = "Try again", children, className }: ErrorPanelProps) {
  // A chunk from an older build cannot be retried: say so and offer a page reload instead.
  if (isStaleChunkError(error)) {
    return (
      <div className={["error-panel", className].filter(Boolean).join(" ")} role="alert">
        <Callout message={{ kind: "warning", title: STALE_BUILD_TITLE, text: STALE_BUILD_TEXT }} />
        <button type="button" className="btn btn--secondary btn--sm error-panel__retry" onClick={() => window.location.reload()}>
          Reload the page
        </button>
      </div>
    );
  }
  const message = asMessage(error, title);
  return (
    <div className={["error-panel", className].filter(Boolean).join(" ")} role="alert">
      <Callout message={message}>{children}</Callout>
      {onRetry ? (
        <button type="button" className="btn btn--secondary btn--sm error-panel__retry" onClick={onRetry}>
          {retryLabel}
        </button>
      ) : null}
    </div>
  );
}
