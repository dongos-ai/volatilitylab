import type { ReactNode } from "react";
import type { ComparisonVerdict, Message } from "../api/types";
import { fmtDate, fmtInt, fmtPValue, fmtPercentValue } from "../lib/format";
import { Markdown } from "../lib/markdown";
import { Disclosure } from "./Disclosure";
import { Icon, type IconName } from "./Icon";

export type CalloutKind = Message["kind"];

const KIND_ICON: Record<CalloutKind, IconName> = { info: "info", success: "success", warning: "warning", error: "error" };
const KIND_LABEL: Record<CalloutKind, string> = { info: "Note", success: "Success", warning: "Caution", error: "Error" };

export interface CalloutProps {
  kind?: CalloutKind;
  title?: ReactNode;
  children?: ReactNode;
  /** A backend Message (text is Markdown); its title, extra advice and details are rendered too. */
  message?: Message;
  /** Extra advice rendered as a list. */
  extra?: string[];
  /** Technical details (e.g. a traceback) in a closed disclosure. */
  details?: string | null;
  className?: string;
  /** Screen-reader prefix announcing the kind ("Error: ..."). Default true. */
  announceKind?: boolean;
}

/** A message box: icon + title + text for info / success / warning / error (never colour alone). */
export function Callout({ kind, title, children, message, extra, details, className, announceKind = true }: CalloutProps) {
  const k: CalloutKind = kind ?? message?.kind ?? "info";
  const heading = title ?? message?.title ?? null;
  const advice = extra ?? message?.extra ?? [];
  const tech = details ?? message?.details ?? null;
  return (
    <div className={["callout", `callout--${k}`, className].filter(Boolean).join(" ")}>
      <Icon name={KIND_ICON[k]} className="callout__icon" size={18} />
      <div className="callout__content">
        {heading ? (
          <p className="callout__title">
            {announceKind ? <span className="visually-hidden">{KIND_LABEL[k]}: </span> : null}
            {heading}
          </p>
        ) : announceKind ? (
          <span className="visually-hidden">{KIND_LABEL[k]}: </span>
        ) : null}
        {message ? <Markdown source={message.text} className="callout__text" /> : null}
        {children ? <div className="callout__text">{children}</div> : null}
        {advice.length > 0 ? (
          <ul className="callout__extra">
            {advice.map((item, i) => (
              <li key={i}>
                <Markdown source={item} inline />
              </li>
            ))}
          </ul>
        ) : null}
        {tech ? (
          <Disclosure summary="Technical details" variant="inline" className="callout__details">
            <pre className="callout__pre">{tech}</pre>
          </Disclosure>
        ) : null}
      </div>
    </div>
  );
}

/**
 * Relative loss change in words, as the backend's describe_change does: improvement_pct > 0 means
 * the model's loss is LOWER (better). Words avoid the ambiguity of a signed "improvement".
 */
export function describeLossChange(improvementPct: number | null | undefined): string {
  if (improvementPct === null || improvementPct === undefined || !Number.isFinite(improvementPct)) return "not comparable";
  if (improvementPct > 0) return `${fmtPercentValue(Math.abs(improvementPct), 1)} lower`;
  if (improvementPct < 0) return `${fmtPercentValue(Math.abs(improvementPct), 1)} higher`;
  return "equal";
}

const VERDICT_STYLE: Record<string, { kind: "positive" | "negative" | "neutral"; icon: IconName; label: string }> = {
  better: { kind: "positive", icon: "check", label: "Better" },
  worse: { kind: "negative", icon: "cross", label: "Worse" },
};

/**
 * One model-vs-baseline verdict. "worse" results get the same prominence as "better" ones; a
 * non-significant difference is labelled "No clear difference", never implied to be a win.
 */
export function VerdictCallout({ verdict, className }: { verdict: ComparisonVerdict; className?: string }) {
  const style = VERDICT_STYLE[verdict.verdict.toLowerCase()] ?? { kind: "neutral" as const, icon: "flat" as IconName, label: "No clear difference" };
  return (
    <div className={["verdict", `verdict--${style.kind}`, className].filter(Boolean).join(" ")}>
      <p className="verdict__head">
        <span className="verdict__badge">
          <Icon name={style.icon} size={14} />
          {style.label}
        </span>
        <span className="verdict__vs">vs {verdict.baseline_label}</span>
      </p>
      <p className="verdict__sentence">{verdict.sentence}</p>
      <dl className="verdict__stats">
        <div>
          <dt>Model forecast error (QLIKE) vs baseline</dt>
          <dd>{describeLossChange(verdict.improvement_pct)}</dd>
        </div>
        <div>
          <dt>Test p-value (Diebold-Mariano)</dt>
          <dd>{fmtPValue(verdict.pvalue)}</dd>
        </div>
        <div>
          <dt>Forecasts compared</dt>
          <dd>{fmtInt(verdict.n)}</dd>
        </div>
        <div>
          <dt>Period tested</dt>
          <dd>
            {fmtDate(verdict.start)} to {fmtDate(verdict.end)}
          </dd>
        </div>
      </dl>
    </div>
  );
}

/** Messages of the last action (success, cached, warnings, errors), newest action only. */
export function MessageList({ messages, onDismiss }: { messages: Message[]; onDismiss?: () => void }) {
  return (
    <div className="message-list" aria-live="polite">
      {messages.map((m, i) => (
        <Callout key={`${m.kind}-${i}-${m.text.slice(0, 24)}`} message={m} />
      ))}
      {messages.length > 0 && onDismiss ? (
        <button type="button" className="btn btn--quiet btn--sm message-list__dismiss" onClick={onDismiss}>
          Hide these messages
        </button>
      ) : null}
    </div>
  );
}
