/**
 * The research setup's ticker field: a label, the search combobox (components/TickerSearchInput:
 * built-in matches at once, online stocks and ETFs after a short pause, with type and exchange)
 * and a status line.
 *
 * The text is never rewritten: a picked suggestion sets the provider's symbol exactly, and any
 * typed symbol stays possible; the server only trims and upper-cases it. A symbol outside the
 * built-in list is checked with GET /api/tickers/validate (the result is shown, not applied).
 * The status line keeps its height, so nothing below the field moves while typing.
 *
 * While the suggestions are open, text that is neither a built-in symbol nor the picked one may be
 * a name being searched ("toyota"), so the status says so (pick a match, or Escape and then Enter
 * to use the text as a symbol) instead of "Custom symbol ... It will be used as TOYOTA", and the
 * status line is not a live region then: the list's own live region already announces the count.
 * Enter on such text highlights the first match rather than starting a run (TickerSearchInput).
 */
import { useEffect, useState } from "react";
import { useTickerValidation } from "../api/hooks";
import type { Meta } from "../api/types";
import { HelpTip } from "../components/GlossaryTerm";
import { Icon } from "../components/Icon";
import { TickerSearchInput } from "../components/TickerSearchInput";
import { currencyInfo } from "../lib/money";
import { nameSearchStatus, suggestionSummary, type TickerSuggestion } from "../lib/tickerSearch";
import { FieldError, describedBy } from "./fields";

type TickerOption = Meta["options"]["tickers"][number];

export interface TickerComboboxProps {
  id: string;
  label: string;
  value: string;
  onChange: (value: string) => void;
  options: TickerOption[];
  help?: string | null;
  error?: string | null;
  disabled?: boolean;
  /** Reports the server-side validation error of a custom symbol (null when fine or unknown). */
  onValidation?: (error: string | null) => void;
  /** "lg": the big quick-start search (larger text and control). Default "md". */
  size?: "md" | "lg";
  placeholder?: string;
  /** Show the "The list is a convenience, not a recommendation." note (default true). */
  showNote?: boolean;
  /** Called on Enter when no suggestion is highlighted (e.g. start the analysis). */
  onSubmit?: () => void;
}

/** "Vodafone Group Plc · Stock · LSE · prices in British pence (1/100 of a pound)". */
function pickedText(s: TickerSuggestion): string {
  const parts = [suggestionSummary(s)];
  if (s.currency) {
    const info = currencyInfo(s.currency);
    parts.push(`prices in ${info.kind === "iso" ? info.code : info.label}`);
  }
  return parts.filter(Boolean).join(" · ");
}

export function TickerCombobox({
  id,
  label,
  value,
  onChange,
  options,
  help,
  error,
  disabled,
  onValidation,
  size = "md",
  placeholder = "Search a name or type a symbol",
  showNote = true,
  onSubmit,
}: TickerComboboxProps) {
  // The last suggestion picked (online results carry a name, type and exchange the validation
  // endpoint does not know). It describes the field only while the text is still that symbol.
  const [picked, setPicked] = useState<TickerSuggestion | null>(null);
  // While the suggestions are open the text may be a name being searched ("apple inc"): a
  // symbol-format error is held back until the list closes (it still blocks a run).
  const [listOpen, setListOpen] = useState(false);
  const trimmed = value.trim();
  const known = options.find((o) => o.symbol.toLowerCase() === trimmed.toLowerCase());
  const pick = picked && picked.symbol === trimmed ? picked : null;
  const check = useTickerValidation(value, !known && trimmed !== "");
  const statusId = `${id}-status`;

  let status: { tone: "ok" | "info" | "error"; text: string } | null = null;
  if (known) status = { tone: "ok", text: pick ? pickedText({ ...pick, name: pick.name || known.name }) : known.name };
  else if (trimmed !== "" && check.symbol === trimmed) {
    // The same text while checking and once checked, so a picked match is not announced twice.
    if (check.status === "checking") status = pick ? { tone: "ok", text: `${pickedText(pick)}.` } : { tone: "info", text: "Checking the symbol…" };
    else if (check.status === "unavailable")
      status = { tone: "info", text: pick ? `${pickedText(pick)}. It could not be checked now; the run will check it.` : "Custom symbol. It could not be checked now; the run will check it." };
    else if (check.status === "done" && check.result) {
      const r = check.result;
      if (!r.ok) status = { tone: "error", text: r.error ?? "This symbol is not valid." };
      else {
        const used = r.symbol && r.symbol !== trimmed ? ` It will be used as ${r.symbol}.` : "";
        const described = pick ? `${pickedText(pick)}.` : r.known_name ? `${r.known_name}.` : "Custom symbol: its price history is checked when you run.";
        status = { tone: "ok", text: described + used };
      }
    }
  }
  const validationError = status?.tone === "error" ? status.text : null;
  // While the list is open the text may be a name being searched: it is not "the symbol" yet.
  // (A symbol-format error is held back until the list closes; it still blocks a run.)
  if (listOpen && trimmed !== "" && !known && !pick) status = { tone: "info", text: nameSearchStatus(trimmed) };
  else if (validationError && listOpen) status = { tone: "info", text: "Searching by name: pick a match from the list, or type a symbol such as VOD.L." };
  const shownError = error ?? (listOpen ? null : validationError);

  useEffect(() => {
    onValidation?.(validationError);
  }, [validationError, onValidation]);

  return (
    <div className={["field", "combo", size === "lg" ? "combo--lg" : "", shownError ? "field--invalid" : ""].filter(Boolean).join(" ")}>
      <div className="field__label-row">
        <label htmlFor={id} className="field__label">
          {label}
        </label>
        <HelpTip text={help} label={label} />
      </div>
      <TickerSearchInput
        id={id}
        value={value}
        onChange={(text) => {
          onChange(text);
        }}
        onPick={(s) => {
          setPicked(s);
          onChange(s.symbol);
        }}
        builtin={options}
        onEnter={onSubmit}
        onOpenChange={setListOpen}
        size={size}
        placeholder={placeholder}
        disabled={disabled}
        ariaDescribedBy={describedBy(status && status.tone !== "error" ? statusId : null, shownError ? `${id}-error` : null)}
        ariaInvalid={Boolean(shownError)}
        listLabel={`${label} suggestions`}
      />
      {/* Always rendered (one line tall at least) so the layout does not jump while typing. Not a
          live region while the list is open: the list announces its own count. */}
      <p
        id={statusId}
        className={`field__hint combo__status tsearch-status${status && status.tone !== "error" ? ` combo__status--${status.tone}` : ""}`}
        aria-live={listOpen ? "off" : "polite"}
      >
        {status && status.tone !== "error" ? (
          <>
            {status.tone === "ok" ? <Icon name="check" size={14} /> : <Icon name="info" size={14} />}
            <span>{status.text}</span>
          </>
        ) : null}
      </p>
      {shownError ? <FieldError id={`${id}-error`} message={shownError} /> : null}
      {showNote ? <p className="field__hint combo__note">Suggestions are a convenience, not a recommendation.</p> : null}
    </div>
  );
}
