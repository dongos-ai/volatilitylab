/**
 * The ticker list: chips plus the shared ticker search (components/TickerSearchInput, an ARIA 1.2
 * combobox). Typing searches the built-in list at once and every stock and ETF online after a
 * short pause (name or symbol, with a Stock / ETF tag and the exchange); picking a match adds its
 * symbol exactly as the provider lists it.
 *
 * Lists still work: commas or semicolons turn typed symbols into chips while typing; a pasted list
 * ("spy, qqq aapl") becomes chips at once. Spaces do not split while typing, so a company name such
 * as "toyota motor" can be searched. Return with the list open and the text not one of the listed
 * symbols highlights the first match (TickerSearchInput); Return with the list closed adds what is
 * typed (spaces separate too). Leaving the field adds what is typed, except text that looks like a
 * name (inner spaces, no comma): it stays in the field with a notice, never the chips TOYOTA and
 * MOTOR (compareModel "blur"). Backspace in the empty input removes the last chip.
 * Each chip shows its check (GET /api/tickers/validate); a symbol is never rewritten.
 * The state lives in the parent (tickerDraftReducer), so this component only renders and relays.
 */
import { useRef, useState, type ClipboardEvent, type KeyboardEvent } from "react";
import { HelpTip, Icon, TickerSearchInput } from "../../components";
import { MAX_WATCHLIST } from "../../lib/watchlist";
import { suggestionSummary, type BuiltinTicker, type TickerSuggestion } from "../../lib/tickerSearch";
import { TICKERS_HELP, TICKERS_HINT, TICKERS_PLACEHOLDER } from "./compareCopy";
import type { TickerCheck, TickerDraft, TickerDraftAction } from "./compareModel";

export interface TickerListInputProps {
  id: string;
  draft: TickerDraft;
  dispatch: (action: TickerDraftAction) => void;
  checks: Readonly<Record<string, TickerCheck>>;
  /** Problems the server reported for a symbol (422), shown under the field. */
  serverErrors: readonly { symbol: string; text: string }[];
  /** id of the form's current message (a refusal or error), read with the input while it is shown. */
  messageId?: string;
  /** Meta.options.tickers: suggested at once, before the online answer. */
  builtin: readonly BuiltinTicker[] | undefined;
}

function chipState(check: TickerCheck | undefined, picked: TickerSuggestion | undefined): { className: string; hidden: string; title: string | undefined } {
  // A picked search result describes itself ("Vodafone Group Plc · Stock · London").
  const described = picked ? suggestionSummary(picked) : "";
  switch (check?.status) {
    case "invalid":
      return { className: "cmp-chip--invalid", hidden: ", not a valid symbol", title: undefined };
    case "checking":
      return { className: "cmp-chip--checking", hidden: `${described ? `, ${described}` : ""}, being checked`, title: described || undefined };
    case "ok": {
      const text = described || check.name || "";
      return { className: "", hidden: text ? `, ${text}` : "", title: text || undefined };
    }
    default:
      return {
        className: "",
        hidden: `${described ? `, ${described}` : ""}, not checked yet (the server checks it when the comparison runs)`,
        title: described || undefined,
      };
  }
}

export function TickerListInput({ id, draft, dispatch, checks, serverErrors, messageId, builtin }: TickerListInputProps) {
  const inputRef = useRef<HTMLInputElement>(null);
  // Search results picked in this session: their name, type and exchange describe the chip.
  const [picked, setPicked] = useState<Record<string, TickerSuggestion>>({});
  const hintId = `${id}-hint`;
  const errorsId = `${id}-errors`;
  const count = draft.tickers.length;

  const invalid = draft.tickers
    .map((symbol) => ({ symbol, check: checks[symbol] }))
    .filter((x): x is { symbol: string; check: Extract<TickerCheck, { status: "invalid" }> } => x.check?.status === "invalid");
  const problems = [
    ...invalid.map((x) => ({ symbol: x.symbol, text: x.check.error })),
    ...serverErrors.filter((e) => draft.tickers.includes(e.symbol) && !invalid.some((x) => x.symbol === e.symbol)),
  ];

  // Runs before the search box's own keys: Backspace in the empty input removes the last chip.
  const onKeyDown = (event: KeyboardEvent<HTMLInputElement>): void => {
    if (event.key === "Backspace" && draft.text === "" && count > 0) {
      event.preventDefault();
      dispatch({ type: "removeLast" });
    }
  };

  const onPaste = (event: ClipboardEvent<HTMLInputElement>): void => {
    const text = event.clipboardData.getData("text");
    if (text === "") return;
    event.preventDefault();
    dispatch({ type: "paste", text });
  };

  const onPick = (s: TickerSuggestion): void => {
    setPicked((prev) => ({ ...prev, [s.symbol]: s }));
    // The provider's symbol exactly; what was typed to find it (a name) is replaced by the chip.
    dispatch({ type: "pick", symbol: s.symbol });
  };

  const remove = (symbol: string): void => {
    dispatch({ type: "remove", symbol });
    inputRef.current?.focus();
  };

  const placeholder = count === 0 ? TICKERS_PLACEHOLDER.empty : count < MAX_WATCHLIST ? TICKERS_PLACEHOLDER.more : TICKERS_PLACEHOLDER.full;

  return (
    <div className={["field", "cmp-tickers", problems.length > 0 ? "field--invalid" : ""].filter(Boolean).join(" ")}>
      <div className="field__label-row">
        <label htmlFor={id} className="field__label">
          Tickers
        </label>
        <HelpTip text={TICKERS_HELP} label="Tickers" />
        <span className="field__aside cmp-tickers__count" aria-hidden="true">
          {count} of {MAX_WATCHLIST}
        </span>
      </div>
      {/* A click anywhere in the box focuses the input (the chips' own buttons still work). The box
          is the search list's anchor, so the list opens under the whole box. */}
      <div
        className="cmp-tickers__box"
        onMouseDown={(event) => {
          if (event.target === event.currentTarget) {
            event.preventDefault();
            inputRef.current?.focus();
          }
        }}
      >
        {count > 0 ? (
          <ul className="cmp-chips" aria-label={`Tickers to compare, ${count} of ${MAX_WATCHLIST}`}>
            {draft.tickers.map((symbol) => {
              const check = checks[symbol];
              const state = chipState(check, picked[symbol]);
              return (
                <li key={symbol} className={["cmp-chip", state.className].filter(Boolean).join(" ")} title={state.title}>
                  {check?.status === "invalid" ? <Icon name="error" size={14} className="cmp-chip__icon" /> : null}
                  {check?.status === "checking" ? <Icon name="clock" size={14} className="cmp-chip__icon" /> : null}
                  <span className="cmp-chip__symbol">{symbol}</span>
                  <span className="visually-hidden">{state.hidden}</span>
                  <button type="button" className="cmp-chip__remove" aria-label={`Remove ${symbol}`} onClick={() => remove(symbol)}>
                    <Icon name="close" size={12} />
                  </button>
                </li>
              );
            })}
          </ul>
        ) : null}
        <TickerSearchInput
          id={id}
          inputRef={inputRef}
          value={draft.text}
          onChange={(text) => dispatch({ type: "input", text, keepSpaces: true })}
          onPick={onPick}
          onEnter={() => dispatch({ type: "commit" })}
          onKeyDown={onKeyDown}
          onPaste={onPaste}
          onBlur={() => {
            if (draft.text.trim() !== "") dispatch({ type: "blur" });
          }}
          builtin={builtin}
          chosen={draft.tickers}
          decorations={false}
          popupAnchor="container"
          className="cmp-tickers__search"
          inputClassName="cmp-tickers__input"
          placeholder={placeholder}
          listLabel="Stocks and ETFs to add"
          ariaDescribedBy={[hintId, problems.length > 0 ? errorsId : null, messageId ?? null].filter(Boolean).join(" ")}
          ariaInvalid={problems.length > 0}
        />
      </div>
      <p id={hintId} className="field__hint">
        {TICKERS_HINT}
      </p>
      {problems.length > 0 ? (
        <ul id={errorsId} className="cmp-tickers__errors">
          {problems.map((p) => (
            <li key={p.symbol} className="field__error">
              <Icon name="error" size={14} />
              <span>
                <strong>{p.symbol}</strong>: {p.text}{" "}
                <button type="button" className="link-button" onClick={() => remove(p.symbol)}>
                  Remove {p.symbol}
                </button>
              </span>
            </li>
          ))}
        </ul>
      ) : null}
      <p className="visually-hidden" aria-live="polite">
        {draft.notice ?? ""}
      </p>
    </div>
  );
}
