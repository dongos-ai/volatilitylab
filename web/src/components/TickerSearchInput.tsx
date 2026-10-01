/**
 * Ticker search input: an ARIA 1.2 combobox (input + listbox, aria-activedescendant) that
 * suggests stocks and ETFs while typing and never rewrites what was typed.
 *
 * - Built-in matches (Meta.options.tickers) appear at once; online matches from
 *   GET /api/tickers/search follow ~250 ms after the last keystroke (stale requests are aborted),
 *   appended below, so rows never jump (useTickerSearch in api/hooks.ts).
 * - Each row: symbol, name, a "Stock" / "ETF" tag (text) and the exchange.
 * - The server's note ("Online search is unavailable right now; ...") shows under the rows.
 * - Keys: Down / Up move through the rows (Down opens the list), Enter picks the highlighted
 *   row. With no row highlighted, Enter calls onEnter when what was typed is one of the listed
 *   symbols (or the list is closed or empty); when it is not (a name being searched, such as
 *   "toyota"), the first Enter only highlights the first match and says so, so a name is never
 *   run or added as a symbol by accident: a second Enter picks the match, and Escape then Enter
 *   uses the text as typed. While nothing is listed yet because the online search is still on its
 *   way, Enter waits for the matches in the same way (and says so). Escape closes the list, Tab
 *   leaves it.
 * - The number of suggestions is announced politely 300 ms after the list changes, including
 *   while the online search is still on its way ("3 suggestions. Searching online for more.").
 * - The list is an overlay and its footer line is always present, so nothing below the field
 *   moves while results arrive.
 *
 * The research setup uses it through shell/TickerCombobox (label, validation, error); the compare
 * view can use it inside its chip box (decorations={false}, popupAnchor="container").
 */
import {
  useCallback,
  useEffect,
  useId,
  useRef,
  useState,
  type ClipboardEvent,
  type KeyboardEvent,
  type MutableRefObject,
  type RefObject,
} from "react";
import { useTickerSearch } from "../api/hooks";
import {
  SEARCH_LIMIT,
  SEARCH_NO_MATCH,
  enterHighlight,
  firstMatchAnnouncement,
  searchAnnouncement,
  stillSearchingAnnouncement,
  suggestionAccessibleName,
  symbolSlug,
  typeLabel,
  type BuiltinTicker,
  type TickerSuggestion,
} from "../lib/tickerSearch";
import { Icon } from "./Icon";

export interface TickerSearchInputProps {
  id: string;
  /** Text in the input: exactly what the user typed (never rewritten). */
  value: string;
  onChange: (text: string) => void;
  /** A suggestion was chosen (click, or Enter on the highlighted row). */
  onPick: (suggestion: TickerSuggestion) => void;
  /** Meta.options.tickers: matched instantly, before the online answer. */
  builtin: readonly BuiltinTicker[] | undefined;
  /**
   * Enter with no highlighted suggestion (e.g. start the analysis, or add the typed symbol). Not
   * called while the list is open and the typed text is not one of the listed symbols: that Enter
   * highlights the first match instead (see the keys above).
   */
  onEnter?: () => void;
  /** Runs before the built-in key handling; call event.preventDefault() to skip that handling. */
  onKeyDown?: (event: KeyboardEvent<HTMLInputElement>) => void;
  onPaste?: (event: ClipboardEvent<HTMLInputElement>) => void;
  /** Focus left the input (the list has closed). */
  onBlur?: () => void;
  /** The suggestion list opened or closed (e.g. hold back a validation error while searching by name). */
  onOpenChange?: (open: boolean) => void;
  /** Text to search for (default: `value`); e.g. the unfinished symbol of a chip input. */
  query?: string;
  /** "lg": the big quick-start search. Default "md". */
  size?: "md" | "lg";
  placeholder?: string;
  disabled?: boolean;
  /** Accessible name when no <label htmlFor={id}> exists. */
  ariaLabel?: string;
  ariaDescribedBy?: string;
  ariaInvalid?: boolean;
  /** Class of the <input> (default "input combo__input"). */
  inputClassName?: string;
  className?: string;
  /** Search icon and the show-list button (default true; a chip box turns them off). */
  decorations?: boolean;
  /** An empty query lists the built-in tickers (default true). */
  emptyShowsAll?: boolean;
  /**
   * "self" (default): the list opens under this input. "container": under the nearest positioned
   * ancestor (give the host box `position: relative`), e.g. the whole chip box of Compare.
   */
  popupAnchor?: "self" | "container";
  inputRef?: RefObject<HTMLInputElement | null>;
  /** Accessible name of the list (default "Ticker suggestions"). */
  listLabel?: string;
  /** Online results requested (1..20, default 10). */
  limit?: number;
  /** Symbols already chosen (e.g. Compare's chips): marked "added" in the list. */
  chosen?: readonly string[];
  /** The symbol currently chosen in the field (marked in the list); default: the trimmed value. */
  currentSymbol?: string | null;
}

export function TickerSearchInput({
  id,
  value,
  onChange,
  onPick,
  builtin,
  onEnter,
  onKeyDown,
  onPaste,
  onBlur,
  onOpenChange,
  query,
  size = "md",
  placeholder = "Search a name or type a symbol",
  disabled,
  ariaLabel,
  ariaDescribedBy,
  ariaInvalid,
  inputClassName,
  className,
  decorations = true,
  emptyShowsAll = true,
  popupAnchor = "self",
  inputRef,
  listLabel = "Ticker suggestions",
  limit = SEARCH_LIMIT,
  chosen,
  currentSymbol,
}: TickerSearchInputProps) {
  const listId = `${useId()}-list`;
  const ownRef = useRef<HTMLInputElement | null>(null);
  const [open, setOpen] = useState(false);
  const [showAll, setShowAll] = useState(false);
  const [activeSymbol, setActiveSymbol] = useState<string | null>(null);
  const [announcement, setAnnouncement] = useState("");

  const text = showAll ? "" : (query ?? value);
  const search = useTickerSearch(text, builtin, { enabled: open && !disabled, limit, emptyShowsAll });
  const items = open ? search.suggestions : [];
  const activeIndex = activeSymbol === null ? -1 : items.findIndex((s) => s.symbol === activeSymbol);
  const optionId = (s: TickerSuggestion): string => `${listId}-o-${symbolSlug(s.symbol)}`;
  const active = activeIndex >= 0 ? items[activeIndex] : undefined;
  const activeId = open && active ? optionId(active) : undefined;
  const current = (currentSymbol ?? value).trim();
  const chosenSet = new Set(chosen ?? []);

  const setRef = useCallback(
    (node: HTMLInputElement | null) => {
      ownRef.current = node;
      if (inputRef) (inputRef as MutableRefObject<HTMLInputElement | null>).current = node;
    },
    [inputRef],
  );

  useEffect(() => {
    if (activeId) document.getElementById(activeId)?.scrollIntoView({ block: "nearest" });
  }, [activeId]);

  useEffect(() => {
    onOpenChange?.(open);
  }, [open, onOpenChange]);

  // Announce the number of suggestions 300 ms after the list changes (not on every keystroke).
  // Built-in matches are announced at once, without waiting for the online answer, which can take
  // several seconds ("3 suggestions. Searching online for more."); nothing is said while searching
  // with an empty list. Enter's own announcement cancels a pending count (see handleKeyDown).
  const count = items.length;
  const announceTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
  useEffect(() => {
    if (!open) {
      setAnnouncement("");
      return;
    }
    if (search.status === "searching" && count === 0) return;
    const timer = setTimeout(() => {
      announceTimer.current = null;
      setAnnouncement(searchAnnouncement(count, search.status, search.note));
    }, 300);
    announceTimer.current = timer;
    return () => {
      clearTimeout(timer);
      if (announceTimer.current === timer) announceTimer.current = null;
    };
  }, [open, count, search.status, search.note, search.query]);

  const close = (): void => {
    setOpen(false);
    setActiveSymbol(null);
    setShowAll(false);
  };

  const pick = (s: TickerSuggestion): void => {
    onPick(s);
    close();
    ownRef.current?.focus();
  };

  /** Open the list; the built-in list when nothing is being searched for (empty, or a built-in symbol). */
  const openList = (highlight: boolean): void => {
    const typed = (query ?? value).trim();
    const all = typed === "" || (builtin ?? []).some((o) => o.symbol === typed);
    setShowAll(all);
    setOpen(true);
    if (!highlight) return;
    if (all) setActiveSymbol((builtin ?? []).some((o) => o.symbol === current) ? current : (builtin?.[0]?.symbol ?? null));
    else setActiveSymbol(search.suggestions[0]?.symbol ?? null);
  };

  const move = (delta: 1 | -1): void => {
    if (items.length === 0) return;
    const next = activeIndex < 0 ? (delta > 0 ? 0 : items.length - 1) : Math.min(items.length - 1, Math.max(0, activeIndex + delta));
    setActiveSymbol(items[next]?.symbol ?? null);
  };

  const handleKeyDown = (event: KeyboardEvent<HTMLInputElement>): void => {
    onKeyDown?.(event);
    if (event.defaultPrevented) return;
    if (event.key === "ArrowDown") {
      event.preventDefault();
      if (!open) openList(!event.altKey);
      else if (!event.altKey) move(1);
    } else if (event.key === "ArrowUp") {
      event.preventDefault();
      if (open) move(-1);
    } else if (event.key === "Enter") {
      const typed = query ?? value;
      const searchingByText = open && !active && !showAll && typed.trim() !== "";
      const first = searchingByText ? enterHighlight(items, typed) : null;
      // Nothing listed yet because the online answer is on its way: wait for it rather than run
      // or add what may be a name ("toyota") as a symbol.
      const waiting = searchingByText && items.length === 0 && search.status === "searching";
      const say = (text: string): void => {
        if (announceTimer.current !== null) {
          clearTimeout(announceTimer.current);
          announceTimer.current = null;
        }
        setAnnouncement(text);
      };
      if (open && active) {
        event.preventDefault();
        pick(active);
      } else if (first) {
        // The text is not one of the listed symbols (e.g. a name being searched): highlight the
        // first match instead of running or adding the name as a symbol; say what happened.
        event.preventDefault();
        setActiveSymbol(first.symbol);
        say(firstMatchAnnouncement(typed, first));
      } else if (waiting) {
        event.preventDefault();
        say(stillSearchingAnnouncement(typed));
      } else {
        // No highlighted suggestion: close the list; the host decides (e.g. start the analysis).
        if (open || onEnter) event.preventDefault();
        if (open) close();
        onEnter?.();
      }
    } else if (event.key === "Escape") {
      if (open) {
        // Only the list closes (not a surrounding dialog such as the phone's setup sheet).
        event.preventDefault();
        event.stopPropagation();
        close();
      }
    } else if (event.key === "Tab") {
      if (open) close();
    }
  };

  const wrapperClasses = [
    "tsearch",
    decorations ? "combo__control" : "",
    size === "lg" ? "tsearch--lg" : "",
    popupAnchor === "container" ? "tsearch--anchor-container" : "",
    className,
  ]
    .filter(Boolean)
    .join(" ");

  let foot: { kind: "info" | "busy" | "note"; text: string };
  if (search.status === "searching") foot = { kind: "busy", text: "Searching stocks and ETFs online…" };
  else if (search.note) foot = { kind: "note", text: search.note };
  else if (search.query === "") foot = { kind: "info", text: "Built-in list. Type a name or symbol to search stocks and ETFs online." };
  else if (search.source === "yahoo" || search.source === "mixed") foot = { kind: "info", text: "Online results from Yahoo Finance. A list of matches, not a recommendation." };
  else foot = { kind: "info", text: "A list of matches, not a recommendation." };

  return (
    <div className={wrapperClasses}>
      {decorations ? <Icon name="search" className="combo__icon" /> : null}
      <input
        ref={setRef}
        id={id}
        type="text"
        className={inputClassName ?? "input combo__input"}
        role="combobox"
        aria-autocomplete="list"
        aria-expanded={open}
        aria-controls={listId}
        aria-activedescendant={activeId}
        aria-label={ariaLabel}
        aria-describedby={ariaDescribedBy || undefined}
        aria-invalid={ariaInvalid ? true : undefined}
        autoComplete="off"
        autoCapitalize="characters"
        autoCorrect="off"
        spellCheck={false}
        enterKeyHint="search"
        placeholder={placeholder}
        value={value}
        disabled={disabled}
        onChange={(e) => {
          onChange(e.target.value);
          setShowAll(false);
          setOpen(true);
          setActiveSymbol(null);
        }}
        onClick={() => {
          if (!open) openList(false);
        }}
        onBlur={() => {
          close();
          onBlur?.();
        }}
        onKeyDown={handleKeyDown}
        onPaste={onPaste}
      />
      {decorations ? (
        <button
          type="button"
          className="combo__toggle"
          tabIndex={-1}
          aria-label={open ? "Hide the ticker suggestions" : "Show the ticker suggestions"}
          onMouseDown={(e) => e.preventDefault()}
          onClick={() => {
            if (open) close();
            else {
              setShowAll(true);
              setOpen(true);
            }
            ownRef.current?.focus();
          }}
          disabled={disabled}
        >
          <Icon name="chevron-down" />
        </button>
      ) : null}
      <div className="tsearch__popup" hidden={!open} onMouseDown={(e) => e.preventDefault()}>
        <ul id={listId} role="listbox" aria-label={listLabel} className="tsearch__list">
          {items.map((s, i) => {
            const tag = typeLabel(s.type);
            const added = chosenSet.has(s.symbol);
            const isCurrent = s.symbol === current;
            const name = suggestionAccessibleName(s) + (added ? ", already added" : isCurrent ? ", current choice" : "");
            return (
              <li
                key={s.symbol}
                id={optionId(s)}
                role="option"
                aria-selected={i === activeIndex}
                aria-label={name}
                className={["tsearch__option", i === activeIndex ? "is-active" : "", isCurrent ? "is-current" : "", added ? "is-added" : ""]
                  .filter(Boolean)
                  .join(" ")}
                onMouseEnter={() => setActiveSymbol(s.symbol)}
                onClick={() => pick(s)}
              >
                <span className="tsearch__symbol">{s.symbol}</span>
                <span className="tsearch__name">{s.name}</span>
                <span className="tsearch__meta">
                  {tag ? <span className={`tsearch__tag tsearch__tag--${s.type ?? "unknown"}`}>{tag}</span> : null}
                  {s.exchange ? <span className="tsearch__exchange">{s.exchange}</span> : null}
                  {added ? <span className="tsearch__added">Added</span> : null}
                </span>
              </li>
            );
          })}
        </ul>
        {items.length === 0 && search.status !== "searching" ? (
          <p className="tsearch__empty">{SEARCH_NO_MATCH}</p>
        ) : null}
        <p className={`tsearch__foot tsearch__foot--${foot.kind}`}>
          <Icon name={foot.kind === "busy" ? "clock" : foot.kind === "note" ? "warning" : "info"} size={14} />
          <span>{foot.text}</span>
        </p>
      </div>
      <p className="visually-hidden" aria-live="polite">
        {announcement}
      </p>
    </div>
  );
}
