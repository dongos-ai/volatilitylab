import { useEffect, useLayoutEffect, useMemo, useRef, useState, type MouseEvent } from "react";
import { useRoute } from "../../lib/useRoute";
import { buildHash } from "../../lib/routes";
import { Constraint } from "./Constraint";
import { Costs } from "./Costs";
import { Forecasts } from "./Forecasts";
import { Holdout } from "./Holdout";
import { Venue } from "./Venue";
import { Universe } from "./Universe";
import { Intervals } from "./Intervals";
import { Methods } from "./Methods";
import { OrderBook } from "./OrderBook";
import { RecordView } from "./Record";
import { host, keys, repo, sections, selection, type Change, type Choice, type Section } from "./study";
import "./study.css";

const chapters = {
  forecasts: Forecasts, liquidity: OrderBook, holdout: Holdout, venue: Venue, constraint: Constraint, universe: Universe, intervals: Intervals, costs: Costs,
  record: RecordView, methods: Methods,
};
const headings: Record<Section, [string, string, string]> = {
  forecasts: ["Forecast evaluation", "Does a fast reversal predict calmer trading?",
    "Pairing trading pressure with a five-minute reversal gave no clear forecast gain. Only XRP improved on Controls at one hour in 2023–25."],
  liquidity: ["Market microstructure", "Was one side of the book thinner?",
    "On two venues, stronger pressure coincided with less relative depth on the side prices moved toward. Compare the quote just before a move with the quote five minutes earlier."],
  holdout: ["Held-out markets", "How much can one week explain?",
    "One week on a single asset accounts for almost the entire six-hour gain on eight new markets. Remove one market at a time to see why the average is fragile."],
  venue: ["AVAX / USDT", "Does the AVAX error recur on Bybit?",
    "Across the week, a trailing average beat the fitted HAR model on both exchanges. Change the source of the training history, forecast inputs or scoring prices to see what explains the difference."],
  constraint: ["Six new markets", "Can one constraint prevent a repeat?",
    "After the AVAX failure, we required the coefficient on weekly variance to stay nonnegative. In the pre-shock test this helped against Controls on all six markets. The simpler HAR still won on every one."],
  universe: ["Market selection", "What changes if a series ends early?",
    "We ranked markets by November 2022 volume and kept the top twelve new pairs. Requiring a final minute bar would remove BUSD and MATIC. Reversal trails Controls either way."],
  intervals: ["Forecast uncertainty", "How often does the range contain the outcome?",
    "Inspect seven levels of annualised volatility and compare their coverage in ordinary and volatile hours. Both the fitted and unconditional forecasts use only outcomes available at the cutoff."],
  costs: ["Simulated risk targeting", "What survives trading costs?",
    "The forecasts set exposure to target 30% annualised volatility. Compare the same simulated accounts at five levels of friction and see what changes when small adjustments are skipped."],
  record: ["Prospective pilot", "What was on record before prices moved?",
    "Each forecast is published before its target hour. A separate entry records the outcome. Inspect GitHub timestamps and realised errors without replacing the original prediction."],
  methods: ["Research methods", "From the archive to the result",
    "Recompute the tests from released daily losses or rebuild the forecasts from raw files. Two numerical implementations approach the same estimation problem independently."],
};

function parameters(c: Choice) {
  const defaults = selection({});
  return Object.fromEntries(keys(c).filter(k => c[k] !== defaults[k] || (k === "h" && c.section === "holdout")).map(k => [k, c[k]]));
}

export default function IntradayStudy({ standalone = false }: { standalone?: boolean }) {
  const [route, navigate] = useRoute();
  const heading = useRef<HTMLHeadingElement>(null);
  const [resetCount, setResetCount] = useState(0);
  function reset(event: MouseEvent<HTMLAnchorElement>) {
    if (event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    navigate("intraday");
    // An unchanged hash still needs to clear chart inspection and other local state.
    setResetCount(n => n + 1);
  }
  useLayoutEffect(() => {
    if (resetCount === 0) return;
    heading.current?.focus({ preventScroll: true });
    window.scrollTo(0, 0);
  }, [resetCount]);
  const c = useMemo(() => selection(route.params), [route.params]);
  const chapter = c.section;
  const Chapter = chapters[chapter];
  const [kicker, question, takeaway] = headings[chapter];
  const next = (k: Section) => ({ ...c, section: k, h: k === "holdout" && chapter !== k ? "6" as const : c.h });
  const set: Change = patch => navigate("intraday", parameters({ ...next(patch.section ?? chapter), ...patch }));
  useEffect(() => {
    if (standalone) document.title = sections[chapter] + " · Intraday study | VolatilityLab";
  }, [chapter, standalone]);
  const base = standalone ? "./" : host;
  const generated = standalone && location.pathname.endsWith("/intraday-study.html");
  const extracted = standalone && location.pathname.endsWith("/VolatilityLab-Intraday.html");
  const paper = generated ? "./intraday-study.pdf" : extracted ? "./VolatilityLab-Intraday.pdf" : base + "paper.pdf";
  const industry = generated ? "./industry-study.html" : standalone ? "./industry.html" : "#/industry";
  return <div className="vl-study">
    <a className="vl-skip" href="#vl-content" onClick={event => {
      const target = document.getElementById("vl-content");
      if (target) {
        // Keep the shareable route when moving focus within this study.
        event.preventDefault();
        target.focus({ preventScroll: true });
        target.scrollIntoView({ block: "start" });
      }
    }}>Skip to results</a>
    <header className="vl-top">
      <div className="vl-wrap vl-between">
        <a className="vl-wordmark" href={standalone ? "#/intraday" : "#/overview"} onClick={standalone ? reset : undefined}>
          <svg width="35" height="30" viewBox="0 0 32 30" aria-hidden="true">
            <polyline points="1,16 7,11 11,21 16,4 21,25 25,12 31,16" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" />
          </svg>
          <span>VolatilityLab</span>{" "}<small>Intraday study</small>
          <span className="visually-hidden">{standalone ? "Reset study" : "Return to dashboard"}</span>
        </a>
        <div className="vl-actions">
          {!standalone && <a href="#/overview">Dashboard</a>}
          <a className="vl-source" href={repo}>Code <span aria-hidden="true">↗</span></a>
          <a className="vl-paper" href={paper}>
            <svg aria-hidden="true" viewBox="0 0 18 18" width="16" height="16" stroke="currentColor" fill="none" strokeWidth="1.4">
              <path d="M4 1.5h6L14.5 6v10.5H4zM10 2v4h4M6.5 9h5.5m-5.5 3H11" />
            </svg>Paper <span>PDF</span>
          </a>
        </div>
      </div>
    </header>
    <main id="main" className="vl-wrap" tabIndex={-1}>
      <nav className="vl-nav" aria-label="Research sections">
        <div className="vl-tabrow">{keys(sections).map(k => (
          <a key={k} aria-current={chapter === k ? "page" : undefined}
             href={buildHash("intraday", parameters(next(k)))}>{sections[k]}</a>
        ))}</div>
        <label className="vl-nav-choice">
          <span>Explore</span>
          <select value={chapter} onChange={e => set({ section: e.target.value as Section })}>
            {keys(sections).map(k => <option key={k} value={k}>{sections[k]}</option>)}
          </select>
        </label>
      </nav>
      <section className="vl-intro">
        <div className="vl-kicker"><i aria-hidden="true" />{kicker}<span>·</span>{chapter === "record" ? "16 Dec 2026" : chapter === "venue" ? "Oct 2025" : chapter === "holdout" ? "2020–2026" : "2023–2026"}</div>
        <h1 ref={heading} tabIndex={-1}>{question}</h1>
        <p>{takeaway}</p>
      </section>
      <div id="vl-content" tabIndex={-1}><Chapter key={resetCount} c={c} set={set} /></div>
      <footer className="vl-foot">
        <p>Research & education only. Historical data and simulations have limitations. No orders are placed.</p>
        <div><a href={industry}>Industry study</a>
          {location.protocol !== "file:" && <a href={base + "VolatilityLab-Intraday.zip"} download>Offline study ZIP</a>}
          <a href={repo}>Source code ↗</a>
          <a href="#/intraday" onClick={reset}>Reset study</a>
        </div>
      </footer>
    </main>
  </div>;
}
