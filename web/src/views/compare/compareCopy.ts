/**
 * Fixed wording of the compare view (pure; tests/compare_*.test.ts check it for trading
 * language). Plain words first, the technical term second. Nothing here says buy, sell or hold,
 * gives a price target or predicts a direction: the model forecasts the size of moves.
 */

export const INTRO =
  "Run the same analysis on up to 10 tickers, one after another, and see the results side by side.";

export const FRAMING =
  "It compares how large price moves may be (volatility), not which way prices will go. Research and education only, not investment advice. End-of-day data, not live prices.";

export const TICKERS_HINT =
  "Search by name or symbol and pick a match, or type symbols separated by commas. You can paste a whole list (spaces are fine there). Up to 10 tickers.";

export const TICKERS_HELP =
  "Any stock or ETF on any exchange, for example SPY, VOD.L (London), RELIANCE.NS (India) or 7203.T (Tokyo). Search by company name, or type the symbol as Yahoo Finance lists it. Symbols are used exactly as picked or typed (only upper-cased) and checked before the comparison starts. Nothing is substituted.";

/** Placeholder of the ticker search box (empty list / some chips / full). */
export const TICKERS_PLACEHOLDER = {
  empty: "Search a name or type symbols, e.g. SPY, VOD.L",
  more: "Add another: name or symbol",
  full: "The list is full",
} as const;

/** What the tier badge on each row means (the ticker column's help and the legend). */
export const TIER_HELP =
  "Each analysed row shows its analysis tier. Full analysis: the standard test protocol. Short-history analysis: the same model on a shorter history, less reliable because it was tested on fewer points. Basic analysis: too little history to test a model, so its numbers are simple estimates (EWMA) with no range, regime or evidence.";

export const TIER_NOTE_TITLE = "Some rows are shorter analyses";

export const QUICK_ADD_NOTE = "Shortcuts for trying the tool, not recommendations.";

export const SOURCE_NOTES: Readonly<Record<"market" | "synthetic", string>> = {
  market: "End-of-day prices from Yahoo Finance, not live. The first analysis of a ticker downloads its prices, which can take a minute.",
  synthetic: "Simulated prices that work offline and take seconds. The ticker names are only labels: every row is marked Simulated and says nothing about the real stock.",
};

export const EMPTY_RESULTS =
  "No comparison yet. Add tickers above and press Compare. Each ticker takes from a few seconds (offline demo) to a minute or two (market data).";

/** Column explanations (header tooltips; also the card labels' help on phones). */
export const COLUMN_HELP = {
  ticker:
    "The symbol analysed, its analysis tier (full, short-history or basic) and its status. Rows marked Simulated use synthetic demo prices and say nothing about the real stock.",
  last_close:
    "The last end-of-day closing price in the data, in the listing's own currency (for example USD, JPY, or GBp for British pence), and its date. Not a live price.",
  forecast_vol:
    "The model's forecast of volatility over the period, in % a year (annualised). The range is the forecast's 80 % interval: it is designed to contain the outcome about 8 times in 10, and the Forecasts view shows how often it actually did. A basic analysis has no model: its row shows a simple estimate (EWMA) instead, marked as such, with no range.",
  trailing_vol:
    "Realised volatility over the last 20 trading days, in % a year: what actually happened recently, next to the forecast.",
  history:
    "Where the forecast sits among this stock's own 20-day volatility readings since its data begin. Below the 25th percentile: lower than usual. 25th to 75th: about normal. 75th to 90th: higher than usual. 90th and above: much higher than usual. Each ticker is compared with itself, not with the others.",
  move:
    "A typical price move over the period, in either direction: one standard deviation, forecast volatility × √(trading days ÷ 252). Larger moves happen more often than a normal curve suggests (fat tails).",
  regime:
    "The market state (regime) the model places the latest session in, named after how such sessions behaved in the past, with its membership probability inside the fitted model. It is not a forecast of direction. Not available when the history is too short for the regime model.",
  evidence:
    "How clearly the model beat two simple forecasts (historical volatility and EWMA) on data it had not seen (the final test period, holdout). Stronger: clearly better than both, and the earlier test period (development) agreed. Mixed: not clearly better than both, or the two test periods disagreed. Weak: clearly worse than one of them, or no smaller forecast error score (QLIKE) than the better simple forecast. Not available: a basic analysis has no model to test.",
  tier: TIER_HELP,
} as const;

/** Short caveats under the results (always shown, both modes). */
export const RESULT_CAVEATS: readonly string[] = [
  "Sizes of moves, not direction: nothing here says whether a price goes up or down.",
  "Forecasts can be wrong. The range is an 80 % interval, and moves larger than the typical one happen regularly.",
  "Levels compare each ticker with its own history, so a calm fund at “higher than usual” can still move less than a volatile stock at “about normal”.",
  "Prices are in each listing's own currency; percentages compare across currencies, prices do not.",
  "End-of-day data, not live. Research and education only, not investment advice.",
];

export const LOST_TEXT =
  "The server no longer has this comparison. It keeps the last 10 comparisons and forgets them when it restarts. The analyses themselves stay listed in Notes & downloads.";

/**
 * One short next step under a failed row's reason, keyed by the failure title the server sends
 * (src/api/jobs.py failure_message). The full server text stays one click away ("Details").
 */
export const FAILURE_ACTIONS: Readonly<Record<string, string>> = {
  "No data for this ticker": "Check the spelling (Yahoo Finance style, for example BRK-B).",
  "Invalid ticker": "Check the spelling (Yahoo Finance style, for example BRK-B).",
  "The market-data provider failed": "The price source did not answer. Try again in a few minutes.",
  "Not enough price history": "This ticker has too little price history for the analysis.",
};

export const FAILURE_DETAILS = "Details";
