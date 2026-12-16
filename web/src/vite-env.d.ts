/// <reference types="vite/client" />

// Virtual modules provided by web/build/tokensPlugin.ts.
declare module "virtual:aqrt-tokens" {
  const tokens: typeof import("../../design/tokens.json");
  export default tokens;
}
declare module "virtual:aqrt-tokens.css";
declare module "virtual:intraday-data" {
  const data: import("./views/intraday/study").BrowserEvidence;
  export default data;
}

// plotly.js-dist-min ships a UMD bundle without type declarations. Only the few functions the
// Chart component calls are typed (see src/components/plotly.ts).
declare module "plotly.js-dist-min" {
  const Plotly: unknown;
  export default Plotly;
}

interface ImportMetaEnv {
  /** Optional API base (default "/api"; the dev server proxies it to the FastAPI backend). */
  readonly VITE_AQRT_API_BASE?: string;
}
