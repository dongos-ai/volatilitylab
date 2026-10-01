import { StrictMode } from "react";
import { createRoot } from "react-dom/client";

// Fonts are bundled (no remote requests): Fira Sans for text and figures, Fira Code for
// formulas and hashes only.
import "@fontsource/fira-sans/400.css";
import "@fontsource/fira-sans/400-italic.css";
import "@fontsource/fira-sans/500.css";
import "@fontsource/fira-sans/600.css";
import "@fontsource/fira-code/400.css";
import "@fontsource/fira-code/500.css";

// Design tokens as CSS custom properties, generated at build time from design/tokens.json.
import "virtual:aqrt-tokens.css";
import "./styles/global.css";
import "./styles/shell.css";
import "./styles/components.css";
import "./styles/form.css";
// Ticker search, analysis tiers, money and the tier-aware shell (after the base styles).
import "./components/anyticker.css";

import { App } from "./App";
import { applyMotionPreference } from "./motion/useReducedMotion";

// Apply the stored "Reduce motion" preference before the first paint.
applyMotionPreference();

const root = document.getElementById("root");
if (!root) throw new Error("index.html must contain <div id=\"root\">");

createRoot(root).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
