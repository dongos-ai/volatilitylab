import type { Plugin } from "vite";
import type { BrowserEvidence } from "../src/views/intraday/study";
export function readExperiment(root?: string, watch?: (path: string) => void): BrowserEvidence;
export default function intradayData(): Plugin;
