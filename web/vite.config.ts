import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import intradayData from "./build/intradayData.mjs";
import aqrtTokens from "./build/tokensPlugin.ts";

// Development: the Vite dev server proxies /api to the FastAPI backend (python -m src.api).
// Override the backend URL / dev port with AQRT_API_URL and AQRT_WEB_PORT.
// Production: FastAPI serves the built files from web/dist on the same origin (no proxy).
// Everything (fonts included) is bundled: the built app makes no requests outside its origin.
const apiTarget = process.env.AQRT_API_URL ?? "http://127.0.0.1:8000";
const devPort = Number(process.env.AQRT_WEB_PORT ?? 5173);

export default defineConfig({
  plugins: [aqrtTokens(), intradayData(), react()],
  build: {
    outDir: "dist",
    sourcemap: false,
    // plotly.js (~4.6 MB) and three.js are loaded lazily in their own chunks; the warning limit
    // is raised so those intentional chunks do not drown out real regressions of the entry chunk.
    chunkSizeWarningLimit: 6000,
    assetsInlineLimit: 0,
  },
  server: {
    host: "127.0.0.1",
    port: devPort,
    strictPort: true,
    proxy: { "/api": { target: apiTarget, changeOrigin: false } },
  },
  preview: { host: "127.0.0.1" },
});
