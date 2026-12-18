import { lazy, type ComponentType, type LazyExoticComponent } from "react";
import type { RunViewId, ViewId } from "../lib/routes";
import type { CompareViewProps, ViewProps } from "./viewTypes";

/** Each view is its own lazy chunk (src/views/<id>/index.tsx, default export). */
export const VIEW_COMPONENTS: Record<RunViewId, LazyExoticComponent<ComponentType<ViewProps>>> = {
  overview: lazy(() => import("../views/overview/index")),
  forecasts: lazy(() => import("../views/forecasts/index")),
  regimes: lazy(() => import("../views/regimes/index")),
  importance: lazy(() => import("../views/importance/index")),
  backtest: lazy(() => import("../views/backtest/index")),
  notes: lazy(() => import("../views/notes/index")),
};

/** The compare view works without an active run, so it takes different props. */
export const CompareView: LazyExoticComponent<ComponentType<CompareViewProps>> = lazy(() => import("../views/compare/index"));

/** Start downloading a view's chunk (e.g. on nav hover) without rendering it. */
export function preloadView(id: ViewId): void {
  const loaders: Record<ViewId, () => Promise<unknown>> = {
    overview: () => import("../views/overview/index"),
    forecasts: () => import("../views/forecasts/index"),
    regimes: () => import("../views/regimes/index"),
    importance: () => import("../views/importance/index"),
    backtest: () => import("../views/backtest/index"),
    notes: () => import("../views/notes/index"),
    intraday: () => import("../views/intraday/index"),
    industry: () => import("../views/industry/index"),
    compare: () => import("../views/compare/index"),
  };
  void loaders[id]().catch(() => undefined);
}
