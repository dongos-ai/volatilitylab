/**
 * Page chrome above the views: disclaimers (always shown), the synthetic-data banner, the app
 * header (with the Simple / Detailed switch) and the provenance status strip.
 */
import type { RunHeader } from "../api/types";
import { ProvenanceGlyphSvg, ProvenanceMark } from "../components/ProvenanceMark";
import { HelpTip } from "../components/GlossaryTerm";
import { Icon } from "../components/Icon";
import { Disclosure } from "../components/Disclosure";
import { TierBadge } from "../components/TierBadge";
import { ViewModeSwitch } from "../components/ViewModeSwitch";
import { fmtDate, fmtDateTimeUtc } from "../lib/format";
import { currencyInfo } from "../lib/money";
import { providerIsMapped, providerName } from "../lib/runLabel";
import { instrumentTypeLabel } from "../lib/tickerSearch";
import { TIER_DESCRIPTIONS, isTier, sessionsText, tierOf } from "../lib/tier";
import { useViewMode } from "../state/viewMode";
import { wordmarkParts } from "../lib/brand";
import { SYNTHETIC_TITLE, syntheticBannerDetail } from "../lib/synthetic";

/** Used until /api/meta has loaded (or if it cannot load): the disclaimers are never absent. */
export const FALLBACK_DISCLAIMERS = [
  "For research and education only. Not investment advice and not a trading system.",
  "Uses end-of-day data, never live prices.",
];

export const APP_PURPOSE =
  "How much a stock or ETF may move, what the market has been like, and how reliable the forecasts have been, with the evidence and caveats next to every number.";

export function DisclaimerBar({ disclaimers }: { disclaimers: string[] | undefined }) {
  const list = disclaimers && disclaimers.length > 0 ? disclaimers : FALLBACK_DISCLAIMERS;
  return (
    <div className="disclaimer-bar" role="note" aria-label="Disclaimers">
      <Icon name="info" className="disclaimer-bar__icon" />
      <ul className="disclaimer-bar__list">
        {list.map((d, i) => (
          <li key={i}>{d}</li>
        ))}
      </ul>
    </div>
  );
}

export { SYNTHETIC_TITLE };

/**
 * One sentence-case banner: the title once, then the server banner's own detail (seed and label)
 * with its ALL-CAPS stamp removed, or the same detail built here when the server sends none.
 */
export function SyntheticBanner({ header }: { header: RunHeader }) {
  if (!header.is_synthetic) return null;
  const detail =
    syntheticBannerDetail(header.synthetic_banner) ??
    `Every number, chart and export of this run comes from a simulator seeded with ${header.inputs.synthetic_seed}. The label “${header.status.ticker}” does not refer to the real security.`;
  return (
    <div className="synthetic-banner" role="note" aria-labelledby="synthetic-banner-title">
      <span className="synthetic-banner__glyph">
        <ProvenanceGlyphSvg glyph="square" size={14} />
      </span>
      <div>
        <p id="synthetic-banner-title" className="synthetic-banner__title">
          {SYNTHETIC_TITLE}
        </p>
        <p className="synthetic-banner__text">{detail}</p>
      </div>
    </div>
  );
}

/**
 * The VolatilityLab mark: a volatility burst that swells and settles, drawn in the teal token on a
 * surface tile. The same drawing (on the canvas colour) is the favicon, web/public/favicon.svg.
 */
export function AppMark({ size = 28 }: { size?: number }) {
  return (
    <svg className="app-mark" viewBox="0 0 32 32" width={size} height={size} aria-hidden="true" focusable="false">
      <rect x="0.5" y="0.5" width="31" height="31" rx="7" fill="var(--color-surface)" stroke="var(--color-border)" />
      <polyline
        points="4.5,16.5 8.5,13 12,20.5 16,7.5 20,24.5 23.5,12 27.5,16.5"
        fill="none"
        stroke="var(--color-teal)"
        strokeWidth="2.75"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

/** The product name as a wordmark ("Volatility" + "Lab" in the accent colour); read as one word. */
export function Wordmark({ name }: { name: string }) {
  const [lead, accent] = wordmarkParts(name);
  return (
    <span className="app-wordmark" translate="no">
      {lead}
      {accent ? <span className="app-wordmark__accent">{accent}</span> : null}
    </span>
  );
}

export function AppHeader({ name, version, showModeSwitch = true }: { name: string; version?: string; showModeSwitch?: boolean }) {
  return (
    <header className="app-header">
      <div className="app-header__text">
        <h1 className="app-header__name">
          <AppMark />
          <Wordmark name={name} />
          {version ? <span className="app-header__version">version {version}</span> : null}
        </h1>
        <p className="app-header__purpose">{APP_PURPOSE}</p>
      </div>
      {showModeSwitch ? (
        <div className="app-header__mode">
          <ViewModeSwitch />
        </div>
      ) : null}
    </header>
  );
}

/**
 * "Stock · NasdaqGS · prices in USD" / "Stock · LSE · prices in British pence (1/100 of a pound)";
 * null when the server reports none of these (synthetic runs say "simulated price units").
 */
export function listingText(status: RunHeader["status"]): string | null {
  if (status.is_synthetic) return "prices in simulated price units";
  const parts: string[] = [];
  const type = instrumentTypeLabel(status.instrument_type);
  if (type) parts.push(type);
  if (status.exchange) parts.push(status.exchange);
  if (status.currency) {
    const info = currencyInfo(status.currency);
    parts.push(`prices in ${info.kind === "iso" ? info.code : info.label}`);
  }
  return parts.length > 0 ? parts.join(" · ") : null;
}

/**
 * Provenance fields shown above every view (labelled fields, not a dotted meta string).
 *
 * Simple mode shows what a reader needs first (ticker and listing, the analysis tier with its
 * explanation in the badge's tooltip, latest data, data source) and keeps the retrieval time, the
 * training cutoff (or "No model" in a basic analysis) and the run id one click away in a closed
 * "Run details" disclosure, so the "At a glance" headline is not pushed down on phones. Detailed
 * mode shows every field.
 */
export function StatusStrip({ header }: { header: RunHeader }) {
  const { simple } = useViewMode();
  const s = header.status;
  const synthetic = s.is_synthetic;
  const retrieval = synthetic
    ? "generated by the simulator, not downloaded"
    : s.from_cache
      ? "loaded from the local cache"
      : "downloaded for this run";
  // "Yahoo Finance" with "via yfinance 1.7.0" underneath (the version string may already name the library).
  const version = (s.provider_version ?? "").trim();
  const library = version.toLowerCase().startsWith(s.provider.toLowerCase()) ? version : `${s.provider}${version ? ` ${version}` : ""}`;
  const sourceSub = providerIsMapped(s.provider) ? `via ${library}` : version || null;
  const listing = listingText(s);
  const tierInfo = header.tier;
  const tier = tierOf(header);
  const hasTier = isTier(tierInfo?.tier ?? s.tier);
  const tierExplanation = tierInfo?.explanation?.trim() ? tierInfo.explanation : TIER_DESCRIPTIONS[tier];
  const noModel = tier === "basic" || s.training_cutoff === null;
  const main = (
    <>
      <div className="status-field status-field--ticker">
        <dt>Ticker</dt>
        <dd>
          <span className="status-field__strong">{s.ticker}</span>
          <ProvenanceMark kind={synthetic ? "simulated" : "observed"} label={synthetic ? "Synthetic demo data" : "Market data"} />
          {listing ? <span className="status-field__sub status-field__listing">{listing}</span> : null}
        </dd>
      </div>
      {hasTier ? (
        <div className="status-field status-field--tier">
          <dt>Analysis</dt>
          <dd>
            <TierBadge tier={tier} label={tierInfo?.label ?? s.tier_label} explanation={tierExplanation} />
            {tierInfo && Number.isFinite(tierInfo.sessions) ? (
              <span className="status-field__sub">
                {sessionsText(tierInfo.sessions)}
                {tierInfo.first_session ? ` since ${fmtDate(tierInfo.first_session)}` : ""}
              </span>
            ) : null}
          </dd>
        </div>
      ) : null}
      <div className="status-field">
        <dt>Latest data</dt>
        <dd>
          <span className="status-field__strong">{fmtDate(s.last_session)}</span>
          <span className="status-field__sub">end-of-day close, not live</span>
        </dd>
      </div>
      <div className="status-field">
        <dt>Data source</dt>
        <dd>
          <span className="status-field__strong">{providerName(s.provider)}</span>
          {sourceSub ? <span className="status-field__sub">{sourceSub}</span> : null}
        </dd>
      </div>
    </>
  );
  const details = (
    <>
      <div className="status-field">
        <dt>{synthetic ? "Generated" : "Retrieved"}</dt>
        <dd>
          <span className="status-field__strong">{fmtDateTimeUtc(s.retrieved_at)}</span>
          <span className="status-field__sub">{retrieval}</span>
        </dd>
      </div>
      <div className="status-field">
        <dt>
          Model trained up to
          <HelpTip text={s.latest_model_note} label="the training cutoff" />
        </dt>
        {noModel ? (
          <dd>
            <span className="status-field__strong">No model</span>
            <span className="status-field__sub">a basic analysis has no machine-learning model (too little history to test one)</span>
          </dd>
        ) : (
          <dd>
            <span className="status-field__strong">{fmtDate(s.training_cutoff)}</span>
            <span className="status-field__sub">
              training cutoff; its outcome was known {fmtDate(s.training_cutoff_label_date)} ({s.horizon}-trading-day model)
            </span>
          </dd>
        )}
      </div>
      <div className="status-field">
        <dt>Run ID</dt>
        <dd>
          <code className="status-field__code">{s.run_id}</code>
          <span className="status-field__sub">{s.model_label}</span>
        </dd>
      </div>
    </>
  );
  return (
    <section className="status-strip" aria-label="Data and model provenance of this run">
      <dl className="status-strip__fields">
        {main}
        {simple ? null : details}
      </dl>
      {simple ? (
        <Disclosure summary="Run details" variant="inline" className="status-strip__more">
          <dl className="status-strip__fields">{details}</dl>
        </Disclosure>
      ) : null}
    </section>
  );
}
