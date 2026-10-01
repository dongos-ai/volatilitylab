// Shared, typed UI components. Views import from here: import { Section, Chart } from "../../components";
export { Callout, MessageList, VerdictCallout, describeLossChange } from "./Callout";
export type { CalloutKind, CalloutProps } from "./Callout";
export { Chart, prepareFigure } from "./Chart";
export { NARROW_PANEL_PX, plotlyConfigFor } from "./plotly";
export type { ChartProps } from "./Chart";
export { Detail, ShowEvidenceButton, SimpleOnly, useViewMode } from "./Detail";
export type { DetailProps, ShowEvidenceButtonProps, ViewModeApi } from "./Detail";
export { Disclosure } from "./Disclosure";
export type { DisclosureProps } from "./Disclosure";
export { ErrorBoundary } from "./ErrorBoundary";
export { ErrorPanel } from "./ErrorPanel";
export type { ErrorPanelProps } from "./ErrorPanel";
export { ExportLink, mediaTypeLabel } from "./ExportLink";
export type { ExportLinkProps } from "./ExportLink";
export { FactList } from "./FactList";
export type { FactListProps } from "./FactList";
export { GlossaryTerm, HelpTip } from "./GlossaryTerm";
export type { GlossaryTermProps, HelpTipProps } from "./GlossaryTerm";
export { Icon } from "./Icon";
export type { IconName, IconProps } from "./Icon";
export { KpiCard, kpiFromCard } from "./KpiCard";
export type { KpiCardProps } from "./KpiCard";
export { KpiGrid } from "./KpiGrid";
export type { KpiGridProps } from "./KpiGrid";
export { Markdown } from "./Markdown";
export { Money } from "./Money";
export type { MoneyProps } from "./Money";
export { NoWrapDates, splitIsoDates } from "./NoWrapDates";
export type { MarkdownProps } from "./Markdown";
export { FootnoteRef, MetricTable, focusFootnote } from "./MetricTable";
export type { MetricTableProps } from "./MetricTable";
export {
  ProvenanceLegend,
  ProvenanceMark,
  ProvenanceGlyphSvg,
  provenanceLabel,
  provenanceMeaning,
  resolveProvenanceLabel,
  syntheticProvenanceLabel,
} from "./ProvenanceMark";
export type { ProvenanceMarkProps } from "./ProvenanceMark";
export { SceneHeroSlot } from "./SceneHeroSlot";
export type { SceneHeroSlotProps } from "./SceneHeroSlot";
export { Section } from "./Section";
export type { SectionProps } from "./Section";
export { SegmentedControl, Switch } from "./SegmentedControl";
export type { SegmentedControlProps, SegmentedOption, SwitchProps } from "./SegmentedControl";
export { Skeleton } from "./Skeleton";
export type { SkeletonProps } from "./Skeleton";
export { TickerSearchInput } from "./TickerSearchInput";
export type { TickerSearchInputProps } from "./TickerSearchInput";
export { TierBadge } from "./TierBadge";
export type { TierBadgeProps } from "./TierBadge";
export { TierCallout } from "./TierCallout";
export type { TierCalloutProps } from "./TierCallout";
export { DirectionIcon, ToneIcon } from "./ToneIcon";
export { Tooltip } from "./Tooltip";
export type { TooltipProps } from "./Tooltip";
export { ViewModeSwitch } from "./ViewModeSwitch";
export type { ViewModeSwitchProps } from "./ViewModeSwitch";
export { WarningGroups } from "./WarningGroups";
export type { WarningGroupsProps } from "./WarningGroups";
