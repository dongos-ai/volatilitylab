import { VIEW_MODE_HELP, VIEW_MODE_OPTIONS, type ViewMode } from "../lib/viewMode";
import { useViewMode } from "../state/viewMode";
import { HelpTip } from "./GlossaryTerm";
import { SegmentedControl } from "./SegmentedControl";

export interface ViewModeSwitchProps {
  /** Visible group label (default "Detail level"). */
  label?: string;
  size?: "sm" | "md";
  className?: string;
}

/**
 * The global Simple / Detailed switch: a segmented control of two native radios (arrow keys
 * move, one tab stop) with a one-line explanation in a help tooltip. The choice is remembered in
 * this browser.
 */
export function ViewModeSwitch({ label = "Detail level", size = "sm", className }: ViewModeSwitchProps) {
  const { mode, setMode } = useViewMode();
  return (
    <SegmentedControl<ViewMode>
      className={["mode-switch", className].filter(Boolean).join(" ")}
      label={label}
      labelAddon={<HelpTip text={VIEW_MODE_HELP} label="Simple and Detailed" />}
      value={mode}
      options={VIEW_MODE_OPTIONS.map((o) => ({ value: o.value, label: o.label }))}
      onChange={setMode}
      size={size}
      name="view-mode"
    />
  );
}
