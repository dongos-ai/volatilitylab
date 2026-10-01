import { useId, type ReactNode } from "react";

export interface SegmentedOption<T extends string | number> {
  value: T;
  label: ReactNode;
}

export interface SegmentedControlProps<T extends string | number> {
  /** Group label (rendered as the fieldset legend). */
  label: ReactNode;
  hideLabel?: boolean;
  value: T;
  options: SegmentedOption<T>[];
  onChange: (value: T) => void;
  size?: "sm" | "md";
  disabled?: boolean;
  /** Extra element next to the legend (e.g. a HelpTip). */
  labelAddon?: ReactNode;
  /** id(s) of help or error text describing the group. */
  describedBy?: string;
  invalid?: boolean;
  className?: string;
  name?: string;
}

/**
 * A segmented choice built from native radio buttons (arrow keys move the selection, one tab
 * stop for the group). Used for horizon, chart window and view-level switches.
 */
export function SegmentedControl<T extends string | number>({
  label,
  hideLabel = false,
  value,
  options,
  onChange,
  size = "md",
  disabled = false,
  labelAddon,
  describedBy,
  invalid = false,
  className,
  name,
}: SegmentedControlProps<T>) {
  const autoName = useId();
  const groupName = name ?? autoName;
  return (
    <fieldset
      className={["segmented", `segmented--${size}`, className].filter(Boolean).join(" ")}
      disabled={disabled}
      aria-describedby={describedBy}
      aria-invalid={invalid || undefined}
    >
      <legend className={hideLabel ? "visually-hidden" : "field__label"}>
        {label}
        {labelAddon ? <span className="field__label-addon">{labelAddon}</span> : null}
      </legend>
      <div className="segmented__track">
        {options.map((option) => {
          const id = `${groupName}-${String(option.value)}`;
          return (
            <label key={String(option.value)} className="segmented__option" htmlFor={id}>
              <input
                id={id}
                type="radio"
                name={groupName}
                value={String(option.value)}
                checked={option.value === value}
                onChange={() => onChange(option.value)}
              />
              <span className="segmented__text">{option.label}</span>
            </label>
          );
        })}
      </div>
    </fieldset>
  );
}

export interface SwitchProps {
  label: ReactNode;
  checked: boolean;
  onChange: (checked: boolean) => void;
  labelAddon?: ReactNode;
  describedBy?: string;
  disabled?: boolean;
  id?: string;
}

/** An on/off switch (a native checkbox with role="switch"). */
export function Switch({ label, checked, onChange, labelAddon, describedBy, disabled = false, id }: SwitchProps) {
  const autoId = useId();
  const inputId = id ?? autoId;
  return (
    <div className="switch">
      <input
        id={inputId}
        type="checkbox"
        role="switch"
        className="switch__input"
        checked={checked}
        disabled={disabled}
        aria-describedby={describedBy}
        onChange={(e) => onChange(e.target.checked)}
      />
      <label htmlFor={inputId} className="switch__label">
        <span className="switch__track" aria-hidden="true">
          <span className="switch__thumb" />
        </span>
        <span className="switch__text">{label}</span>
      </label>
      {labelAddon ? <span className="field__label-addon">{labelAddon}</span> : null}
    </div>
  );
}
