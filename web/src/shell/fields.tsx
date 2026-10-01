/**
 * Form fields of the research setup. Every field has a visible label, an optional help tooltip
 * (Meta.field_help), a hint line and an error line referenced by aria-describedby.
 */
import { useEffect, useState, type CSSProperties, type ReactNode } from "react";
import type { NumericLimit } from "../api/types";
import { HelpTip } from "../components/GlossaryTerm";
import { Icon } from "../components/Icon";
import { textKey } from "../lib/plotlyText";

export function describedBy(...ids: (string | null | undefined | false)[]): string | undefined {
  const list = ids.filter((x): x is string => typeof x === "string" && x !== "");
  return list.length ? list.join(" ") : undefined;
}

export interface FieldShellProps {
  id: string;
  label: string;
  help?: string | null;
  hint?: ReactNode;
  error?: string | null;
  /** Content after the label (e.g. a live value readout). */
  labelAside?: ReactNode;
  children: ReactNode;
  className?: string;
}

export function fieldIds(id: string, hint: unknown, error: unknown): string | undefined {
  return describedBy(hint ? `${id}-hint` : null, error ? `${id}-error` : null);
}

export function FieldShell({ id, label, help, hint, error, labelAside, children, className }: FieldShellProps) {
  return (
    <div className={["field", error ? "field--invalid" : "", className].filter(Boolean).join(" ")}>
      <div className="field__label-row">
        <label htmlFor={id} className="field__label">
          {label}
        </label>
        <HelpTip text={help} label={label} />
        {labelAside ? <span className="field__aside">{labelAside}</span> : null}
      </div>
      {children}
      {hint ? (
        <p id={`${id}-hint`} className="field__hint">
          {hint}
        </p>
      ) : null}
      {error ? <FieldError id={`${id}-error`} message={error} /> : null}
    </div>
  );
}

export function FieldError({ id, message }: { id: string; message: string }) {
  return (
    <p id={id} className="field__error">
      <Icon name="warning" size={14} />
      <span>{message}</span>
    </p>
  );
}

// ---------------------------------------------------------------------------------------
// Number (native spin button; unparsable text reported to the form)
// ---------------------------------------------------------------------------------------
export interface NumberFieldProps {
  id: string;
  label: string;
  value: number;
  limit: NumericLimit | null;
  onChange: (value: number) => void;
  onUnparsable: (message: string | null) => void;
  help?: string | null;
  hint?: ReactNode;
  error?: string | null;
  disabled?: boolean;
  integer?: boolean;
  unit?: string;
}

export function NumberField({ id, label, value, limit, onChange, onUnparsable, help, hint, error, disabled, integer, unit }: NumberFieldProps) {
  const [text, setText] = useState(String(value));
  useEffect(() => {
    // Follow external changes (reset, run inputs) unless the text already represents the value.
    setText((prev) => (prev.trim() !== "" && Number(prev) === value ? prev : String(value)));
  }, [value]);
  return (
    <FieldShell id={id} label={label} help={help} hint={hint} error={error}>
      <div className="input-affix">
        <input
          id={id}
          type="number"
          className="input input--num"
          inputMode={integer ? "numeric" : "decimal"}
          value={text}
          min={limit?.min}
          max={limit?.max}
          step={limit?.step ?? (integer ? 1 : "any")}
          disabled={disabled}
          aria-invalid={error ? true : undefined}
          aria-describedby={fieldIds(id, hint, error)}
          onWheel={(e) => e.currentTarget.blur()}
          onChange={(e) => {
            const raw = e.target.value;
            setText(raw);
            const parsed = raw.trim() === "" ? Number.NaN : Number(raw);
            if (Number.isFinite(parsed)) {
              onUnparsable(null);
              onChange(parsed);
            } else {
              onUnparsable("Type a number.");
            }
          }}
        />
        {unit ? (
          <span className="input-affix__unit" aria-hidden="true">
            {unit}
          </span>
        ) : null}
      </div>
    </FieldShell>
  );
}

// ---------------------------------------------------------------------------------------
// Range (slider with a live readout)
// ---------------------------------------------------------------------------------------
export interface RangeFieldProps {
  id: string;
  label: string;
  value: number;
  limit: NumericLimit;
  onChange: (value: number) => void;
  /** Visible readout of the value, e.g. "10 %". Also used as aria-valuetext. */
  format: (value: number) => string;
  help?: string | null;
  hint?: ReactNode;
  error?: string | null;
  disabled?: boolean;
}

export function RangeField({ id, label, value, limit, onChange, format, help, hint, error, disabled }: RangeFieldProps) {
  const span = limit.max - limit.min;
  const fraction = span > 0 ? Math.min(1, Math.max(0, (value - limit.min) / span)) : 0;
  return (
    <FieldShell
      id={id}
      label={label}
      help={help}
      hint={hint}
      error={error}
      labelAside={
        <output htmlFor={id} className="range__value">
          {format(value)}
        </output>
      }
    >
      <input
        id={id}
        type="range"
        className="range"
        min={limit.min}
        max={limit.max}
        step={limit.step}
        value={value}
        disabled={disabled}
        style={{ "--range-fill": fraction } as CSSProperties}
        aria-valuetext={format(value)}
        aria-invalid={error ? true : undefined}
        aria-describedby={fieldIds(id, hint, error)}
        onChange={(e) => onChange(Number(e.target.value))}
      />
      <div className="range__scale" aria-hidden="true">
        <span>{format(limit.min)}</span>
        <span>{format(limit.max)}</span>
      </div>
    </FieldShell>
  );
}

// ---------------------------------------------------------------------------------------
// Select and date
// ---------------------------------------------------------------------------------------
export interface SelectFieldProps {
  id: string;
  label: string;
  value: string;
  options: { value: string; label: string }[];
  onChange: (value: string) => void;
  help?: string | null;
  hint?: ReactNode;
  error?: string | null;
  disabled?: boolean;
}

export function SelectField({ id, label, value, options, onChange, help, hint, error, disabled }: SelectFieldProps) {
  return (
    <FieldShell id={id} label={label} help={help} hint={hint} error={error}>
      <div className="select">
        <select
          id={id}
          className="input select__input"
          value={value}
          disabled={disabled}
          aria-invalid={error ? true : undefined}
          aria-describedby={fieldIds(id, hint, error)}
          onChange={(e) => onChange(e.target.value)}
        >
          {options.map((o) => (
            <option key={o.value} value={o.value}>
              {o.label}
            </option>
          ))}
        </select>
        <Icon name="chevron-down" className="select__chevron" />
      </div>
    </FieldShell>
  );
}

export interface DateFieldProps {
  id: string;
  label: string;
  value: string;
  min?: string;
  max?: string;
  onChange: (value: string) => void;
  help?: string | null;
  hint?: ReactNode;
  error?: string | null;
  disabled?: boolean;
}

export function DateField({ id, label, value, min, max, onChange, help, hint, error, disabled }: DateFieldProps) {
  return (
    <FieldShell id={id} label={label} help={help} hint={hint} error={error}>
      <input
        id={id}
        type="date"
        className="input input--date"
        value={value}
        min={min}
        max={max}
        disabled={disabled}
        required
        aria-invalid={error ? true : undefined}
        aria-describedby={fieldIds(id, hint, error)}
        onChange={(e) => onChange(e.target.value)}
      />
    </FieldShell>
  );
}

// ---------------------------------------------------------------------------------------
// Radio list (vertical choices with optional descriptions)
// ---------------------------------------------------------------------------------------
export interface RadioListProps<T extends string> {
  id: string;
  label: string;
  value: T;
  options: { value: T; label: string; help?: string | null }[];
  onChange: (value: T) => void;
  help?: string | null;
  error?: string | null;
  disabled?: boolean;
}

export function RadioList<T extends string>({ id, label, value, options, onChange, help, error, disabled }: RadioListProps<T>) {
  // The field's help lives once, in the legend's help tooltip. An option shows only its own short
  // hint: help text identical to the field's (or to another option's) is not repeated under it.
  const fieldKey = textKey(help ?? "");
  const helpKeys = options.map((o) => textKey(o.help ?? ""));
  const optionHint = (o: { help?: string | null }, i: number): string | null => {
    const k = helpKeys[i] ?? "";
    if (!o.help || k === "" || k === fieldKey) return null;
    return helpKeys.filter((other) => other === k).length > 1 ? null : o.help;
  };
  return (
    <fieldset
      className={["field", "radio-list", error ? "field--invalid" : ""].filter(Boolean).join(" ")}
      disabled={disabled}
      aria-describedby={error ? `${id}-error` : undefined}
      id={id}
      tabIndex={-1}
    >
      <legend className="field__label-row">
        <span className="field__label">{label}</span>
        <HelpTip text={help} label={label} />
      </legend>
      {options.map((o, i) => {
        const optionId = `${id}-${o.value}`;
        const hint = optionHint(o, i);
        return (
          <div key={o.value} className="radio-list__option">
            <input
              id={optionId}
              type="radio"
              name={id}
              value={o.value}
              checked={o.value === value}
              onChange={() => onChange(o.value)}
              aria-describedby={hint ? `${optionId}-help` : undefined}
            />
            <label htmlFor={optionId}>
              <span className="radio-list__label">{o.label}</span>
              {hint ? (
                <span id={`${optionId}-help`} className="radio-list__help">
                  {hint}
                </span>
              ) : null}
            </label>
          </div>
        );
      })}
      {error ? <FieldError id={`${id}-error`} message={error} /> : null}
    </fieldset>
  );
}
