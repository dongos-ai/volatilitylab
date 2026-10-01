import type { Tone } from "../api/types";
import { directionOfText, type Direction } from "../lib/format";
import { Icon } from "./Icon";

/** Screen-reader words for directions and tones (the visible sign/icon carries the same meaning). */
export const DIRECTION_WORDS: Record<Exclude<Direction, "none">, string> = { up: "up", down: "down" };
export const TONE_WORDS: Record<Exclude<Tone, "neutral">, string> = {
  positive: "favourable",
  negative: "unfavourable",
  warning: "caution",
};

/** Up / down triangle for a signed value (decorative; the +/- sign is in the text). */
export function DirectionIcon({ direction, size = 12 }: { direction: Direction; size?: number }) {
  if (direction === "none") return null;
  return <Icon name={direction === "up" ? "up" : "down"} size={size} className={`dir-icon dir-icon--${direction}`} />;
}

/**
 * Icon for a tone. When the value text starts with a sign it shows the direction (a gain or loss);
 * otherwise a check (favourable), cross (unfavourable) or triangle (caution). Includes hidden text.
 */
export function ToneIcon({ tone, value, size = 14 }: { tone: Tone | null | undefined; value?: string; size?: number }) {
  if (!tone || tone === "neutral") return null;
  const dir = value !== undefined ? directionOfText(value) : "none";
  if (dir !== "none" && tone !== "warning") {
    return (
      <span className={`tone-icon tone-icon--${tone}`}>
        <Icon name={dir === "up" ? "up" : "down"} size={size} />
      </span>
    );
  }
  const name = tone === "positive" ? "check" : tone === "negative" ? "cross" : "warning";
  return (
    <span className={`tone-icon tone-icon--${tone}`}>
      <Icon name={name} size={size} />
      <span className="visually-hidden"> ({TONE_WORDS[tone]})</span>
    </span>
  );
}
