import { useId, type ReactNode } from "react";
import type { Provenance } from "../api/types";
import { SceneHero, type SceneId } from "../three";
import { ProvenanceMark } from "./ProvenanceMark";

export interface SceneHeroSlotProps {
  scene: SceneId;
  runId: string;
  /** Visible title of the hero ("Volatility landscape"). */
  title: string;
  /**
   * Text alternative of the 3D stage (the scene payload's `alt`). The canvas region inside the
   * stage labels itself with that same payload text (three/SceneFrame: role="img" + aria-label),
   * so it is not repeated here; kept for call-site compatibility and as documentation.
   */
  alt?: string;
  provenance?: Provenance | null;
  provenanceLabel?: string;
  /** The hero shows synthetic demo data: the title's mark says so (see ProvenanceMark). */
  synthetic?: boolean;
  /**
   * One caption under the stage (what is plotted, sampling note, units), rendered as the figure's
   * <figcaption>. When given, the scene's own default caption is suppressed (only one caption).
   * When omitted, the scene shows its default caption (axes and scales) in 3D mode.
   */
  caption?: ReactNode;
  /** The flat twin with exact numbers (table, heatmap, 2D chart). Always rendered. */
  flat: ReactNode;
  /** Heading of the flat twin. */
  flatTitle?: string;
  height?: number;
  headingLevel?: 2 | 3;
}

/**
 * A 3D hero paired with its flat, readable twin.
 *
 * Structure (valid ARIA): a <figure> labelled by the hero title holds the stage and its caption.
 * The stage contains the scene's toolbar (3D / flat switch, camera buttons) and the canvas region;
 * only that canvas region is role="img" (with the scene's text alternative), so the interactive
 * buttons are never inside an image. Every number the stage shows is also in the flat twin
 * rendered right after it, which is never hidden behind a toggle.
 */
export function SceneHeroSlot({
  scene,
  runId,
  title,
  provenance,
  provenanceLabel,
  synthetic,
  caption,
  flat,
  flatTitle = "Same data as a flat view, with exact numbers",
  height = 420,
  headingLevel = 2,
}: SceneHeroSlotProps) {
  const id = useId();
  const titleId = `${id}-title`;
  const captionId = `${id}-caption`;
  const Heading = headingLevel === 2 ? "h2" : "h3";
  const Sub = headingLevel === 2 ? "h3" : "h4";
  const hasCaption = caption !== undefined && caption !== null && caption !== false && caption !== "";
  return (
    <section className="scene-slot" aria-labelledby={titleId}>
      <Heading id={titleId} className="scene-slot__title">
        {title}
        {provenance ? (
          <>
            {" "}
            <ProvenanceMark kind={provenance} label={provenanceLabel} synthetic={synthetic} />
          </>
        ) : null}
      </Heading>
      <figure className="scene-slot__figure" aria-labelledby={titleId} aria-describedby={hasCaption ? captionId : undefined}>
        <div className="scene-slot__stage">
          {/* caption={null}: the slot's figcaption is the only caption when the view gives one. */}
          <SceneHero scene={scene} runId={runId} height={height} caption={hasCaption ? null : undefined} />
        </div>
        {hasCaption ? (
          <figcaption id={captionId} className="scene-slot__caption">
            {caption}
          </figcaption>
        ) : null}
      </figure>
      <div className="scene-slot__flat">
        <Sub className="scene-slot__flat-title">{flatTitle}</Sub>
        {flat}
      </div>
    </section>
  );
}
