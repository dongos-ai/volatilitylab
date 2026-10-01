/**
 * Lazy entry of the 3D scenes (default export, loaded by SceneHero in its own chunk together
 * with three.js and react-three-fiber). Picks the scene for the payload; loads the payload itself
 * when SceneHero did not pass it.
 */
import { useState } from "react";
import { useScene } from "../api/hooks";
import { createSceneControls } from "./controls";
import { RegimeStage } from "./RegimeSpace";
import type { SceneImplProps } from "./SceneHero";
import { LandscapeStage } from "./VolatilityLandscape";

export default function SceneHeroImpl({
  scene,
  runId,
  active,
  reducedMotion,
  height,
  alt,
  data: given,
  controls: givenControls,
  paused = false,
  onContextLost,
}: SceneImplProps) {
  const fetched = useScene(given ? null : runId, scene);
  const [ownControls] = useState(createSceneControls);
  const data = given ?? fetched.data;
  if (!data) {
    return (
      <p className="scene-hero__message" style={{ height }}>
        {fetched.status === "error"
          ? "The 3D view could not load its data. The flat view shows the same data with exact numbers."
          : "Loading the 3D view"}
      </p>
    );
  }
  const common = { active, reducedMotion, paused, controls: givenControls ?? ownControls, height, onContextLost, alt };
  return data.scene === "volatility_landscape" ? <LandscapeStage data={data} {...common} /> : <RegimeStage data={data} {...common} />;
}
