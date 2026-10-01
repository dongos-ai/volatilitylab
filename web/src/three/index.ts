/**
 * 3D hero scenes. Import only from here:
 *
 *   import { SceneHero, VolatilityLandscapeFlat } from "../../three";
 *   <SceneHeroSlot scene="volatility_landscape" runId={runId} title=... alt={scene.alt}
 *     flat={<VolatilityLandscapeFlat runId={runId} />} />
 *
 * SceneHero and the flat twins are small (main bundle); three.js, react-three-fiber and the
 * scene code load lazily in their own chunk (./SceneHeroImpl).
 */
export { SceneHero } from "./SceneHero";
export type { SceneData, SceneHeroProps, SceneId, SceneImplProps } from "./SceneHero";
export { RegimeSpaceFlat, SceneFlatTwin, VolatilityLandscapeFlat, useSceneData } from "./flat";
export type { FlatTwinProps } from "./flat";
export { RegimeGlyph } from "./RegimeGlyph";
export { GLYPH_NAMES } from "./mapping";
