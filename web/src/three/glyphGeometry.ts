/**
 * 3D marker shapes for the regime states, one per `tokens.regime_glyph` name, so that a state is
 * told apart by shape as well as colour (the flat scatter uses the matching 2D Plotly symbols):
 * circle -> sphere, square -> cube, diamond -> octahedron, triangle-up -> triangular pyramid,
 * cross -> 3D plus, x -> 3D plus turned 45 deg, star -> extruded five-point star,
 * hexagon -> hexagonal prism. All are centred and of similar visual size for radius `r`.
 * Vertex counts stay small because every point is an instance of these.
 */
import {
  BoxGeometry,
  type BufferGeometry,
  ConeGeometry,
  CylinderGeometry,
  ExtrudeGeometry,
  OctahedronGeometry,
  Shape,
  SphereGeometry,
} from "three";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";

function plusGeometry(r: number): BufferGeometry {
  const a = 2.3 * r;
  const t = 0.62 * r;
  const parts = [new BoxGeometry(a, t, t), new BoxGeometry(t, a, t), new BoxGeometry(t, t, a)];
  const merged = mergeGeometries(parts, false);
  for (const p of parts) p.dispose();
  return merged ?? new SphereGeometry(r, 12, 8);
}

function starGeometry(r: number): BufferGeometry {
  const shape = new Shape();
  const outer = 1.4 * r;
  const inner = 0.6 * r;
  for (let i = 0; i < 10; i++) {
    const angle = Math.PI / 2 + (i * Math.PI) / 5;
    const radius = i % 2 === 0 ? outer : inner;
    const x = Math.cos(angle) * radius;
    const y = Math.sin(angle) * radius;
    if (i === 0) shape.moveTo(x, y);
    else shape.lineTo(x, y);
  }
  shape.closePath();
  const geometry = new ExtrudeGeometry(shape, { depth: 0.75 * r, bevelEnabled: false, curveSegments: 1 });
  geometry.translate(0, 0, -0.375 * r);
  return geometry;
}

export function glyphGeometry(glyph: string, r: number): BufferGeometry {
  switch (glyph) {
    case "square":
      return new BoxGeometry(1.6 * r, 1.6 * r, 1.6 * r);
    case "diamond":
      return new OctahedronGeometry(1.35 * r);
    case "triangle-up":
      return new ConeGeometry(1.25 * r, 2.1 * r, 3);
    case "cross":
      return plusGeometry(r);
    case "x": {
      const g = plusGeometry(r);
      g.rotateZ(Math.PI / 4);
      g.rotateY(Math.PI / 4);
      return g;
    }
    case "star":
      return starGeometry(r);
    case "hexagon":
      return new CylinderGeometry(1.15 * r, 1.15 * r, 1.15 * r, 6);
    default:
      return new SphereGeometry(1.05 * r, 14, 10);
  }
}
