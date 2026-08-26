import * as THREE from "three";

/**
 * Pushes near-flat, outward-facing vertices along their normal in a soft
 * radial falloff — turns a flat extruded cap into a gently pillowed leather
 * surface instead of a mathematically flat plane.
 */
export function applyPillowBulge(
  geometry: THREE.BufferGeometry,
  amplitude: number,
  halfWidth: number,
  halfHeight: number,
  centerY: number
) {
  const pos = geometry.attributes.position;
  const norm = geometry.attributes.normal;
  if (!norm) return;

  for (let i = 0; i < pos.count; i++) {
    const nz = norm.getZ(i);
    if (Math.abs(nz) < 0.9) continue;

    const x = pos.getX(i);
    const y = pos.getY(i);
    const nx = THREE.MathUtils.clamp(x / halfWidth, -1, 1);
    const ny = THREE.MathUtils.clamp((y - centerY) / halfHeight, -1, 1);
    const falloff = Math.max(Math.cos((nx * Math.PI) / 2), 0) * Math.max(Math.cos((ny * Math.PI) / 2), 0);
    const sign = Math.sign(nz);
    pos.setZ(i, pos.getZ(i) + sign * amplitude * falloff);
  }
  pos.needsUpdate = true;
  geometry.computeVertexNormals();
}

/**
 * Tags vertices near the front/back cap boundary with a darkened vertex
 * color, approximating hand-finished "edge paint" around a leather panel
 * without an extra draw call. Requires `material.vertexColors = true`.
 */
export function applyEdgeTint(
  geometry: THREE.BufferGeometry,
  zFront: number,
  zBack: number,
  band: number,
  darken: number
) {
  const pos = geometry.attributes.position;
  const norm = geometry.attributes.normal;
  const colors = new Float32Array(pos.count * 3);

  for (let i = 0; i < pos.count; i++) {
    const z = pos.getZ(i);
    const nz = norm.getZ(i);
    const nearFront = Math.abs(z - zFront) < band;
    const nearBack = Math.abs(z - zBack) < band;
    const oblique = Math.abs(nz) < 0.9;
    const shade = (nearFront || nearBack) && oblique ? darken : 1;
    colors[i * 3] = shade;
    colors[i * 3 + 1] = shade;
    colors[i * 3 + 2] = shade;
  }
  geometry.setAttribute("color", new THREE.BufferAttribute(colors, 3));
}

/** A rounded-rectangle 2D profile, reused as an extrusion cross-section for
 * straps and handles (a flattened leather profile, not a bare cylinder). */
export function roundedRectShape(width: number, height: number, radius: number): THREE.Shape {
  const w = width / 2;
  const h = height / 2;
  const r = Math.min(radius, w, h);
  const shape = new THREE.Shape();
  shape.moveTo(-w + r, -h);
  shape.lineTo(w - r, -h);
  shape.quadraticCurveTo(w, -h, w, -h + r);
  shape.lineTo(w, h - r);
  shape.quadraticCurveTo(w, h, w - r, h);
  shape.lineTo(-w + r, h);
  shape.quadraticCurveTo(-w, h, -w, h - r);
  shape.lineTo(-w, -h + r);
  shape.quadraticCurveTo(-w, -h, -w + r, -h);
  return shape;
}

/** Closed rounded-rectangle perimeter points at a fixed z, used to trace a
 * stitched border around a panel edge. */
export function roundedRectPerimeter(
  halfWidth: number,
  halfHeight: number,
  radius: number,
  z: number,
  segmentsPerCorner = 6
): THREE.Vector3[] {
  const r = Math.min(radius, halfWidth, halfHeight);
  const corners: [number, number, number][] = [
    [halfWidth - r, -halfHeight + r, -Math.PI / 2],
    [halfWidth - r, halfHeight - r, 0],
    [-halfWidth + r, halfHeight - r, Math.PI / 2],
    [-halfWidth + r, -halfHeight + r, Math.PI],
  ];
  const points: THREE.Vector3[] = [];
  for (const [cx, cy, startAngle] of corners) {
    for (let i = 0; i <= segmentsPerCorner; i++) {
      const angle = startAngle + (i / segmentsPerCorner) * (Math.PI / 2);
      points.push(new THREE.Vector3(cx + Math.cos(angle) * r, cy + Math.sin(angle) * r, z));
    }
  }
  return points;
}

/**
 * Sweeps a closed 2D profile along a 3D curve using a stable, fixed-up
 * frame rather than three.js's built-in Frenet-frame extrusion. Frenet
 * frames twist unpredictably wherever a curve's curvature direction
 * reverses (exactly what happens at the apex of a strap or handle arc),
 * which flips a flat profile's face toward the camera at random — this
 * avoids that by deriving normal/binormal from a constant world-up
 * reference instead of the curve's own second derivative.
 */
export function buildRibbonGeometry(
  curve: THREE.CatmullRomCurve3,
  profile: THREE.Vector2[],
  steps: number
): THREE.BufferGeometry {
  const worldUp = new THREE.Vector3(0, 1, 0);
  const fallbackRef = new THREE.Vector3(1, 0, 0);
  const profileCount = profile.length;

  const positions: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];

  for (let i = 0; i <= steps; i++) {
    const t = i / steps;
    const point = curve.getPointAt(t);
    const tangent = curve.getTangentAt(t).normalize();
    const ref = Math.abs(tangent.dot(worldUp)) > 0.98 ? fallbackRef : worldUp;
    const binormal = new THREE.Vector3().crossVectors(ref, tangent).normalize();
    const normal = new THREE.Vector3().crossVectors(tangent, binormal).normalize();

    for (let j = 0; j < profileCount; j++) {
      const p = profile[j];
      positions.push(
        point.x + binormal.x * p.x + normal.x * p.y,
        point.y + binormal.y * p.x + normal.y * p.y,
        point.z + binormal.z * p.x + normal.z * p.y
      );
      uvs.push(i / steps, j / profileCount);
    }
  }

  for (let i = 0; i < steps; i++) {
    for (let j = 0; j < profileCount; j++) {
      const jn = (j + 1) % profileCount;
      const a = i * profileCount + j;
      const b = i * profileCount + jn;
      const c = (i + 1) * profileCount + j;
      const d = (i + 1) * profileCount + jn;
      indices.push(a, b, c, b, d, c);
    }
  }

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  geometry.setAttribute("uv", new THREE.Float32BufferAttribute(uvs, 2));
  geometry.setIndex(indices);
  geometry.computeVertexNormals();
  return geometry;
}

/** A muted, slightly darker tone derived from a base color — used for
 * tonal stitching thread that reads as intentional rather than mismatched. */
export function tonalThreadColor(colorHex: string): string {
  const c = new THREE.Color(colorHex);
  const hsl = { h: 0, s: 0, l: 0 };
  c.getHSL(hsl);
  return new THREE.Color()
    .setHSL(hsl.h, hsl.s * 0.55, THREE.MathUtils.clamp(hsl.l * 0.7 + 0.03, 0.06, 0.62))
    .getStyle();
}
