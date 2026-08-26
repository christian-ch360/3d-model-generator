"use client";

import { useMemo } from "react";
import * as THREE from "three";
import type { MaterialOption } from "@/types/configurator";
import { createLeatherMaterial } from "@/lib/materials";
import { applyEdgeTint, applyPillowBulge, roundedRectPerimeter, tonalThreadColor } from "@/lib/geometryUtils";
import { Stitching } from "../shared/Stitching";
import { PACK_BEVEL_SIZE, PACK_BEVEL_THICKNESS, PACK_CORNER_RADIUS, PACK_DEPTH, PACK_FLAT_Z, PACK_HEIGHT, PACK_SEAM_RATIO, PACK_WIDTH_BOTTOM, PACK_WIDTH_TOP, packWidthAt } from "./geometry";

interface BackpackBodyProps {
  colorHex: string;
  bodySurface: MaterialOption["surface"];
  flapSurface: MaterialOption["surface"];
}

const SEAM_Y = PACK_HEIGHT * PACK_SEAM_RATIO;

function extrudePanel(shape: THREE.Shape): THREE.BufferGeometry {
  const geo = new THREE.ExtrudeGeometry(shape, {
    depth: PACK_DEPTH,
    bevelEnabled: true,
    bevelThickness: PACK_BEVEL_THICKNESS,
    bevelSize: PACK_BEVEL_SIZE,
    bevelSegments: 8,
    curveSegments: 24,
  });
  geo.translate(0, 0, -PACK_DEPTH / 2);
  geo.computeVertexNormals();
  return geo;
}

function buildFlapShape(): THREE.Shape {
  const shape = new THREE.Shape();
  const halfSeam = packWidthAt(SEAM_Y) / 2;
  const halfTop = PACK_WIDTH_TOP / 2;
  const r = PACK_CORNER_RADIUS;
  const localHeight = PACK_HEIGHT - SEAM_Y;

  shape.moveTo(-halfSeam, 0);
  shape.lineTo(halfSeam, 0);
  shape.lineTo(halfTop, localHeight - r);
  shape.quadraticCurveTo(halfTop, localHeight, halfTop - r, localHeight);
  shape.lineTo(-halfTop + r, localHeight);
  shape.quadraticCurveTo(-halfTop, localHeight, -halfTop, localHeight - r);
  shape.lineTo(-halfSeam, 0);
  return shape;
}

function buildLowerBodyShape(): THREE.Shape {
  const shape = new THREE.Shape();
  const halfSeam = packWidthAt(SEAM_Y) / 2;
  const halfBottom = PACK_WIDTH_BOTTOM / 2;
  const r = PACK_CORNER_RADIUS * 0.85;

  shape.moveTo(-halfBottom + r, 0);
  shape.lineTo(halfBottom - r, 0);
  shape.quadraticCurveTo(halfBottom, 0, halfBottom, r);
  shape.lineTo(halfSeam, SEAM_Y);
  shape.lineTo(-halfSeam, SEAM_Y);
  shape.lineTo(-halfBottom, r);
  shape.quadraticCurveTo(-halfBottom, 0, -halfBottom + r, 0);
  return shape;
}

/**
 * The backpack's body, built as two separately-materialed panels stacked at
 * the seam — not one mesh with a single texture stretched over it. The
 * upper flap and lower body meet at an identical width so there's no gap or
 * overlap, and each panel gets its own pillowed surface, edge tint, and
 * perimeter stitching.
 */
export function BackpackBody({ colorHex, bodySurface, flapSurface }: BackpackBodyProps) {
  const flapGeometry = useMemo(() => {
    const geo = extrudePanel(buildFlapShape());
    applyPillowBulge(geo, 0.007, PACK_WIDTH_TOP / 2, (PACK_HEIGHT - SEAM_Y) / 2, (PACK_HEIGHT - SEAM_Y) / 2);
    applyEdgeTint(geo, PACK_FLAT_Z, -PACK_FLAT_Z, PACK_BEVEL_THICKNESS * 0.9, 0.88);
    geo.translate(0, SEAM_Y, 0);
    return geo;
  }, []);

  const bodyGeometry = useMemo(() => {
    const geo = extrudePanel(buildLowerBodyShape());
    applyPillowBulge(geo, 0.009, PACK_WIDTH_BOTTOM / 2, SEAM_Y / 2, SEAM_Y / 2);
    applyEdgeTint(geo, PACK_FLAT_Z, -PACK_FLAT_Z, PACK_BEVEL_THICKNESS * 0.9, 0.88);
    return geo;
  }, []);

  const flapMaterial = useMemo(() => {
    const m = createLeatherMaterial(flapSurface, colorHex);
    m.vertexColors = true;
    return m;
  }, [flapSurface, colorHex]);

  const bodyMaterial = useMemo(() => {
    const m = createLeatherMaterial(bodySurface, colorHex);
    m.vertexColors = true;
    return m;
  }, [bodySurface, colorHex]);

  const stitchColor = useMemo(() => tonalThreadColor(colorHex), [colorHex]);

  const flapPerimeter = useMemo(() => {
    const halfW = (PACK_WIDTH_TOP / 2) * 0.88;
    const localHeight = PACK_HEIGHT - SEAM_Y;
    const halfH = (localHeight * 0.94) / 2;
    const centerY = SEAM_Y + localHeight / 2 + localHeight * 0.02;
    return roundedRectPerimeter(halfW, halfH, 0.14, PACK_FLAT_Z + 0.006).map(
      (p) => new THREE.Vector3(p.x, p.y + centerY, p.z)
    );
  }, []);

  const seamPoints = useMemo(() => {
    const halfW = packWidthAt(SEAM_Y) / 2 - 0.02;
    const z = PACK_FLAT_Z + 0.006;
    return [
      new THREE.Vector3(-halfW, SEAM_Y, z),
      new THREE.Vector3(-halfW * 0.5, SEAM_Y - 0.004, z),
      new THREE.Vector3(0, SEAM_Y, z),
      new THREE.Vector3(halfW * 0.5, SEAM_Y - 0.004, z),
      new THREE.Vector3(halfW, SEAM_Y, z),
    ];
  }, []);

  return (
    <group>
      <mesh geometry={flapGeometry} material={flapMaterial} castShadow receiveShadow />
      <mesh geometry={bodyGeometry} material={bodyMaterial} castShadow receiveShadow />
      <Stitching points={seamPoints} colorHex={stitchColor} spacing={0.024} />
      <Stitching points={flapPerimeter} closed colorHex={stitchColor} />
    </group>
  );
}
