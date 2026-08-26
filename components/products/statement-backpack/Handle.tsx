"use client";

import { useMemo } from "react";
import * as THREE from "three";
import type { MaterialOption } from "@/types/configurator";
import { createLeatherMaterial } from "@/lib/materials";
import { buildRibbonGeometry, roundedRectShape, tonalThreadColor } from "@/lib/geometryUtils";
import { Stitching } from "../shared/Stitching";
import { PACK_HEIGHT } from "./geometry";

interface BackpackHandleProps {
  colorHex: string;
  flapSurface: MaterialOption["surface"];
}

const HANDLE_PROFILE = roundedRectShape(0.05, 0.024, 0.011).getPoints(6);
const HALF_SPAN = 0.085;
const BASE_Y = PACK_HEIGHT - 0.02;
const APEX_Y = PACK_HEIGHT + 0.06;

function buildHandleCurve(): THREE.CatmullRomCurve3 {
  return new THREE.CatmullRomCurve3([
    new THREE.Vector3(-HALF_SPAN, BASE_Y, 0.025),
    new THREE.Vector3(-HALF_SPAN * 0.55, APEX_Y, 0.008),
    new THREE.Vector3(0, APEX_Y + 0.012, 0),
    new THREE.Vector3(HALF_SPAN * 0.55, APEX_Y, 0.008),
    new THREE.Vector3(HALF_SPAN, BASE_Y, 0.025),
  ]);
}

/** A kite/diamond tab — the reinforcement plate under the handle and the
 * hanging brand charm both use this silhouette, matching the reference. */
export function diamondTabShape(size: number): THREE.Shape {
  const shape = new THREE.Shape();
  shape.moveTo(0, size);
  shape.lineTo(size * 0.6, 0);
  shape.lineTo(0, -size * 1.25);
  shape.lineTo(-size * 0.6, 0);
  shape.closePath();
  return shape;
}

/**
 * The single top grab handle — a slim soft loop built from the flap's own
 * material. The reference photography shows a small, plain hanging loop
 * with no reinforcement hardware (the diamond tab + rivet construction
 * belongs to the duffel's handles, a different product, not this one).
 */
export function BackpackHandle({ colorHex, flapSurface }: BackpackHandleProps) {
  const curve = useMemo(() => buildHandleCurve(), []);
  const geometry = useMemo(() => buildRibbonGeometry(curve, HANDLE_PROFILE, 32), [curve]);

  const handleMaterial = useMemo(() => createLeatherMaterial(flapSurface, colorHex), [flapSurface, colorHex]);
  const stitchColor = useMemo(() => tonalThreadColor(colorHex), [colorHex]);

  return (
    <group>
      <mesh geometry={geometry} material={handleMaterial} castShadow receiveShadow />
      <Stitching points={curve.getPoints(24)} colorHex={stitchColor} spacing={0.022} />
    </group>
  );
}
