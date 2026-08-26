"use client";

import { useMemo } from "react";
import * as THREE from "three";
import type { MaterialOption } from "@/types/configurator";
import { createLeatherMaterial } from "@/lib/materials";
import { buildRibbonGeometry, roundedRectShape, tonalThreadColor } from "@/lib/geometryUtils";
import { Stitching } from "../shared/Stitching";
import { BAG_DEPTH, BAG_HEIGHT } from "./geometry";

interface BagHandlesProps {
  colorHex: string;
  surface: MaterialOption["surface"];
}

const HANDLE_OFFSET = 0.4;
const HANDLE_PROFILE = roundedRectShape(0.052, 0.024, 0.011).getPoints(6);

function buildHandleCurve(x: number): THREE.CatmullRomCurve3 {
  const zFront = BAG_DEPTH * 0.22;
  const zBack = -BAG_DEPTH * 0.22;
  const baseY = BAG_HEIGHT - 0.02;
  const apexY = BAG_HEIGHT + 0.34;

  return new THREE.CatmullRomCurve3([
    new THREE.Vector3(x, baseY, zFront),
    new THREE.Vector3(x, apexY * 0.7, zFront * 0.5),
    new THREE.Vector3(x, apexY, 0),
    new THREE.Vector3(x, apexY * 0.7, zBack * 0.5),
    new THREE.Vector3(x, baseY, zBack),
  ]);
}

/** Two matching leather loop handles, each with a flattened stitched profile
 * and a small base tab where it anchors into the top of the bag body. */
export function BagHandles({ colorHex, surface }: BagHandlesProps) {
  const curves = useMemo(
    () => [buildHandleCurve(-HANDLE_OFFSET), buildHandleCurve(HANDLE_OFFSET)],
    []
  );

  const geometries = useMemo(
    () => curves.map((curve) => buildRibbonGeometry(curve, HANDLE_PROFILE, 48)),
    [curves]
  );

  const tabGeometry = useMemo(() => new THREE.CylinderGeometry(0.05, 0.055, 0.018, 20), []);

  const material = useMemo(() => createLeatherMaterial(surface, colorHex), [surface, colorHex]);
  const stitchColor = useMemo(() => tonalThreadColor(colorHex), [colorHex]);

  const tabPositions = useMemo(() => {
    const zFront = BAG_DEPTH * 0.22;
    const zBack = -BAG_DEPTH * 0.22;
    const y = BAG_HEIGHT - 0.015;
    return [-HANDLE_OFFSET, HANDLE_OFFSET].flatMap((x) => [
      new THREE.Vector3(x, y, zFront),
      new THREE.Vector3(x, y, zBack),
    ]);
  }, []);

  return (
    <group>
      {geometries.map((geo, i) => (
        <mesh key={i} geometry={geo} material={material} castShadow receiveShadow />
      ))}
      {curves.map((curve, i) => (
        <Stitching key={i} points={curve.getPoints(24)} colorHex={stitchColor} spacing={0.026} />
      ))}
      {tabPositions.map((pos, i) => (
        <mesh key={i} geometry={tabGeometry} material={material} position={pos} castShadow receiveShadow />
      ))}
    </group>
  );
}
