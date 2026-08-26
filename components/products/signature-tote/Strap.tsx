"use client";

import { useMemo } from "react";
import * as THREE from "three";
import { createLeatherMaterial } from "@/lib/materials";
import { buildRibbonGeometry, roundedRectShape, tonalThreadColor } from "@/lib/geometryUtils";
import { Stitching } from "../shared/Stitching";
import { BAG_HEIGHT, BAG_WIDTH_TOP } from "./geometry";

type StrapType = "classic" | "wide";

interface BagStrapProps {
  type: StrapType;
  colorHex: string;
}

const STRAP_SURFACE = {
  roughness: 0.4,
  metalness: 0,
  normalScale: 0.1,
  clearcoat: 0.2,
  sheen: 0.1,
  sheenRoughness: 0.6,
};

const CLASSIC_PROFILE = roundedRectShape(0.05, 0.02, 0.009).getPoints(6);
const WIDE_PROFILE = roundedRectShape(0.16, 0.026, 0.01).getPoints(6);

function buildStrapCurve(): THREE.CatmullRomCurve3 {
  const halfTop = BAG_WIDTH_TOP / 2;
  const attachX = halfTop * 0.82;
  const baseY = BAG_HEIGHT - 0.02;
  const apexY = BAG_HEIGHT + 0.46;

  return new THREE.CatmullRomCurve3([
    new THREE.Vector3(-attachX, baseY, 0.02),
    new THREE.Vector3(-attachX * 0.55, apexY * 0.75, 0.01),
    new THREE.Vector3(0, apexY, 0),
    new THREE.Vector3(attachX * 0.55, apexY * 0.75, 0.01),
    new THREE.Vector3(attachX, baseY, 0.02),
  ]);
}

/** Removable shoulder strap — a stitched leather profile (rounded cord for
 * classic, a wider flat band for wide) swept along a shared attachment
 * curve, with a small keeper loop dressing each end where it meets the ring. */
export function BagStrap({ type, colorHex }: BagStrapProps) {
  const curve = useMemo(() => buildStrapCurve(), []);

  const geometry = useMemo(() => {
    const profile = type === "wide" ? WIDE_PROFILE : CLASSIC_PROFILE;
    return buildRibbonGeometry(curve, profile, 64);
  }, [type, curve]);

  const keeperGeometry = useMemo(() => {
    const width = type === "wide" ? 0.19 : 0.075;
    return new THREE.TorusGeometry(width * 0.5, 0.014, 8, 16, Math.PI);
  }, [type]);

  const material = useMemo(() => createLeatherMaterial(STRAP_SURFACE, colorHex), [colorHex]);
  const stitchColor = useMemo(() => tonalThreadColor(colorHex), [colorHex]);

  const halfTop = BAG_WIDTH_TOP / 2;
  const attachX = halfTop * 0.82;
  const baseY = BAG_HEIGHT - 0.02;

  return (
    <group>
      <mesh geometry={geometry} material={material} castShadow receiveShadow />
      <Stitching points={curve.getPoints(48)} colorHex={stitchColor} spacing={0.028} />
      <mesh
        geometry={keeperGeometry}
        material={material}
        position={[-attachX, baseY - 0.03, 0.02]}
        rotation={[Math.PI / 2, 0, Math.PI]}
        castShadow
      />
      <mesh
        geometry={keeperGeometry}
        material={material}
        position={[attachX, baseY - 0.03, 0.02]}
        rotation={[Math.PI / 2, 0, Math.PI]}
        castShadow
      />
    </group>
  );
}
