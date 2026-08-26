"use client";

import { useMemo } from "react";
import * as THREE from "three";
import type { HardwareOption, MaterialOption } from "@/types/configurator";
import { createHardwareMaterial, createLeatherMaterial, createTrimMaterial } from "@/lib/materials";
import { buildRibbonGeometry, roundedRectShape, tonalThreadColor } from "@/lib/geometryUtils";
import { Stitching } from "../shared/Stitching";
import { PACK_FLAT_Z, PACK_HEIGHT } from "./geometry";

interface BackpackStrapsProps {
  colorHex: string;
  hardware: HardwareOption;
  flapSurface: MaterialOption["surface"];
}

const STRAP_PROFILE = roundedRectShape(0.085, 0.024, 0.011).getPoints(6);
const STRAP_BACK_Z = -(PACK_FLAT_Z + 0.016);

function buildStrapCurve(sign: 1 | -1): THREE.CatmullRomCurve3 {
  const topY = PACK_HEIGHT - 0.05;
  const midY = PACK_HEIGHT * 0.56;
  const bottomY = 0.1;

  return new THREE.CatmullRomCurve3([
    new THREE.Vector3(sign * 0.1, topY, STRAP_BACK_Z),
    new THREE.Vector3(sign * 0.15, midY, STRAP_BACK_Z + 0.008),
    new THREE.Vector3(sign * 0.19, bottomY, STRAP_BACK_Z),
  ]);
}

const PAD_SHAPE = roundedRectShape(0.062, 0.08, 0.016);

/**
 * Two adjustable shoulder straps — a plain trim-leather strap with a
 * distinct padded pad at the shoulder-contact zone, textured in the same
 * material as the flap (matching the reference's visible padded
 * construction there) rather than one uniform material along the whole
 * length — running down the back with a slide-buckle adjuster and rivets
 * at both attachment points.
 */
export function BackpackStraps({ colorHex, hardware, flapSurface }: BackpackStrapsProps) {
  const curves = useMemo(() => [buildStrapCurve(-1), buildStrapCurve(1)], []);
  const geometries = useMemo(
    () => curves.map((curve) => buildRibbonGeometry(curve, STRAP_PROFILE, 32)),
    [curves]
  );

  const material = useMemo(() => createTrimMaterial(colorHex), [colorHex]);
  const padMaterial = useMemo(() => createLeatherMaterial(flapSurface, colorHex), [flapSurface, colorHex]);
  const stitchColor = useMemo(() => tonalThreadColor(colorHex), [colorHex]);
  const buckleMaterial = useMemo(() => createHardwareMaterial(hardware), [hardware]);
  const buckleGeometry = useMemo(() => new THREE.TorusGeometry(0.033, 0.006, 6, 16), []);
  const rivetGeometry = useMemo(() => new THREE.CylinderGeometry(0.0095, 0.0095, 0.006, 12), []);
  const padGeometry = useMemo(
    () =>
      new THREE.ExtrudeGeometry(PAD_SHAPE, {
        depth: 0.006,
        bevelEnabled: true,
        bevelThickness: 0.002,
        bevelSize: 0.002,
        bevelSegments: 2,
      }),
    []
  );

  const padPlacements = useMemo(
    () =>
      curves.map((curve) => {
        const t = 0.24;
        const point = curve.getPointAt(t);
        const tangent = curve.getTangentAt(t).normalize();
        const quaternion = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), tangent);
        return { point, quaternion };
      }),
    [curves]
  );

  return (
    <group>
      {geometries.map((geo, i) => (
        <mesh key={i} geometry={geo} material={material} castShadow receiveShadow />
      ))}
      {curves.map((curve, i) => (
        <Stitching key={i} points={curve.getPoints(24)} colorHex={stitchColor} spacing={0.022} />
      ))}
      {padPlacements.map((p, i) => (
        <mesh
          key={i}
          geometry={padGeometry}
          material={padMaterial}
          position={[p.point.x, p.point.y, p.point.z - 0.009]}
          quaternion={p.quaternion}
          castShadow
        />
      ))}
      {curves.map((curve, i) => {
        const buckle = curve.getPointAt(0.58);
        const top = curve.getPointAt(0.02);
        const bottom = curve.getPointAt(0.98);
        return (
          <group key={i}>
            <mesh
              geometry={buckleGeometry}
              material={buckleMaterial}
              position={[buckle.x, buckle.y, buckle.z + 0.011]}
              rotation={[Math.PI / 2, 0, 0]}
              castShadow
            />
            <mesh geometry={rivetGeometry} material={buckleMaterial} position={[top.x, top.y, top.z + 0.011]} rotation={[Math.PI / 2, 0, 0]} castShadow />
            <mesh geometry={rivetGeometry} material={buckleMaterial} position={[bottom.x, bottom.y, bottom.z + 0.011]} rotation={[Math.PI / 2, 0, 0]} castShadow />
          </group>
        );
      })}
    </group>
  );
}
