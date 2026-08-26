"use client";

import { useMemo } from "react";
import * as THREE from "three";
import type { HardwareOption } from "@/types/configurator";
import { createHardwareMaterial } from "@/lib/materials";
import { roundedRectPerimeter, tonalThreadColor } from "@/lib/geometryUtils";
import { ZipperTrack } from "../shared/ZipperTrack";
import { Stitching } from "../shared/Stitching";
import { PACK_FLAT_Z, PACK_HEIGHT, PACK_SEAM_RATIO } from "./geometry";

interface FrontPocketProps {
  hardware: HardwareOption;
  bodyColorHex: string;
}

const SEAM_Y = PACK_HEIGHT * PACK_SEAM_RATIO;
const POCKET_X = -0.24;
const TOP_Y = PACK_HEIGHT - 0.13;
const BOTTOM_Y = SEAM_Y + 0.09;
const ZIP_Z = PACK_FLAT_Z + 0.018;

function buildPocketCurve(): THREE.CatmullRomCurve3 {
  return new THREE.CatmullRomCurve3([
    new THREE.Vector3(POCKET_X, TOP_Y, ZIP_Z),
    new THREE.Vector3(POCKET_X - 0.004, (TOP_Y + BOTTOM_Y) / 2, ZIP_Z + 0.002),
    new THREE.Vector3(POCKET_X, BOTTOM_Y, ZIP_Z),
  ]);
}

/** The vertical front-pocket zipper on the upper-left of the flap panel,
 * dressed with a stitched pocket boundary so it reads as a real welt
 * pocket built into the panel rather than a track floating on top. */
export function BackpackFrontPocket({ hardware, bodyColorHex }: FrontPocketProps) {
  const curve = useMemo(() => buildPocketCurve(), []);
  const metalMaterial = useMemo(() => createHardwareMaterial(hardware), [hardware]);
  const stitchColor = useMemo(() => tonalThreadColor(bodyColorHex), [bodyColorHex]);

  const sliderPoint = useMemo(() => curve.getPointAt(0.07), [curve]);
  const sliderGeometry = useMemo(() => new THREE.BoxGeometry(0.02, 0.026, 0.016), []);
  const pullGeometry = useMemo(() => new THREE.TorusGeometry(0.018, 0.005, 8, 16), []);

  const pocketOutline = useMemo(() => {
    const halfW = 0.075;
    const halfH = (TOP_Y - BOTTOM_Y) / 2 + 0.02;
    const centerY = (TOP_Y + BOTTOM_Y) / 2;
    return roundedRectPerimeter(halfW, halfH, 0.02, PACK_FLAT_Z + 0.006).map(
      (p) => new THREE.Vector3(p.x + POCKET_X + halfW * 0.15, p.y + centerY, p.z)
    );
  }, []);

  return (
    <group>
      <Stitching points={pocketOutline} closed colorHex={stitchColor} spacing={0.02} />
      <ZipperTrack curve={curve} hardware={hardware} tapeColorHex={bodyColorHex} tapeRadius={0.0075} toothRadius={0.015} toothSpacing={0.02} />
      <mesh
        geometry={sliderGeometry}
        material={metalMaterial}
        position={[sliderPoint.x, sliderPoint.y, sliderPoint.z + 0.01]}
        castShadow
      />
      <mesh
        geometry={pullGeometry}
        material={metalMaterial}
        position={[sliderPoint.x, sliderPoint.y - 0.018, sliderPoint.z + 0.012]}
        rotation={[0, Math.PI / 2, 0]}
        castShadow
      />
    </group>
  );
}
