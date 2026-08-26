"use client";

import { useMemo } from "react";
import * as THREE from "three";
import type { HardwareOption } from "@/types/configurator";
import { createHardwareMaterial } from "@/lib/materials";
import { ZipperTrack } from "../shared/ZipperTrack";
import { BAG_DEPTH, BAG_HEIGHT, BAG_WIDTH_TOP } from "./geometry";

interface BagZipperProps {
  hardware: HardwareOption;
  bodyColorHex: string;
}

function buildZipperCurve(): THREE.CatmullRomCurve3 {
  const halfTop = BAG_WIDTH_TOP / 2;
  return new THREE.CatmullRomCurve3([
    new THREE.Vector3(-halfTop * 0.86, BAG_HEIGHT - 0.05, BAG_DEPTH / 2 + 0.06),
    new THREE.Vector3(0, BAG_HEIGHT - 0.07, BAG_DEPTH / 2 + 0.08),
    new THREE.Vector3(halfTop * 0.86, BAG_HEIGHT - 0.05, BAG_DEPTH / 2 + 0.06),
  ]);
}

/** The top-opening zipper track plus its slider/pull housing, tinted to
 * match the selected hardware finish. */
export function BagZipper({ hardware, bodyColorHex }: BagZipperProps) {
  const curve = useMemo(() => buildZipperCurve(), []);
  const metalMaterial = useMemo(() => createHardwareMaterial(hardware), [hardware]);

  const sliderPoint = useMemo(() => curve.getPointAt(0.58), [curve]);
  const pullGeometry = useMemo(() => new THREE.TorusGeometry(0.026, 0.007, 8, 16), []);
  const sliderGeometry = useMemo(() => new THREE.BoxGeometry(0.034, 0.026, 0.026), []);

  return (
    <group>
      <ZipperTrack curve={curve} hardware={hardware} tapeColorHex={bodyColorHex} />
      <mesh
        geometry={sliderGeometry}
        material={metalMaterial}
        position={[sliderPoint.x, sliderPoint.y + 0.016, sliderPoint.z]}
        castShadow
      />
      <mesh
        geometry={pullGeometry}
        material={metalMaterial}
        position={[sliderPoint.x + 0.01, sliderPoint.y - 0.005, sliderPoint.z + 0.012]}
        rotation={[Math.PI / 2.3, 0, 0]}
        castShadow
      />
    </group>
  );
}
