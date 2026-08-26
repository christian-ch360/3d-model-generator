"use client";

import { useMemo } from "react";
import * as THREE from "three";
import type { HardwareOption } from "@/types/configurator";
import { createHardwareMaterial, createTrimMaterial } from "@/lib/materials";
import { diamondTabShape } from "./Handle";
import { PACK_FLAT_Z, PACK_HEIGHT, PACK_SEAM_RATIO } from "./geometry";

interface BackpackHardwareProps {
  hardware: HardwareOption;
  colorHex: string;
}

const TAG_X = 0.16;
const TAG_TOP_Y = PACK_HEIGHT - 0.08;
const CLOSURE_Y = PACK_HEIGHT * PACK_SEAM_RATIO + 0.045;

/** The hanging diamond brand charm — a neutral leather placeholder (no
 * logo) until a real mark is available, dressed with a small swiveling
 * metal ring so it reads as genuinely attached rather than embedded. */
export function BackpackHardware({ hardware, colorHex }: BackpackHardwareProps) {
  const metalMaterial = useMemo(() => createHardwareMaterial(hardware), [hardware]);
  const trimMaterial = useMemo(() => createTrimMaterial(colorHex), [colorHex]);

  const tagGeometry = useMemo(() => {
    const shape = diamondTabShape(0.07);
    return new THREE.ExtrudeGeometry(shape, {
      depth: 0.012,
      bevelEnabled: true,
      bevelThickness: 0.0035,
      bevelSize: 0.0035,
      bevelSegments: 3,
    });
  }, []);

  const ringGeometry = useMemo(() => new THREE.TorusGeometry(0.013, 0.0032, 8, 16), []);
  const loopGeometry = useMemo(() => new THREE.TorusGeometry(0.008, 0.0022, 6, 12), []);
  const closureGeometry = useMemo(() => new THREE.CylinderGeometry(0.009, 0.009, 0.004, 16), []);

  const tagY = TAG_TOP_Y - 0.055;

  return (
    <group>
      <mesh
        geometry={loopGeometry}
        material={metalMaterial}
        position={[TAG_X, TAG_TOP_Y + 0.006, PACK_FLAT_Z + 0.018]}
        rotation={[0, Math.PI / 2, 0]}
        castShadow
      />
      <mesh
        geometry={ringGeometry}
        material={metalMaterial}
        position={[TAG_X, TAG_TOP_Y - 0.014, PACK_FLAT_Z + 0.02]}
        castShadow
      />
      <mesh
        geometry={tagGeometry}
        material={trimMaterial}
        position={[TAG_X, tagY, PACK_FLAT_Z + 0.02]}
        rotation={[0, 0, -0.05]}
        castShadow
      />
      {/* Subtle magnetic-closure snap at the flap/body seam center — small
          and low-profile so it doesn't compete with the flap or the tag. */}
      <mesh
        geometry={closureGeometry}
        material={metalMaterial}
        position={[0, CLOSURE_Y, PACK_FLAT_Z + 0.006]}
        rotation={[Math.PI / 2, 0, 0]}
        castShadow
      />
    </group>
  );
}
