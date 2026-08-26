"use client";

import { useMemo } from "react";
import * as THREE from "three";
import type { HardwareOption } from "@/types/configurator";
import { createHardwareMaterial } from "@/lib/materials";
import { PACK_FLAT_Z, PACK_WIDTH_BOTTOM } from "./geometry";

interface BackpackFeetProps {
  hardware: HardwareOption;
}

const FOOT_RADIUS = 0.013;
const FOOT_HEIGHT = 0.009;
const HALF_W = PACK_WIDTH_BOTTOM / 2 - 0.055;
const HALF_Z = PACK_FLAT_Z - 0.018;

/**
 * Four small protective feet on the underside — a structural detail visible
 * from low/underside angles on the real product's flat-bottomed
 * construction, kept out of the way of the hero front-facing view.
 */
export function BackpackFeet({ hardware }: BackpackFeetProps) {
  const material = useMemo(() => createHardwareMaterial(hardware), [hardware]);
  const geometry = useMemo(
    () => new THREE.CylinderGeometry(FOOT_RADIUS, FOOT_RADIUS * 1.1, FOOT_HEIGHT, 16),
    []
  );

  const positions: [number, number, number][] = [
    [-HALF_W, -0.002, HALF_Z],
    [HALF_W, -0.002, HALF_Z],
    [-HALF_W, -0.002, -HALF_Z],
    [HALF_W, -0.002, -HALF_Z],
  ];

  return (
    <group>
      {positions.map((pos, i) => (
        <mesh key={i} geometry={geometry} material={material} position={pos} castShadow />
      ))}
    </group>
  );
}
