"use client";

import { useMemo } from "react";
import * as THREE from "three";
import type { HardwareOption } from "@/types/configurator";
import { createHardwareMaterial } from "@/lib/materials";
import { BAG_HEIGHT, BAG_WIDTH_BOTTOM, BAG_WIDTH_TOP, BAG_DEPTH } from "./geometry";

interface BagHardwareProps {
  hardware: HardwareOption;
}

/**
 * D-rings (with a mounting bail plate so they read as attached, not
 * floating) and foot studs — the small metal details that sell the finish
 * of a bag. All share one hardware material instance.
 */
export function BagHardware({ hardware }: BagHardwareProps) {
  const material = useMemo(() => createHardwareMaterial(hardware), [hardware]);

  const ringGeometry = useMemo(() => new THREE.TorusGeometry(0.062, 0.012, 12, 24), []);
  const bailGeometry = useMemo(() => new THREE.BoxGeometry(0.05, 0.036, 0.01), []);
  const footGeometry = useMemo(() => {
    const g = new THREE.CylinderGeometry(0.026, 0.034, 0.026, 16);
    return g;
  }, []);
  const footCapGeometry = useMemo(() => new THREE.SphereGeometry(0.027, 16, 8, 0, Math.PI * 2, 0, Math.PI / 2), []);

  const attachX = (BAG_WIDTH_TOP / 2) * 0.82;
  const ringY = BAG_HEIGHT - 0.02;

  const footInsetX = BAG_WIDTH_BOTTOM / 2 - 0.09;
  const footZ = BAG_DEPTH / 2 - 0.09;
  const footY = -0.015;

  const footPositions: [number, number, number][] = [
    [-footInsetX, footY, footZ],
    [footInsetX, footY, footZ],
    [-footInsetX, footY, -footZ],
    [footInsetX, footY, -footZ],
  ];

  return (
    <group>
      {[-attachX, attachX].map((x) => (
        <group key={x} position={[x, ringY, 0.015]}>
          <mesh geometry={bailGeometry} material={material} position={[0, 0.02, -0.005]} castShadow />
          <mesh geometry={ringGeometry} material={material} rotation={[Math.PI / 2, 0, 0]} castShadow />
        </group>
      ))}

      {footPositions.map((pos, i) => (
        <group key={i} position={pos}>
          <mesh geometry={footGeometry} material={material} castShadow />
          <mesh geometry={footCapGeometry} material={material} position={[0, 0.013, 0]} castShadow />
        </group>
      ))}
    </group>
  );
}
