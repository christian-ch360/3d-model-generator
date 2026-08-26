"use client";

import { useMemo } from "react";
import * as THREE from "three";
import { Text } from "@react-three/drei";

interface MonogramProps {
  enabled: boolean;
  text: string;
  fontFile: string;
  colorHex: string;
  /** Where the monogram sits, in the product's own local space — every
   * product places this itself since "the front" differs per silhouette. */
  position: [number, number, number];
  fontSize?: number;
  rotation?: [number, number, number];
}

/** Lit metallic SDF text, shared by every product that supports a
 * monogram. Empty/disabled renders nothing so the panel stays clean. */
export function Monogram({
  enabled,
  text,
  fontFile,
  colorHex,
  position,
  fontSize = 0.16,
  rotation,
}: MonogramProps) {
  const material = useMemo(
    () =>
      new THREE.MeshStandardMaterial({
        color: new THREE.Color(colorHex),
        metalness: 0.9,
        roughness: 0.22,
        envMapIntensity: 2.4,
      }),
    [colorHex]
  );

  if (!enabled || text.trim().length === 0) return null;

  return (
    <Text
      font={fontFile}
      fontSize={fontSize}
      letterSpacing={0.04}
      anchorX="center"
      anchorY="middle"
      position={position}
      rotation={rotation}
      material={material}
      castShadow
    >
      {text.toUpperCase()}
    </Text>
  );
}
