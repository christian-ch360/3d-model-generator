"use client";

import { useEffect, useMemo } from "react";
import * as THREE from "three";
import { useGLTF } from "@react-three/drei";
import { createHardwareMaterial, createLeatherMaterial } from "@/lib/materials";
import { resolveColor, resolveHardware, resolveMaterial } from "@/lib/configuration";
import type { ProceduralProductProps } from "./ProductModel.types";
import { Monogram } from "./shared/Monogram";
import { PRODUCT_GROUND_Y } from "./shared/groundPlane";

interface GLTFProductModelProps extends ProceduralProductProps {
  url: string;
}

/**
 * Real-asset counterpart to a procedural product model. Loads a scanned
 * GLB/GLTF and applies the current selection to it by mesh-naming
 * convention: any mesh named `Body`/`Handle`/`Strap` gets the leather
 * material (from this product's "material"/"color" areas), anything under
 * a `Hardware`/`Zipper`/`Buckle` node gets the metal material (from its
 * "hardware" area), and the monogram is layered on top exactly as it is on
 * a procedural model.
 *
 * `ProductModel` is the only place that chooses between this and a
 * product's procedural implementation — everything else in the app is
 * agnostic to which one is mounted.
 */
export function GLTFProductModel({ url, product, config }: GLTFProductModelProps) {
  const { scene } = useGLTF(url);

  const material = resolveMaterial(product, config, "material");
  const bodyColor = resolveColor(product, config, "color");
  const hardware = resolveHardware(product, config, "hardware");
  const strapColor = product.customization.some((a) => a.id === "strapColor")
    ? resolveColor(product, config, "strapColor")
    : bodyColor;

  const bodyMaterial = useMemo(
    () => createLeatherMaterial(material.surface, bodyColor.hex),
    [material, bodyColor]
  );
  const strapMaterial = useMemo(
    () => createLeatherMaterial(material.surface, strapColor.hex),
    [material, strapColor]
  );
  const hardwareMaterial = useMemo(() => createHardwareMaterial(hardware), [hardware]);

  useEffect(() => {
    scene.traverse((child) => {
      if (!(child instanceof THREE.Mesh)) return;
      const name = child.name.toLowerCase();
      child.castShadow = true;
      child.receiveShadow = true;

      if (name.includes("strap")) {
        child.material = strapMaterial;
      } else if (name.includes("hardware") || name.includes("zipper") || name.includes("buckle")) {
        child.material = hardwareMaterial;
      } else if (name.includes("body") || name.includes("handle")) {
        child.material = bodyMaterial;
      }
    });
  }, [scene, bodyMaterial, strapMaterial, hardwareMaterial]);

  return (
    <group position={[0, PRODUCT_GROUND_Y, 0]}>
      <primitive object={scene} />
      {config.monogram && product.monogram && config.monogram.enabled && (
        <Monogram
          enabled={config.monogram.enabled}
          text={config.monogram.text}
          fontFile={
            product.monogram.fonts.find((f) => f.id === config.monogram!.font)?.fontFile ??
            product.monogram.fonts[0].fontFile
          }
          colorHex={
            product.monogram.colors.find((c) => c.id === config.monogram!.color)?.hex ??
            product.monogram.colors[0].hex
          }
          position={[0, 0.5, 0.3]}
        />
      )}
    </group>
  );
}
