"use client";

import { resolveColor, resolveHardware, resolveMaterial } from "@/lib/configuration";
import type { ProceduralProductProps } from "../ProductModel.types";
import { PRODUCT_GROUND_Y } from "../shared/groundPlane";
import { BackpackBody } from "./Body";
import { BackpackHandle } from "./Handle";
import { BackpackFrontPocket } from "./FrontPocket";
import { BackpackStraps } from "./Straps";
import { BackpackHardware } from "./Hardware";
import { BackpackFeet } from "./Feet";

/**
 * Assembles the Statement Backpack from its parts, resolving this
 * product's own customization areas — "bodyMaterial", "flapMaterial",
 * "color", "strapColor", "hardware" — into the concrete render data each
 * part expects. This file is the only place that knows those area ids.
 */
export function StatementBackpackModel({ product, config }: ProceduralProductProps) {
  const bodyMaterial = resolveMaterial(product, config, "bodyMaterial");
  const flapMaterial = resolveMaterial(product, config, "flapMaterial");
  const bodyColor = resolveColor(product, config, "color");
  const strapColor = resolveColor(product, config, "strapColor");
  const hardware = resolveHardware(product, config, "hardware");

  return (
    <group position={[0, PRODUCT_GROUND_Y, 0]}>
      <BackpackBody colorHex={bodyColor.hex} bodySurface={bodyMaterial.surface} flapSurface={flapMaterial.surface} />
      <BackpackHandle colorHex={bodyColor.hex} flapSurface={flapMaterial.surface} />
      <BackpackStraps colorHex={strapColor.hex} hardware={hardware} flapSurface={flapMaterial.surface} />
      <BackpackFrontPocket hardware={hardware} bodyColorHex={bodyColor.hex} />
      <BackpackHardware hardware={hardware} colorHex={bodyColor.hex} />
      <BackpackFeet hardware={hardware} />
    </group>
  );
}
