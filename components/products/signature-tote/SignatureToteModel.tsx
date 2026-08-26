"use client";

import {
  resolveColor,
  resolveHardware,
  resolveMaterial,
  resolveMonogramColor,
  resolveMonogramFont,
  resolveStyle,
} from "@/lib/configuration";
import type { ProceduralProductProps } from "../ProductModel.types";
import { Monogram } from "../shared/Monogram";
import { PRODUCT_GROUND_Y } from "../shared/groundPlane";
import { BagBody } from "./Body";
import { BagHandles } from "./Handles";
import { BagStrap } from "./Strap";
import { BagHardware } from "./Hardware";
import { BagZipper } from "./Zipper";
import { BAG_DEPTH, BAG_HEIGHT } from "./geometry";

/**
 * Assembles the Signature Tote from its independently addressable parts
 * (Body / Handles / Strap / Hardware / Zipper / Monogram), resolving this
 * product's own customization areas — "material", "color", "hardware",
 * "strapStyle", "strapColor" — into the concrete render data each part
 * expects. This file is the only place that knows those area ids.
 */
export function SignatureToteModel({ product, config }: ProceduralProductProps) {
  const material = resolveMaterial(product, config, "material");
  const bodyColor = resolveColor(product, config, "color");
  const hardware = resolveHardware(product, config, "hardware");
  const strapStyle = resolveStyle(product, config, "strapStyle");
  const strapColor = resolveColor(product, config, "strapColor");

  const monogramFont = config.monogram ? resolveMonogramFont(product, config.monogram.font) : null;
  const monogramColor = config.monogram ? resolveMonogramColor(product, config.monogram.color) : null;

  return (
    <group position={[0, PRODUCT_GROUND_Y, 0]}>
      <BagBody colorHex={bodyColor.hex} surface={material.surface} />
      <BagHandles colorHex={bodyColor.hex} surface={material.surface} />
      <BagStrap type={strapStyle.id === "wide" ? "wide" : "classic"} colorHex={strapColor.hex} />
      <BagHardware hardware={hardware} />
      <BagZipper hardware={hardware} bodyColorHex={bodyColor.hex} />
      {config.monogram && monogramFont && monogramColor && (
        <Monogram
          enabled={config.monogram.enabled}
          text={config.monogram.text}
          fontFile={monogramFont.fontFile}
          colorHex={monogramColor.hex}
          position={[0, BAG_HEIGHT * 0.44, BAG_DEPTH / 2 + 0.11]}
        />
      )}
    </group>
  );
}
