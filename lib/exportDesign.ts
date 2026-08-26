import { generateDesignId } from "./designId";
import type { ProductConfig, ProductConfiguration } from "@/types/configurator";

export interface ShareableDesign {
  designId: string;
  product: string;
  configuration: ProductConfiguration;
  /** Simulated shareable URL — no backend exists yet, this is the shape a
   * future route (e.g. /d/[designId]) would resolve. */
  simulatedShareUrl: string;
}

export function buildShareableDesign(product: ProductConfig, config: ProductConfiguration): ShareableDesign {
  const designId = generateDesignId(config);
  return {
    designId,
    product: product.name,
    configuration: config,
    simulatedShareUrl: `https://toteandcarry.example/d/${designId}`,
  };
}

export function buildShareableJson(product: ProductConfig, config: ProductConfiguration): string {
  return JSON.stringify(buildShareableDesign(product, config), null, 2);
}
