import type { ComponentType } from "react";
import type { ProductConfig, ProductConfiguration } from "@/types/configurator";

/**
 * The one contract every procedural product implementation shares. A
 * product's own geometry is free to depend on its own area ids (it has to,
 * to know what to build) — it resolves them itself via `lib/configuration`
 * helpers. Nothing outside a product's own folder should need to know its
 * area ids.
 */
export interface ProceduralProductProps {
  product: ProductConfig;
  config: ProductConfiguration;
}

export type ProceduralProductComponent = ComponentType<ProceduralProductProps>;
