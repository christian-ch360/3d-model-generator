"use client";

import type { ProceduralProductComponent, ProceduralProductProps } from "./ProductModel.types";
import { SignatureToteModel } from "./signature-tote/SignatureToteModel";
import { StatementBackpackModel } from "./statement-backpack/StatementBackpackModel";
import { GeneratedBackpackReconModel } from "./generated/GeneratedBackpackReconModel";
import { GLTFProductModel } from "./GLTFProductModel";

/**
 * Every product's procedural implementation, keyed by product id. Adding a
 * new product means adding one entry here (and a `config/products/*.ts`
 * file) — nothing else in the engine changes.
 */
const PROCEDURAL_MODELS: Record<string, ProceduralProductComponent> = {
  "signature-tote": SignatureToteModel,
  "statement-backpack": StatementBackpackModel,
  "backpack-recon-test": GeneratedBackpackReconModel,
};

/**
 * The single seam the rest of the app depends on: resolves which 3D
 * implementation to mount for the active product — a procedural model built
 * from primitive geometry, or a real GLTF asset once one exists — without
 * the viewer, panel, or summary ever needing to know which.
 */
export function ProductModel({ product, config }: ProceduralProductProps) {
  if (product.modelType === "gltf" && product.modelPath) {
    return <GLTFProductModel url={product.modelPath} product={product} config={config} />;
  }

  const Impl = PROCEDURAL_MODELS[product.id];
  if (!Impl) {
    throw new Error(`No procedural model registered for product "${product.id}"`);
  }

  return <Impl product={product} config={config} />;
}
