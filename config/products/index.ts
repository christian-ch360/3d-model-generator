import type { ProductConfig } from "@/types/configurator";
import { signatureTote } from "./signatureTote";
import { statementBackpack } from "./statementBackpack";
import { generatedBackpackRecon } from "./generatedBackpackRecon";

// The TOTE&CARRY product catalog. Adding a new product is authoring a new
// ProductConfig (plus its procedural geometry, registered in
// components/products/ProductModel.tsx) and listing it here — no other
// engine code changes.
export const PRODUCTS: Record<string, ProductConfig> = {
  [statementBackpack.id]: statementBackpack,
  [signatureTote.id]: signatureTote,
  [generatedBackpackRecon.id]: generatedBackpackRecon,
};

export const PRODUCT_LIST: ProductConfig[] = Object.values(PRODUCTS);

export const DEFAULT_PRODUCT_ID = statementBackpack.id;

export function getProductConfig(productId: string): ProductConfig {
  const product = PRODUCTS[productId];
  if (!product) {
    throw new Error(`Unknown product: ${productId}`);
  }
  return product;
}
