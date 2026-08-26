import type { ProductConfiguration } from "@/types/configurator";

/**
 * Deterministic FNV-1a style hash. The same configuration always yields the
 * same design ID, so a design is reproducible without a backend.
 */
function hashString(input: string): number {
  let hash = 0x811c9dc5;
  for (let i = 0; i < input.length; i++) {
    hash ^= input.charCodeAt(i);
    hash = Math.imul(hash, 0x01000193);
  }
  return hash >>> 0;
}

export function generateDesignId(config: ProductConfiguration): string {
  const canonical = JSON.stringify(config, Object.keys(config).sort());
  const hash = hashString(canonical);
  const hex = hash.toString(16).toUpperCase().padStart(8, "0").slice(-6);
  return `BAG-${hex}`;
}
