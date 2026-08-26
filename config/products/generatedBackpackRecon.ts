import type { ProductConfig } from "@/types/configurator";
import { createDefaultConfiguration } from "@/lib/configuration";

// The one product produced by the image -> 3D generation pipeline so far
// (see generated-products/backpack-recon-test/). Deliberately has NO
// customization areas: the generated factory only accepts rendering flags
// (wireframe/shadow/quality), not swappable color/material/hardware -- that
// adapter layer is future work, not something to fake here. This entry
// exists purely so "Customize this design" on /generate has somewhere real
// to land inside the existing engine, using the exact same one-entry
// registration pattern every other product already uses.

const base: Omit<ProductConfig, "defaultConfiguration"> = {
  id: "backpack-recon-test",
  name: "Reconstructed Backpack (Preview)",
  tagline: "Blockout-stage reconstruction generated from a reference image -- geometry only, not yet material-customizable.",
  category: "Generated",
  sku: "GEN-BPK-001",
  basePrice: 0,
  dimensions: { width: "—", height: "—", depth: "—" },
  modelType: "procedural",

  // The blockout pass places every component as an unscaled 1x1x1 cube (the
  // spec's `dimensions` are authored metadata for a later structural pass,
  // not yet applied) -- so the assembly's real bounding box is several
  // units across, much bigger than the hand-built products at this same
  // relative scale. Framed wider/further back accordingly.
  viewerCamera: {
    position: [3.6, 2.6, 5.2],
    fov: 36,
    minDistance: 2.5,
    maxDistance: 14,
    target: [0, 0.3, 0],
  },

  customization: [],
};

export const generatedBackpackRecon: ProductConfig = {
  ...base,
  defaultConfiguration: createDefaultConfiguration(base as ProductConfig),
};
