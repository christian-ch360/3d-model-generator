// Types for the image -> 3D generation pipeline. Still no database, no
// auth, no queue: a "job" is a directory under generated-products/<slug>/
// on the local filesystem, and generation runs synchronously within the
// POST request (see app/api/products/generate/route.ts for why that's an
// intentional, documented choice rather than an oversight).

export type GenerationStage =
  | "uploaded"
  | "probed"
  | "admitted"
  | "rejected"
  | "matched-existing-artifact"
  // LEGACY AI PIPELINE — DISABLED: "awaiting-agent-authoring" and
  // "authoring-failed" used to describe the old LLM-based spec-authoring
  // step and are gone now that step is gone. An admitted image with no
  // existing artifact currently reports "deterministic-pipeline-pending"
  // until the new multi-view reconstruction pipeline replaces it.
  | "deterministic-pipeline-pending"
  | "generation-failed"
  | "validation-failed"
  | "generated"; // a brand-new model was produced for this upload

export interface GenerationResult {
  slug: string;
  stage: GenerationStage;
  message: string;
  probe?: unknown;
  admission?: unknown;
  /** Present only when a spec+model already existed for this exact image
   * (matched by content hash) -- see generated-products/<slug>/. */
  artifact?: {
    modelPath: string;
    specPath: string;
    manifestPath: string;
  };
  /** Present only for a freshly generated model (stage "generated"):
   * plain ESM JS transpiled server-side from the new model.ts, loaded
   * client-side via a Blob-URL dynamic import (see DynamicModelViewer). */
  generatedModel?: {
    compiledJs: string;
    factoryExportName: string;
    modelPath: string;
    specPath: string;
  };
}
