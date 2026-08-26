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
  | "awaiting-agent-authoring" // fallback when no LLM key is configured
  | "authoring-failed"
  | "generation-failed"
  | "validation-failed"
  | "generated"; // a brand-new spec + model were authored for this upload

export interface AuthoringAttemptLog {
  attempt: number;
  outcome: "validated" | "invalid";
  validatorOutput: string;
}

export interface GenerationResult {
  slug: string;
  stage: GenerationStage;
  message: string;
  probe?: unknown;
  admission?: unknown;
  /** Present once a spec was authored, whether or not it went on to
   * validate/generate successfully -- lets the UI show real diagnostic
   * detail rather than a bare pass/fail. */
  authoringLog?: AuthoringAttemptLog[];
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
