// Types for the image -> 3D generation pipeline. Still no database, no
// auth, no queue: a "job" is a directory under generated-products/<id>/ on
// the local filesystem, and generation runs synchronously within the POST
// request (see app/api/products/generate/route.ts for why that's an
// intentional, documented choice rather than an oversight).
//
// Reconstruction is deterministic multi-view computer vision, not an LLM:
// a job takes 4-6 named-view reference photos (front/back/left/right
// required, top/bottom optional) rather than one arbitrary image. See
// lib/product-generation/specAuthoring.ts and mergeSpecFragment.ts for the
// disabled legacy single-image, LLM-based approach this replaced.

export type ViewSlot = "front" | "back" | "left" | "right" | "top" | "bottom";

export const REQUIRED_VIEW_SLOTS: ViewSlot[] = ["front", "back", "left", "right"];
export const OPTIONAL_VIEW_SLOTS: ViewSlot[] = ["top", "bottom"];
export const ALL_VIEW_SLOTS: ViewSlot[] = [...REQUIRED_VIEW_SLOTS, ...OPTIONAL_VIEW_SLOTS];

/** Phase 2 output (lib/product-generation/reconstruction/extract_silhouette.py):
 * a real foreground-mask extraction for this specific view, not a
 * placeholder. The mask grid itself (used by later alignment/hull-carving
 * phases) is large and lives only in the on-disk record at `recordPath` --
 * this is just the summary worth showing in a UI. */
export interface ViewSilhouette {
  foregroundCoverage: number;
  bbox: { x: number; y: number; width: number; height: number };
  bboxNormalized: { x: number; y: number; width: number; height: number };
  centroidNormalized: { x: number; y: number };
  aspectRatio: number;
  /** Path relative to generated-products/ for a black/white PNG visualizing
   * the mask -- fetchable via /api/products/generate/preview/<previewPath>. */
  previewPath: string;
  /** Path relative to generated-products/ for the full JSON record, including the mask grid. */
  recordPath: string;
}

/** The deterministic per-view verdict from probe_image.py +
 * check_reference_admission.py -- never fabricated, always the real
 * script output for that specific uploaded view. */
export interface ViewValidation {
  slot: ViewSlot;
  admitted: boolean;
  reasons: string[];
  probe?: unknown;
  /** Present once Phase 2 (silhouette extraction) has run for this
   * (admitted) view. */
  silhouette?: ViewSilhouette;
}

export type MultiViewGenerationStage =
  | "awaiting-views" // fewer than the required views have been provided
  | "views-rejected" // all required views provided, but one or more failed the admission gate
  | "silhouette-extraction-failed" // an admitted view's silhouette extraction crashed unexpectedly
  | "silhouettes-extracted"; // every required (and any provided optional) view passed admission AND had its silhouette extracted -- reconstruction phases beyond this aren't built yet

export interface MultiViewGenerationResult {
  /** Stable id derived from the content of every provided view, in a fixed
   * slot order -- empty string when the request never got past the
   * missing-required-views check (no job directory was created). */
  generationId: string;
  stage: MultiViewGenerationStage;
  message: string;
  viewsProvided: ViewSlot[];
  viewsRequired: ViewSlot[];
  views: Partial<Record<ViewSlot, ViewValidation>>;
}
