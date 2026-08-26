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

/** Phase 5 output (lib/product-generation/reconstruction/detect_components.py):
 * an unlabeled region of this view's silhouette that a morphological
 * opening couldn't explain as part of the main body -- typically a strap,
 * handle, or other thin protrusion. This is NOT a semantic classification:
 * nothing here says what the region is, only that its geometry is thin
 * enough, relative to the object's own bounding box, to be distinct. */
export interface ComponentCandidate {
  areaFraction: number;
  bboxNormalized: { x: number; y: number; width: number; height: number };
  centroidNormalized: { x: number; y: number };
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
  /** Present once Phase 5 (structural component detection) has run for
   * this (admitted) view. */
  componentCandidates?: ComponentCandidate[];
}

/** Phase 3 output (lib/product-generation/reconstruction/align_views.py):
 * per-view scale correction (to account for photos shot at different
 * distances/zoom) plus the resulting estimated relative object dimensions.
 * See that script's docstring for the exact assumptions this rests on --
 * only *relative* width:height:depth comes out of this, never an absolute
 * physical size. */
export interface ViewAlignment {
  scale: number;
  correctedWidth: number;
  correctedHeight?: number; // present for front/back/left/right
  centerOffset?: { x: number; y: number }; // present for front/back/left/right
  widthDepthRatio?: number; // present for top/bottom only
}

export interface AlignmentResult {
  referenceHeightNormalized: number;
  perView: Partial<Record<ViewSlot, ViewAlignment>>;
  dimensions: {
    widthRaw: number;
    heightRaw: number;
    depthRaw: number;
    width: number;
    height: number;
    depth: number;
    units: "relative";
  };
  /** Relative disagreement between views that were assumed to agree (e.g.
   * front vs back height) -- large values mean the assumption in
   * align_views.py's docstring didn't hold for these particular photos. */
  consistency: Record<string, number>;
  warnings: string[];
}

/** Phase 8: how build_hull_descriptor.py combined an axis's two opposing
 * views (e.g. front+back) into one mask. It tries all four axis-aligned
 * transforms of the secondary view and keeps whichever agrees best (by
 * IoU) with the primary view, rather than assuming a fixed mirroring
 * convention -- see that script's docstring. `fused: false` means only
 * one of the two views was available (no opposing view to fuse with). */
export interface AxisFusionDiagnostic {
  fused: boolean;
  secondaryTransform?: "identity" | "flip-h" | "flip-v" | "flip-both";
  iou?: number;
}

/** Phase 4 output: a real visual-hull mesh, carved by the vendored,
 * unmodified forge/stage3_build/visual_hull.py from a descriptor this
 * pipeline's own build_hull_descriptor.py assembles out of the Phase 2/3
 * results. Each axis's mask fuses both opposing views when both are
 * available (see AxisFusionDiagnostic); the vertices/indices are large
 * and live only in the on-disk `meshPath` record. */
export interface HullMeshSummary {
  triangleCount: number;
  resolution: number;
  occupiedVoxelCount: number;
  totalVoxelCount: number;
  occupiedFraction: number;
  viewAxes: string[];
  unconstrainedAxes: string[];
  limitations: string[];
  /** Path relative to generated-products/ for the full mesh JSON (vertices + indices). */
  meshPath: string;
  fusion?: Record<string, AxisFusionDiagnostic>;
}

/** Phase 6 (part 1) output (lib/product-generation/reconstruction/validate_mesh.py):
 * real topology + self-intersection checks against the carved hull, using
 * the vendored, unmodified geometry_integrity.mesh_edge_counts and
 * self_intersection.analyze_mesh -- not assumed from visual_hull.py's own
 * "this should be a closed 2-manifold" doc comment. */
export interface MeshValidation {
  watertight: boolean;
  boundaryEdges: number;
  nonManifoldEdges: number;
  edgeCount: number;
  vertexCount: number;
  triangleCount: number;
  selfIntersecting: boolean;
  insideVertexCount: number;
  sampledVertexCount: number;
}

/** Phase 6 (part 2) output (lib/product-generation/reconstruction/smooth_mesh.py):
 * plain Laplacian smoothing of the (validated) carved mesh, to soften its
 * voxel-blocky faces. Uniform Laplacian smoothing shrinks a closed mesh
 * inward -- diagonalShrinkFraction reports how much, rather than hiding it. */
export interface MeshSmoothingSummary {
  iterations: number;
  lambda: number;
  diagonalShrinkFraction: number;
  /** Path relative to generated-products/ for the smoothed mesh JSON (vertices + indices). */
  smoothedMeshPath: string;
}

export type MultiViewGenerationStage =
  | "awaiting-views" // fewer than the required views have been provided
  | "views-rejected" // all required views provided, but one or more failed the admission gate
  | "silhouette-extraction-failed" // an admitted view's silhouette extraction crashed unexpectedly
  | "alignment-failed" // view alignment / dimension estimation crashed unexpectedly
  | "hull-carve-failed" // descriptor building or visual-hull carving crashed unexpectedly
  | "component-detection-failed" // structural component candidate detection crashed unexpectedly
  | "mesh-validation-failed" // the validation script itself crashed unexpectedly
  | "mesh-invalid" // validation ran, but the carved mesh is not watertight and/or is self-intersecting -- a real geometry defect, not a script crash
  | "smoothing-failed" // mesh smoothing crashed unexpectedly
  | "mesh-smoothed"; // every required (and any provided optional) view was processed all the way through silhouette extraction, alignment, visual-hull carving, structural component candidate detection, mesh validation, AND smoothing -- Three.js viewer integration isn't built yet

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
  /** Present once Phase 3 has run successfully. */
  alignment?: AlignmentResult;
  /** Present once Phase 4 has run successfully. */
  hull?: HullMeshSummary;
  /** Present once Phase 6 (part 1) has run (whether or not the mesh turned out valid). */
  meshValidation?: MeshValidation;
  /** Present once Phase 6 (part 2) has run successfully -- only reached when meshValidation.watertight && !selfIntersecting. */
  smoothing?: MeshSmoothingSummary;
}
