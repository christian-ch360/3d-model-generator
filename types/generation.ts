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

/** Phase 19: how align_views.py's depth (front-to-back thickness) was
 * derived. The legacy method (mean front/back bbox width vs. mean left/
 * right bbox width) was found, via the Phase 18 full-pipeline audit, to
 * disagree in DIRECTION with both the top/bottom views' own direct
 * footprint ratio and the voxel-occupancy footprint the fused masks
 * actually produce -- a distortion invisible to per-axis silhouette IoU,
 * since that metric normalizes each axis independently of physical bounds.
 * This surfaces the calibration hierarchy's own diagnostics (never a
 * hidden implementation detail) so a low-confidence or fallback result is
 * visible, not silently trusted. See depth_calibration.py's own docstring
 * for the full PRIMARY/SECONDARY/TERTIARY/FALLBACK ordering. */
export interface DepthCalibration {
  topViewWidthDepthRatio: number | null;
  bottomViewWidthDepthRatio: number | null;
  topBottomRatioDisagreement: number | null;
  voxelWidthDepthRatio: number | null;
  legacyWidthDepthRatio: number;
  calibratedWidthDepthRatio: number | null;
  /** The ratio actually used for this generation's physical depth (either
   * the calibrated value or, on fallback, legacyWidthDepthRatio). */
  physicalWidthDepthRatio: number;
  depthCalibrationSource: "top" | "bottom" | "top_bottom" | "voxel" | "legacy";
  depthCalibrationConfidence: number;
  depthCalibrationMode: "auto" | "legacy" | "top" | "top_bottom";
  fallback: boolean;
  fallbackReason: string | null;
  legacyDepthRaw: number;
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
  depthCalibration: DepthCalibration;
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

/** Phase 4 output: a real visual-hull mesh, carved by
 * lib/product-generation/reconstruction/carve_hull.py from a descriptor
 * build_hull_descriptor.py assembles out of the Phase 2/3 results.
 * carve_hull.py reuses the vendored, unmodified forge/stage3_build/
 * visual_hull.py for descriptor validation, per-view sampling, and the
 * boundary-surface mesher itself -- it only adds one step, resolving
 * voxels that touch only diagonally (see its docstring for why that's a
 * real topology defect a real product's irregular silhouette can produce,
 * and why the fix has to happen before meshing rather than after). Each
 * axis's mask fuses both opposing views when both are available (see
 * AxisFusionDiagnostic); the vertices/indices are large and live only in
 * the on-disk `meshPath` record. */
/** Phase 9/10: a component of the reconstructed product -- either a voxel
 * island (shoulder strap/handle, bridged into the main body the same way
 * carve_hull.py bridges a diagonal-only voxel touch) or a Phase 10 surface
 * feature (zipper line/panel seam, applied as a shallow displacement to the
 * already-carved surface). Both kinds are normalized to this one schema so
 * the UI and fidelity scoring don't need to special-case which pipeline
 * stage produced a given component. `sourceViews` is empty for a voxel-
 * bridged component (that evidence is 3D occupancy, not attributable to one
 * photo) and non-empty for a surface feature (which photo(s) it came from). */
export interface StructuralComponent {
  label: "leftStrap" | "rightStrap" | "handle" | "unclassified-protrusion" | "zipper" | "seam" | "panel-boundary";
  type: string;
  voxelCount?: number;
  estimatedDimensions: { width: number; height: number; depth: number };
  attachmentPoints: number[][];
  /** 0-1. For a voxel-bridged component: derived from how small the gap to
   * the main body was. For a surface feature: the detector's own confidence. */
  confidence: number;
  sourceViews: string[];
  geometricRepresentation: "voxel-bridge" | "surface-displacement" | "appearance-only" | "unresolved";
  bridged: boolean | null;
  gapVoxels?: number | null;
  bridgeVoxelsAdded?: number;
  reason?: string | null;
}

export interface HullMeshSummary {
  triangleCount: number;
  resolution: number;
  occupiedVoxelCount: number;
  totalVoxelCount: number;
  occupiedFraction: number;
  viewAxes: string[];
  unconstrainedAxes: string[];
  limitations: string[];
  /** How many diagonally-touching voxel pairs carve_hull.py bridged to
   * prevent a non-manifold mesh. 0 is the common case; the module
   * docstring explains why this can be non-zero for an irregular real
   * silhouette. */
  diagonalAmbiguitiesResolved: number;
  /** Path relative to generated-products/ for the full mesh JSON (vertices + indices). */
  meshPath: string;
  /** Phase 16 A/B flag actually used for this carve -- "phase15_symmetric"
   * (the default, unchanged Phase 15 behavior) or "phase16_confidence_gated"
   * (the experimental branch). */
  assemblyMode?: string;
  /** Phase 18 A/B flag -- default "continuous" reproduces Phase 14-17's
   * own attachment cross-section exactly; the other three values are
   * experimental variants the real-fixture experiment found do not
   * improve attachmentGeometry, so "continuous" remains selected. */
  attachmentTopology?: string;
  fusion?: Record<string, AxisFusionDiagnostic>;
  /** Phase 9/10: structural components (straps/handle) and surface features
   * (zipper/seams), unified -- see StructuralComponent. */
  components: StructuralComponent[];
  /** Phase 10: surface features actually applied as a mesh displacement
   * (a subset of `components` where geometricRepresentation is
   * "surface-displacement"), with the displacement stats for that mesh. */
  surfaceFeaturesApplied: {
    type: string;
    classification: string | null;
    confidence: number;
    sourceViews: string[];
    verticesDisplaced: number;
    maxDisplacement: number;
    maxDisplacementBound: number;
  }[];
}

/** Phase 9/10 (lib/product-generation/reconstruction/reconstruction_fidelity.py):
 * a SEPARATE score from mesh validity -- validity says the geometry is
 * well-formed; this says whether it looks like the photographed product.
 * Every sub-score is a real, measurable comparison this pipeline already
 * has the data for (see that script's own docstring for the exact
 * definitions); none of them is an assumed or invented number. A low
 * compositeScore does NOT mean the mesh is invalid, and a high one never
 * substitutes for the meshValidation gate.
 *
 * Phase 10 reweighted this: silhouette/proportion are near-tautological
 * (the hull is carved FROM the same silhouettes they're compared against),
 * so weight shifted onto componentRecovery and surfaceFeatureRecovery --
 * the two terms that actually distinguish a specific product from a
 * generic blob of the same proportions. depthShape is folded into
 * proportionFidelity as a sub-detail rather than a separate top-level score. */
export interface ReconstructionFidelity {
  weights: { silhouette: number; proportion: number; componentRecovery: number; surfaceFeatureRecovery: number; consistency: number };
  silhouetteFidelity: {
    perView: Record<string, { axis: string; iou: number; matchedTransform: string }>;
    meanIoU: number;
    viewsCompared: string[];
  };
  proportionFidelity: {
    meshDimsNormalized: { width: number; height: number; depth: number };
    expectedDimsNormalized: { width: number; height: number; depth: number };
    globalScore: number;
    heightBands: { band: [number, number]; widthDepthRatio: number }[];
    taperVariation: number;
    depthShape: {
      bands?: { band: [number, number]; meshDepthFraction: number; photoDepthFraction: number }[];
      score: number | null;
      reason?: string;
    };
    score: number;
  };
  componentRecovery: {
    expected: string[];
    bridged: string[];
    confidenceByComponent: Record<string, number>;
    unresolved: { label?: string; reason?: string }[];
    missingEntirely: string[];
    score: number;
  };
  surfaceFeatureRecovery: {
    expected: string[];
    appliedAsGeometry: string[];
    detectedButNotApplied: string[];
    missingEntirely: string[];
    score: number;
  };
  multiViewConsistency: {
    frontBackHeightDelta: number;
    leftRightHeightDelta: number;
    topRatioVsDerivedRatioDelta: number;
    bottomRatioVsDerivedRatioDelta: number;
    score: number;
  };
  /** Phase 11: reported independently -- NOT part of the composite and
   * never used to adjust `weights` -- since the user was explicit that
   * component-level results matter more than the composite number, and
   * that weights must not be tuned to produce a better score. */
  handleRecovery: {
    detected: boolean;
    reconstructed: boolean;
    confidence: number;
    sourceViews?: string[];
    estimatedDimensions?: { width: number; height: number; depth: number };
    attachmentPoints?: number[][];
    score: number;
    reason?: string | null;
  };
  strapRecovery: {
    leftStrap: { bridged: boolean; confidence: number };
    rightStrap: { bridged: boolean; confidence: number };
    score: number;
  };
  frontStructureRecovery: {
    expected: string[];
    recovered: string[];
    confidenceByFeature: Record<string, number>;
    score: number;
  };
  /** Phase 13: also reported independently, NOT part of the composite --
   * these ask "does the BUILT shape match what was measured", a different
   * question from "was it detected with enough cross-view confidence"
   * (handleRecovery/strapRecovery) or "does the projected silhouette
   * match" (silhouetteFidelity). A low score here can be legitimate (a
   * height clamped by real voxel-grid headroom, for example) rather than
   * a defect -- see the `reason` fields for why. */
  handleShapeFidelity: {
    measuredHeightVoxels?: number;
    builtHeightVoxels?: number;
    relativeError?: number;
    score: number | null;
    reason?: string;
  };
  handleNegativeSpaceFidelity: {
    perView?: Record<string, { backgroundPixels: number; wronglyFilledPixels: number; score: number }>;
    score: number | null;
    reason?: string;
  };
  strapShapeFidelity: {
    perSide?: Record<string, { expectedExtraVoxels?: number; builtExtraVoxels?: number; score: number; note?: string }>;
    score: number | null;
    reason?: string;
  };
  topStructureFidelity: {
    topRegionErrorByView?: Record<string, number>;
    score: number | null;
    reason?: string;
  };
  /** Phase 14: evaluates the COMPLETE strap/handle/attachment system as
   * one thing (not just the handle alone) -- a model can detect the
   * right components while still building their combined geometry wrong,
   * which is exactly what a low handleShapeFidelity alongside a high
   * handleRecovery confidence means. Not part of the composite. */
  handleAssemblyFidelity: {
    perLobe?: Record<string, { measuredHeightVoxels: number; builtHeightVoxels: number; ratio: number }>;
    shapeRealization?: number;
    negativeSpaceScore?: number | null;
    score: number | null;
    reason?: string;
  };
  /** Phase 15: does the built height match what's REALISTICALLY
   * achievable (measured evidence capped by the real available headroom),
   * as opposed to handleAssemblyFidelity's comparison against the
   * uncapped ideal. A low handleAssemblyFidelity alongside a high score
   * here means the build correctly used everything the evidence AND the
   * real geometry allow -- the shortfall is a genuine physical
   * constraint, not a build defect. */
  evidenceWeightedAssemblyFidelity: {
    perLobe?: Record<string, { achievableHeightVoxels: number; builtHeightVoxels: number; ratio: number }>;
    score: number | null;
    reason?: string;
  };
  /** Phase 15: whether increasing voxel resolution actually buys more
   * real headroom for the top structure (from an external controlled
   * resolution sweep passed into compute_fidelity, not computed from a
   * single mesh) -- near zero means resolution is not the bottleneck. */
  topResolutionGain: {
    resolutions?: number[];
    headroomFractionByResolution?: Record<string, number>;
    relativeGain?: number;
    score: number | null;
    reason?: string;
  };
  /** Phase 17: decomposes WHERE handleShapeFidelity's own error comes
   * from -- outer contour width, thickness/height, negative-space
   * boundary, or attachment geometry -- so a low score can be traced to
   * its real source rather than treated as one opaque number. */
  handleContourBreakdown: {
    components: {
      outerContourWidth: number | null;
      thicknessHeight: number | null;
      negativeSpaceWidth: number | null;
      negativeSpaceHeight: number | null;
      attachmentGeometry: number | null;
    };
    dominantErrorSource: string | null;
    reason?: string | null;
  };
  /** 0-100. Composite of the five WEIGHTED sub-scores above (silhouette/
   * proportion/componentRecovery/surfaceFeatureRecovery/consistency) --
   * handle/strap/frontStructure recovery and the Phase 13/14/15 fidelity
   * metrics above are diagnostic only. */
  compositeScore: number;
}

/** Phase 6 (part 0) output (lib/product-generation/reconstruction/repair_mesh.py):
 * ordinary mesh hygiene (weld, drop degenerate/duplicate faces, fix
 * winding) run on the raw carve before validation. Does NOT repair non-
 * manifold edges -- see that script's docstring for why a post-mesh
 * repair can't, and why that fix lives in carve_hull.py instead.
 * `nonManifoldEdgesObserved` is an observability check: it should always
 * be 0 by the time a mesh reaches this stage, and non-zero here means the
 * upstream fix has a gap that Phase 6 validation will go on to report. */
export interface MeshRepairSummary {
  degenerateTrianglesRemoved: number;
  duplicateFacesRemoved: number;
  nonManifoldEdgesObserved: number;
  windingFlips: number;
  triangleCountBefore: number;
  triangleCountAfter: number;
  vertexCountBefore: number;
  vertexCountAfter: number;
  /** Path relative to generated-products/ for the repaired mesh JSON (vertices + indices). */
  repairedMeshPath: string;
}

/** Phase 6 (part 1) output (lib/product-generation/reconstruction/validate_mesh.py):
 * real topology + self-intersection checks against the repaired hull,
 * using the vendored, unmodified geometry_integrity.mesh_edge_counts and
 * self_intersection.analyze_mesh -- not assumed from visual_hull.py's own
 * "this should be a closed 2-manifold" doc comment.
 *
 * `selfIntersecting` is decided by real triangle-triangle crossing
 * (diagnose_self_intersection.py), not by the ray-parity heuristic below --
 * the heuristic has a proven blind spot at concave/reflex voxel edges
 * (every notch/pocket/strap junction produces one) that no epsilon value
 * fixes. See validate_mesh.py's module docstring for the traced example. */
export interface MeshValidation {
  watertight: boolean;
  boundaryEdges: number;
  nonManifoldEdges: number;
  edgeCount: number;
  vertexCount: number;
  triangleCount: number;
  /** Authoritative verdict: true only if real triangle-triangle crossings were found. */
  selfIntersecting: boolean;
  /** Number of real intersecting triangle pairs found (the authoritative check). */
  intersectingPairCount: number;
  /** The ray-parity heuristic's own (less reliable) verdict -- diagnostic only, never gates pass/fail. */
  heuristicSelfIntersecting: boolean;
  insideVertexCount: number;
  sampledVertexCount: number;
  /** How far the self-intersection check steps off the surface before
   * testing inside/outside -- scaled to the carve's own voxel size when
   * known, not the vendored default (a fraction of the whole mesh's
   * diagonal, too coarse for a voxel-carved mesh's concave junctions).
   * See validate_mesh.py's docstring. */
  intersectionEpsilon: number | null;
  intersectionError: string | null;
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
  | "insufficient-trustworthy-evidence" // Phase 28: enough views were provided and admitted, but the required-axis opposing-pair evidence (fusion[axis].iou) disagrees too much with itself, or align_views.py's own top/bottom-vs-voxel sanity check rejected the calibrated ratio -- proceeding would produce a mesh that is topologically VALID (watertight, non-self-intersecting) but measurably, materially wrong in scale/proportion. Caught here, before carve_hull.py ever runs, rather than silently shipped as a "successful" model.
  | "hull-carve-failed" // descriptor building or visual-hull carving crashed unexpectedly
  | "component-detection-failed" // structural component candidate detection crashed unexpectedly
  | "mesh-repair-failed" // the mesh-hygiene script itself crashed unexpectedly
  | "mesh-validation-failed" // the validation script itself crashed unexpectedly
  | "mesh-invalid" // validation ran, but the carved mesh is not watertight and/or is self-intersecting -- a real geometry defect, not a script crash
  | "smoothing-failed" // mesh smoothing crashed unexpectedly
  | "mesh-smoothed"; // every required (and any provided optional) view was processed all the way through silhouette extraction, alignment, visual-hull carving, structural component candidate detection, mesh repair, mesh validation, AND smoothing -- Three.js viewer integration isn't built yet

/** Phase 22B (lib/product-generation/reconstruction/classify_views.py):
 * present only on the zero-configuration upload path (unlabeled photos
 * under a single "photos" field) -- reports how the backend assigned each
 * uploaded photo to a canonical front/back/left/right/top/bottom slot,
 * without the user ever choosing. This is internal/diagnostic
 * information: the production UI does not need to display it (and
 * should not describe it in implementation terms), but it is not hidden
 * from the response either, so a debug view or future UI can inspect
 * exactly what the backend decided and why. `slots` maps a canonical
 * slot name to the INDEX of the uploaded photo (in the order the user
 * selected them) that was assigned to it. */
/** Phase 23: the evidence behind the top/bottom and front/back-vs-left/
 * right-pairing decisions -- purely diagnostic, surfaced only in
 * /debug/reconstruction, never rendered on the production /generate page.
 * See classify_views.py's own docstring for what each signal is (directly
 * measured, derived, or a disclosed arbitrary convention) and its
 * category. */
export interface OrientationDiagnostics {
  standingPairing: {
    method: string | null;
    partitions: { pairs: [number, number][]; iou: [number, number]; total: number }[];
    chosenPartition: { pairs: [number, number][]; iou: [number, number]; total: number } | null;
    marginOverNextBest?: number;
    ambiguous: boolean;
    /** Phase 23: which of the two identified opposing pairs is called
     * "front/back" vs "left/right" -- cross-checked against the top
     * view's own measured ratio when available (see classify_views.py's
     * _choose_axis_labels), otherwise a disclosed upload-order fallback. */
    axisLabeling?: {
      method: string | null;
      topViewRatio?: number;
      hypotheses: { frontBackPair: number[]; voxelRatio: number; disagreementVsTop: number }[];
      chosenHypothesis: { frontBackPair: number[]; voxelRatio: number; disagreementVsTop: number } | null;
    };
  };
  topBottom: {
    method: string | null;
    supportingCues: string[];
    ambiguous: boolean;
  };
}

/** Phase 30: one uploaded photo's own measurements, recorded regardless of
 * whether it ended up used -- built so a "customer says N valid-looking
 * photos were rejected" report can be answered with the exact per-photo
 * evidence (bucket, measurement, why discarded) instead of re-deriving it
 * from scratch each time. Purely diagnostic -- never rendered on
 * /generate, never fed back into any classification decision. */
export interface PhotoDiagnosticEntry {
  photoIndex: number;
  filename: string;
  mimeType: string;
  byteSize: number;
  decoded: boolean;
  silhouetteFailureReason?: string | null;
  bbox?: { x: number; y: number; width: number; height: number } | null;
  bboxNormalized?: { x: number; y: number; width: number; height: number } | null;
  aspectRatio?: number | null;
  foregroundCoverage?: number | null;
  centroidNormalized?: { x: number; y: number } | null;
  sourceWidth?: number | null;
  sourceHeight?: number | null;
  silhouetteWarnings?: string[];
  orientationAngleFromVertical?: number | null;
  elongation?: number | null;
  strapCount?: number | null;
  handlePresent?: boolean | null;
  protrusionScore?: number | null;
  duplicateSignatureHash?: number | null;
  bucket?: "standing" | "flat" | null;
  retained?: boolean | null;
  discarded?: boolean | null;
  discardReason?: string | null;
  assignedSlot?: ViewSlot | null;
}

export interface ViewClassificationResult {
  slots: Partial<Record<ViewSlot, number>>;
  unassignedPhotoIndexes: number[];
  /** Phase 26: indexes (in upload order) of photos that failed the
   * classification pre-pass entirely (extract_silhouette.py could not
   * process the file -- unreadable, corrupt, or no usable foreground) --
   * distinct from `unassignedPhotoIndexes` (photos that WERE classified
   * but weren't needed). A non-empty list here is why route.ts shows an
   * "some photos couldn't be processed" message instead of "add more
   * photos" when standingCount ends up below 4 for this reason. */
  failedPhotoIndexes: number[];
  standingCount: number;
  flatCount: number;
  sufficientForReconstruction: boolean;
  warnings: string[];
  /** Present only on the zero-configuration path -- see OrientationDiagnostics. */
  orientationDiagnostics?: OrientationDiagnostics;
  /** Phase 30: per-photo diagnostic trace, in upload order -- see
   * PhotoDiagnosticEntry. Present only on the zero-configuration path. */
  perPhotoDiagnostics?: PhotoDiagnosticEntry[];
}

export interface MultiViewGenerationResult {
  /** Stable id derived from the content of every provided view, in a fixed
   * slot order -- empty string when the request never got past the
   * missing-required-views check (no job directory was created). */
  generationId: string;
  /** Phase 30: temporary per-request diagnostic identifier ("ZR-XXXXXXXX"),
   * present only on the zero-configuration upload path -- correlates this
   * response with the matching server-stdout trace line
   * ("[generate] ZR-XXXXXXXX ..."). Diagnostic infrastructure only: never
   * rendered on /generate, and safe to remove once this investigation's
   * follow-up work is done. */
  diagnosticId?: string;
  stage: MultiViewGenerationStage;
  message: string;
  viewsProvided: ViewSlot[];
  viewsRequired: ViewSlot[];
  views: Partial<Record<ViewSlot, ViewValidation>>;
  /** Present only on the zero-configuration (unlabeled multi-photo) upload path. */
  viewClassification?: ViewClassificationResult;
  /** Present once Phase 3 has run successfully. */
  alignment?: AlignmentResult;
  /** Present once Phase 4 has run successfully. */
  hull?: HullMeshSummary;
  /** Present once Phase 6 (part 0) has run successfully. */
  meshRepair?: MeshRepairSummary;
  /** Present once Phase 6 (part 1) has run (whether or not the mesh turned out valid). */
  meshValidation?: MeshValidation;
  /** Present once Phase 6 (part 2) has run successfully -- only reached when meshValidation.watertight && !selfIntersecting. */
  smoothing?: MeshSmoothingSummary;
  /** Present once Phase 9's fidelity scoring has run successfully alongside smoothing. Never gates stage/success -- absence just means the score is unavailable, not that the mesh failed. */
  reconstructionFidelity?: ReconstructionFidelity;
  /** Phase 12 (lib/product-generation/reconstruction/diagnose_reconstruction.py):
   * per-view silhouette IoU, excess/missing-geometry fractions, and a
   * regional (top/upper/middle/lower/left/right/centerline) error
   * breakdown -- WHERE the reconstruction differs, not just whether it
   * does. `cameraUncertain` views (left/right/top/bottom -- not true
   * orthographic photos, see that module's docstring) are excluded from
   * the ranked `topPriority` list so camera framing isn't mistaken for
   * geometry error. Never gates stage/success. */
  reconstructionDiagnostic?: {
    perView: Record<
      string,
      {
        silhouetteIoU: number;
        excessGeometryFraction: number;
        missingGeometryFraction: number;
        regionalError: Record<string, number>;
        cameraUncertain: boolean;
        note: string;
      }
    >;
    meanIoU: number;
    handleRecovery: ReconstructionFidelity["handleRecovery"];
    strapRecovery: ReconstructionFidelity["strapRecovery"];
    frontStructureRecovery: ReconstructionFidelity["frontStructureRecovery"];
    componentRecovery: ReconstructionFidelity["componentRecovery"];
    compositeScore: number;
    topPriority: string[];
  };
  /** Phase 12 (Task 11): path (relative to generated-products/) to the
   * six-view reference/generated/difference comparison PNG, when
   * build_comparison_artifact.py succeeded. */
  comparisonArtifactPath?: string;
}
