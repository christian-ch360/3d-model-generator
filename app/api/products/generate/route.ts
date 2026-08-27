import { createHash, randomUUID } from "node:crypto";
import { spawnSync } from "node:child_process";
import { existsSync } from "node:fs";
import { mkdir, writeFile, rm } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { NextRequest, NextResponse } from "next/server";
import type {
  AlignmentResult,
  AxisFusionDiagnostic,
  ComponentCandidate,
  HullMeshSummary,
  MeshRepairSummary,
  MeshSmoothingSummary,
  MeshValidation,
  MultiViewGenerationResult,
  OrientationDiagnostics,
  PhotoDiagnosticEntry,
  ReconstructionFidelity,
  ViewClassificationResult,
  ViewSilhouette,
  ViewSlot,
  ViewValidation,
} from "@/types/generation";
import { ALL_VIEW_SLOTS, REQUIRED_VIEW_SLOTS } from "@/types/generation";

// Dev-only proof-of-concept route. No database, no auth, no queue: a "job"
// is a directory under generated-products/<generationId>/ on the local
// filesystem, and this whole request (the Python subprocess calls) runs
// synchronously inside one POST handler.
//
// LEGACY AI PIPELINE — DISABLED: this route used to accept one arbitrary
// image and hand it to an LLM (lib/product-generation/specAuthoring.ts,
// now legacy) to author an ObjectSculptSpec. Production reconstruction no
// longer calls an LLM at all. This is Phase 1 (multi-view ingestion +
// validation) through Phase 6 (mesh validation + smoothing) of its
// deterministic replacement: it accepts 4-6 named-view images (front/back/
// left/right required, top/bottom optional), runs each through the same
// vendored deterministic probe/admission scripts as before (per-view, not
// once), extracts a real foreground-mask silhouette for every admitted
// view (lib/product-generation/reconstruction/extract_silhouette.py),
// combines those into estimated relative object dimensions
// (lib/product-generation/reconstruction/align_views.py), fuses each pair
// of opposing views (front+back, left+right, top+bottom) into a tighter
// per-axis mask and carves a real visual-hull mesh from the result
// (lib/product-generation/reconstruction/build_hull_descriptor.py feeding
// carve_hull.py, which reuses the vendored, unmodified forge/stage3_build/
// visual_hull.py for descriptor validation/sampling/meshing but adds a
// fix for diagonally-touching voxels -- see that script's docstring),
// flags unlabeled structural protrusions per view via morphological
// opening (lib/product-generation/reconstruction/detect_components.py),
// runs ordinary mesh hygiene (lib/product-generation/reconstruction/
// repair_mesh.py), then validates the repaired mesh's topology and self-
// intersection (lib/product-generation/reconstruction/validate_mesh.py,
// wrapping the vendored geometry_integrity/self_intersection modules) and
// smooths it (lib/product-generation/reconstruction/smooth_mesh.py). The resulting
// mesh is real, on-disk vertex/index data -- app/generate/page.tsx's
// HullMeshViewer loads it directly into a THREE.BufferGeometry, no
// codegen/eval step needed (contrast the legacy pipeline's
// DynamicModelViewer, built for arbitrary LLM-authored TypeScript this
// route no longer produces). It is not yet wired into the real product
// configurator (config/products/*, ProductModel.tsx) -- that integration
// is still open.

export const runtime = "nodejs";

const PROJECT_ROOT = path.resolve(process.cwd());
const VENDOR_ROOT = path.join(PROJECT_ROOT, "lib/product-generation/img2threejs-vendor");
const RECON_ROOT = path.join(PROJECT_ROOT, "lib/product-generation/reconstruction");
const GENERATED_ROOT = path.join(PROJECT_ROOT, "generated-products");

// Node's spawnSync default maxBuffer is 1MB -- fine for the small JSON
// probe/admission/silhouette records, but a carved mesh's vertex/index
// arrays (printed to stdout via --json, not just written to --out) can
// exceed that easily, and spawnSync's response to an overflowing buffer is
// to kill the child and return a non-zero status with no explanation --
// not a Python-side failure at all. 64MB is comfortably above anything
// this pipeline's resolution/triangle caps can produce.
const MAX_PYTHON_BUFFER_BYTES = 64 * 1024 * 1024;

function runPython(baseDir: string, scriptRelPath: string, args: string[]) {
  const result = spawnSync("python3", [path.join(baseDir, scriptRelPath), ...args], {
    encoding: "utf-8",
    maxBuffer: MAX_PYTHON_BUFFER_BYTES,
  });
  return { stdout: result.stdout, stderr: result.stderr, status: result.status };
}

function extFor(file: File): string {
  const name = file.name.toLowerCase();
  if (name.endsWith(".png")) return ".png";
  if (name.endsWith(".webp")) return ".webp";
  return ".jpg";
}

/** check_reference_admission.py's pHash is a full 64-bit int emitted as a
 * JSON number -- JSON.parse would silently round it to the nearest float64,
 * which is precise enough to display but not to feed back as a duplicate-
 * detection key. Pulled out of the raw stdout as a decimal string instead,
 * so it survives the round trip through Python's arbitrary-precision int()
 * on the next view's --against argument uncorrupted. */
function extractPHashDigits(rawStdout: string): string | null {
  const match = rawStdout.match(/"pHash":\s*(-?\d+)/);
  return match ? match[1] : null;
}

const EMPTY_CLASSIFICATION: ViewClassificationResult = {
  slots: {},
  unassignedPhotoIndexes: [],
  failedPhotoIndexes: [],
  standingCount: 0,
  flatCount: 0,
  sufficientForReconstruction: false,
  warnings: [],
  perPhotoDiagnostics: [],
};

/** Phase 30: a short, request-scoped diagnostic identifier for the zero-
 * config path -- correlates the server-stdout trace for one request with
 * the (never customer-rendered) `diagnosticId` field in that same
 * request's JSON response, so a "customer says N valid photos were
 * rejected" report can be tied back to its exact server-side trace
 * without needing to reproduce it live. Temporary investigative
 * infrastructure (Phase 30), not a permanent product feature. */
function makeDiagnosticId(): string {
  return `ZR-${randomUUID().replace(/-/g, "").slice(0, 8).toUpperCase()}`;
}

/** Phase 22B: the zero-configuration upload path. The user supplies photos
 * with no per-view labeling at all; this classifies each one into the
 * canonical front/back/left/right/top/bottom slots the REST of the
 * pipeline still requires internally, unchanged from before this phase
 * (align_views.py, build_hull_descriptor.py, carve_hull.py are all still
 * slot-keyed -- only who assigns the slot label changed, not the geometry
 * pipeline). See classify_views.py's own docstring for the exact
 * heuristic and its disclosed limitation (front-vs-back and left-vs-right
 * are assigned by upload order, not by any content signal).
 *
 * This runs extract_silhouette.py once per photo in a throwaway scratch
 * directory purely to obtain each photo's bboxNormalized for
 * classification -- admission/duplicate-detection and the FINAL silhouette
 * record are still produced by the existing, unmodified per-slot loop
 * below, once each photo's canonical slot is known. This trades a small
 * amount of duplicate work for leaving that existing loop completely
 * untouched. */
async function classifyUploadedPhotos(
  photos: File[],
  diagnosticId: string
): Promise<{ slots: Partial<Record<ViewSlot, number>>; diagnostics: ViewClassificationResult }> {
  const scratchDir = path.join(os.tmpdir(), `product-customizer-classify-${randomUUID()}`);
  await mkdir(scratchDir, { recursive: true });
  try {
    const silhouettePaths: string[] = [];
    const originalIndexBySilhouettePosition: number[] = [];
    // Phase 26: a photo that fails silhouette extraction here (an
    // unreadable/corrupt file, or one with no usable foreground) used to
    // vanish from classification with no distinguishable trace -- if that
    // dropped the standing count below 4, the customer saw the SAME
    // "add a few more photos" message as a genuine insufficient-imagery
    // case, even though they'd uploaded enough photos and one specific
    // file was the actual problem. Tracked explicitly now so the two
    // cases can be told apart (see the POST handler's message selection).
    const failedPhotoIndexes: number[] = [];
    // Phase 30: one entry per uploaded photo, in upload order, regardless
    // of outcome -- filled in with silhouette-derived measurements below
    // once classify_views.py's own perPhotoDiagnostics are available (for
    // photos that decoded fine), or left with decoded:false and the
    // extraction failure reason (for photos that didn't).
    const fileMetaByIndex: PhotoDiagnosticEntry[] = [];

    for (let i = 0; i < photos.length; i++) {
      const file = photos[i];
      const bytes = Buffer.from(await file.arrayBuffer());
      const imgPath = path.join(scratchDir, `photo${i}${extFor(file)}`);
      await writeFile(imgPath, bytes);
      const silPath = path.join(scratchDir, `photo${i}.json`);
      const run = runPython(RECON_ROOT, "extract_silhouette.py", [imgPath, "--slot", `photo${i}`, "--out", silPath]);
      if (run.status === 0 && existsSync(silPath)) {
        silhouettePaths.push(silPath);
        originalIndexBySilhouettePosition.push(i);
        fileMetaByIndex[i] = {
          photoIndex: i,
          filename: file.name,
          mimeType: file.type || "unknown",
          byteSize: file.size,
          decoded: true,
        };
      } else {
        failedPhotoIndexes.push(i);
        fileMetaByIndex[i] = {
          photoIndex: i,
          filename: file.name,
          mimeType: file.type || "unknown",
          byteSize: file.size,
          decoded: false,
          silhouetteFailureReason: (run.stderr || run.stdout || "extract_silhouette.py failed").trim().slice(0, 500),
        };
      }
    }

    if (silhouettePaths.length === 0) {
      console.log(`[generate] ${diagnosticId}: every uploaded photo failed extract_silhouette.py`, JSON.stringify(fileMetaByIndex));
      return { slots: {}, diagnostics: { ...EMPTY_CLASSIFICATION, failedPhotoIndexes, perPhotoDiagnostics: fileMetaByIndex } };
    }

    const classifyRun = runPython(RECON_ROOT, "classify_views.py", ["--silhouettes", ...silhouettePaths, "--json"]);
    if (classifyRun.status !== 0) {
      console.log(`[generate] ${diagnosticId}: classify_views.py exited non-zero:`, classifyRun.stderr || classifyRun.stdout);
      return { slots: {}, diagnostics: { ...EMPTY_CLASSIFICATION, failedPhotoIndexes, perPhotoDiagnostics: fileMetaByIndex } };
    }

    let parsed: {
      slots: Record<string, number>;
      unassignedPhotoIndexes: number[];
      standingCount: number;
      flatCount: number;
      sufficientForReconstruction: boolean;
      warnings: string[];
      orientationDiagnostics?: OrientationDiagnostics;
      perPhotoDiagnostics?: PhotoDiagnosticEntry[];
    };
    try {
      parsed = JSON.parse(classifyRun.stdout);
    } catch {
      console.log(`[generate] ${diagnosticId}: classify_views.py output could not be parsed:`, classifyRun.stdout?.slice(0, 500));
      return { slots: {}, diagnostics: { ...EMPTY_CLASSIFICATION, perPhotoDiagnostics: fileMetaByIndex } };
    }

    // `parsed.slots` maps slot -> POSITION within silhouettePaths (0-based,
    // in the order they were passed to classify_views.py), not the
    // original photos[] index -- remap through the parallel array built
    // above, since photos that failed extraction were skipped and would
    // otherwise shift every later index out of alignment. Phase 23's
    // orientationDiagnostics' own internal photo indexes are relative to
    // silhouettePaths (not remapped to the original upload position) --
    // acceptable for a debug-only diagnostic field never shown to
    // customers; the `slots` mapping actually used for reconstruction IS
    // correctly remapped above, which is what matters functionally.
    const slots: Partial<Record<ViewSlot, number>> = {};
    for (const [slot, position] of Object.entries(parsed.slots)) {
      slots[slot as ViewSlot] = originalIndexBySilhouettePosition[position];
    }
    const unassignedPhotoIndexes = parsed.unassignedPhotoIndexes.map((pos) => originalIndexBySilhouettePosition[pos]);

    // Phase 30: merge classify_views.py's own per-photo measurements
    // (position-indexed, same remap as slots above) onto the file-level
    // metadata already captured, producing one complete, original-upload-
    // order diagnostic array. A failed-extraction photo keeps its
    // decoded:false entry untouched (classify_views.py never saw it).
    (parsed.perPhotoDiagnostics ?? []).forEach((entry, position) => {
      const originalIndex = originalIndexBySilhouettePosition[position];
      fileMetaByIndex[originalIndex] = { ...fileMetaByIndex[originalIndex], ...entry, photoIndex: originalIndex };
    });
    const perPhotoDiagnostics = photos.map((_, i) => fileMetaByIndex[i]);

    return {
      slots,
      diagnostics: {
        slots: Object.fromEntries(Object.entries(slots).map(([k, v]) => [k, v as number])),
        unassignedPhotoIndexes,
        failedPhotoIndexes,
        standingCount: parsed.standingCount,
        flatCount: parsed.flatCount,
        sufficientForReconstruction: parsed.sufficientForReconstruction,
        warnings: parsed.warnings,
        orientationDiagnostics: parsed.orientationDiagnostics,
        perPhotoDiagnostics,
      },
    };
  } finally {
    await rm(scratchDir, { recursive: true, force: true });
  }
}

export async function POST(req: NextRequest): Promise<NextResponse<MultiViewGenerationResult>> {
  const formData = await req.formData();

  // Phase 16/17 A/B flags: isolated experiments against the Phase 15
  // control. Omitting this field (the normal request path) reproduces
  // Phase 15 exactly -- see carve_hull.py's own --assembly-mode default.
  const assemblyModeField = formData.get("assemblyMode");
  const assemblyMode =
    assemblyModeField === "phase16_confidence_gated" || assemblyModeField === "phase17_handle_evidence"
      ? assemblyModeField
      : "phase15_symmetric";

  // Phase 18: attachment cross-section topology A/B. The real-fixture
  // experiment found no variant improves attachmentGeometry (a height-
  // only metric already saturated by real headroom), so "continuous"
  // (Phase 14-17's own behavior) stays selected/production; this field
  // exists only so the experiment itself stays reproducible via the real
  // server, not because a new default was adopted.
  const attachmentTopologyField = formData.get("attachmentTopology");
  const attachmentTopology =
    attachmentTopologyField === "direct_linear" ||
    attachmentTopologyField === "stepped" ||
    attachmentTopologyField === "minimal_bridge"
      ? attachmentTopologyField
      : "continuous";

  // Phase 19: physical depth calibration. "auto" (default) is the new
  // production behavior -- it only overrides the legacy front/back-vs-
  // left/right depth derivation when top/bottom (or, absent both, voxel-
  // occupancy) evidence supports a different value AND that value survives
  // a sanity check against the voxel-occupancy footprint (see
  // depth_calibration.py); a request with no top/bottom views still gets a
  // real evidence-based estimate (the voxel tier), never a crash or an
  // unvalidated guess. "legacy"/"top"/"top_bottom" force one tier of the
  // hierarchy for the A/B experiment and comparison artifacts.
  const depthCalibrationModeField = formData.get("depthCalibrationMode");
  const depthCalibrationMode =
    depthCalibrationModeField === "legacy" ||
    depthCalibrationModeField === "top" ||
    depthCalibrationModeField === "top_bottom"
      ? depthCalibrationModeField
      : "auto";

  const provided: Partial<Record<ViewSlot, { file: File; bytes: Buffer }>> = {};

  // Phase 30: a short, request-scoped id (see makeDiagnosticId's own
  // docstring) generated for every request but only actually threaded
  // through and logged on the zero-config path below -- the debug/
  // named-slot path already has full per-slot visibility, so it isn't
  // needed there.
  const diagnosticId = makeDiagnosticId();

  // Phase 22B: two upload contracts share this one endpoint. The ordinary
  // customer workflow (app/generate/page.tsx) sends unlabeled photos under
  // a single "photos" field and lets the backend decide which is which
  // (classifyUploadedPhotos, below). The debug/research workflow
  // (app/debug/reconstruction/page.tsx) still sends explicit named-slot
  // fields, exactly as every phase before this one did -- detected first,
  // so an explicit label always wins over auto-classification.
  const namedSlotProvided = ALL_VIEW_SLOTS.some((slot) => formData.get(slot) instanceof File);
  const genericPhotos = formData.getAll("photos").filter((f): f is File => f instanceof File && f.size > 0);

  let viewClassification: ViewClassificationResult | undefined;

  if (!namedSlotProvided && genericPhotos.length > 0) {
    const classification = await classifyUploadedPhotos(genericPhotos, diagnosticId);
    viewClassification = classification.diagnostics;
    for (const slot of ALL_VIEW_SLOTS) {
      const idx = classification.slots[slot];
      if (idx !== undefined) {
        const file = genericPhotos[idx];
        provided[slot] = { file, bytes: Buffer.from(await file.arrayBuffer()) };
      }
    }
    // Phase 26/30: server-only diagnostic log for the zero-configuration
    // path -- never sent to the client, but visible in the dev server's
    // own stdout for diagnosing a case like "customer says they uploaded
    // 6 valid photos but got an insufficient-photos message" without
    // needing to reproduce it live. Phase 30 adds the request's
    // diagnosticId (so this line can be found from a matching customer
    // report) and the FULL per-photo trace -- every measurement that went
    // into the standingCount/flatCount below, not just the final tallies,
    // so "classification failed" is never the end of the trace: which
    // photo, what it measured, and why is always right here.
    console.log(
      `[generate] ${diagnosticId}:`,
      JSON.stringify({
        uploadedCount: genericPhotos.length,
        fileTypes: genericPhotos.map((f) => f.type || "unknown"),
        standingCount: viewClassification.standingCount,
        flatCount: viewClassification.flatCount,
        failedPhotoIndexes: viewClassification.failedPhotoIndexes,
        unassignedPhotoIndexes: viewClassification.unassignedPhotoIndexes,
        canonicalSlots: viewClassification.slots,
        sufficientForReconstruction: viewClassification.sufficientForReconstruction,
        perPhotoDiagnostics: viewClassification.perPhotoDiagnostics,
      })
    );
  } else {
    for (const slot of ALL_VIEW_SLOTS) {
      const entry = formData.get(slot);
      if (entry instanceof File && entry.size > 0) {
        provided[slot] = { file: entry, bytes: Buffer.from(await entry.arrayBuffer()) };
      }
    }
  }

  const viewsProvided = ALL_VIEW_SLOTS.filter((slot) => provided[slot]);
  const missingRequired = REQUIRED_VIEW_SLOTS.filter((slot) => !provided[slot]);

  if (missingRequired.length > 0) {
    // Plain-language message on the zero-configuration path (Task 5) --
    // the technical per-slot phrasing is preserved for the debug/research
    // path, where naming the exact missing slot is the more useful signal.
    //
    // Phase 26: the zero-configuration path used to collapse two very
    // different situations into the same "add a few more photos" message:
    // (a) the customer genuinely didn't supply enough usable side-profile
    // imagery, and (b) every photo they uploaded WAS read fine except one
    // or more that classify_views.py's pre-pass couldn't process at all
    // (an unreadable/corrupt file, or one with no detectable foreground).
    // A customer who uploaded six valid-looking photos and hit case (b)
    // saw the same "add more photos" message as case (a), which reads as
    // wrong -- they didn't need MORE photos, one of the ones they gave
    // needed to be replaced. Distinguished explicitly here using the
    // `failedPhotoIndexes` diagnostic (Task: "INVALID/UNREADABLE FILES ->
    // friendly request to upload valid photos" as its own outcome,
    // separate from "TOO FEW PHOTOS").
    let message: string;
    if (!viewClassification) {
      message = `Missing required view(s): ${missingRequired.join(", ")}. Front, back, left, and right are all required.`;
    } else if (viewClassification.failedPhotoIndexes.length > 0) {
      message =
        viewClassification.failedPhotoIndexes.length === 1
          ? "One of your photos couldn't be processed. Please try a clearer, well-lit photo instead."
          : `${viewClassification.failedPhotoIndexes.length} of your photos couldn't be processed. Please try clearer, well-lit photos instead.`;
    } else {
      message = "Please upload a few more photos from different angles to build the 3D model.";
    }
    return NextResponse.json({
      generationId: "",
      diagnosticId,
      stage: "awaiting-views",
      message,
      viewClassification,
      viewsProvided,
      viewsRequired: REQUIRED_VIEW_SLOTS,
      views: {},
    });
  }

  // generationId is derived from every provided view's bytes, in a fixed
  // slot order, so re-uploading the exact same set of views is idempotent.
  const hash = createHash("sha256");
  for (const slot of ALL_VIEW_SLOTS) {
    const entry = provided[slot];
    if (entry) hash.update(slot).update(entry.bytes);
  }
  const generationId = `gen-${hash.digest("hex").slice(0, 16)}`;

  const jobDir = path.join(GENERATED_ROOT, generationId);
  const inputDir = path.join(jobDir, "input");
  const silhouetteDir = path.join(jobDir, "silhouettes");
  await mkdir(inputDir, { recursive: true });

  const views: Partial<Record<ViewSlot, ViewValidation>> = {};
  const admittedHashDigits: string[] = [];
  const silhouetteFailures: string[] = [];
  const silhouetteRecordAbsPaths: Partial<Record<ViewSlot, string>> = {};
  const componentDetectionFailures: string[] = [];
  const surfaceFeatureFailures: string[] = [];

  for (const slot of ALL_VIEW_SLOTS) {
    const entry = provided[slot];
    if (!entry) continue;

    const viewPath = path.join(inputDir, `${slot}${extFor(entry.file)}`);
    await writeFile(viewPath, entry.bytes);

    const probe = runPython(VENDOR_ROOT, "forge/stage1_intake/probe_image.py", [viewPath]);
    let probeJson: unknown = null;
    try {
      probeJson = JSON.parse(probe.stdout);
    } catch {
      // surfaced as a rejection below via admission failing to decode
    }

    const admission = runPython(VENDOR_ROOT, "forge/stage1_intake/check_reference_admission.py", [
      viewPath,
      "--viewpoint",
      slot,
      "--against",
      admittedHashDigits.join(","),
      "--json",
    ]);
    let admissionJson: { admitted?: boolean; reasons?: string[] } | null = null;
    try {
      admissionJson = JSON.parse(admission.stdout);
    } catch {
      // admissionJson stays null -> treated as not admitted below
    }

    const admitted = admissionJson?.admitted === true;
    if (admitted) {
      const digits = extractPHashDigits(admission.stdout);
      if (digits) admittedHashDigits.push(digits);
    }

    // Phase 2: extract a real silhouette for every admitted view. Admission
    // already validated this exact image is maskable, so this is expected
    // to succeed deterministically -- a failure here is a genuine bug, not
    // a normal rejection path, and is surfaced as such rather than silently
    // dropped.
    let silhouette: ViewSilhouette | undefined;
    if (admitted) {
      const recordPath = path.join(silhouetteDir, `${slot}.json`);
      const previewPath = path.join(silhouetteDir, `${slot}.png`);
      const silhouetteRun = runPython(RECON_ROOT, "extract_silhouette.py", [
        viewPath,
        "--slot",
        slot,
        "--out",
        recordPath,
        "--preview",
        previewPath,
        "--json",
      ]);
      if (silhouetteRun.status === 0) {
        try {
          const record = JSON.parse(silhouetteRun.stdout);
          silhouette = {
            foregroundCoverage: record.foregroundCoverage,
            bbox: record.bbox,
            bboxNormalized: record.bboxNormalized,
            centroidNormalized: record.centroidNormalized,
            aspectRatio: record.aspectRatio,
            previewPath: path.relative(GENERATED_ROOT, previewPath),
            recordPath: path.relative(GENERATED_ROOT, recordPath),
          };
          silhouetteRecordAbsPaths[slot] = recordPath;
        } catch {
          silhouetteFailures.push(`${slot}: silhouette record could not be parsed`);
        }
      } else {
        silhouetteFailures.push(`${slot}: ${silhouetteRun.stderr || silhouetteRun.stdout || "extract_silhouette.py failed"}`);
      }
    }

    // Phase 5: flag unlabeled structural protrusions in this view's own
    // silhouette. Only runs once Phase 2 actually produced a record for
    // this view -- a bare "admitted" isn't enough if extraction itself
    // failed above.
    let componentCandidates: ComponentCandidate[] | undefined;
    if (silhouette) {
      const componentsPath = path.join(silhouetteDir, `${slot}.components.json`);
      const componentsRun = runPython(RECON_ROOT, "detect_components.py", [
        silhouetteRecordAbsPaths[slot]!,
        "--out",
        componentsPath,
        "--json",
      ]);
      if (componentsRun.status === 0) {
        try {
          componentCandidates = JSON.parse(componentsRun.stdout).componentCandidates;
        } catch {
          componentDetectionFailures.push(`${slot}: component-detection record could not be parsed`);
        }
      } else {
        componentDetectionFailures.push(
          `${slot}: ${componentsRun.stderr || componentsRun.stdout || "detect_components.py failed"}`
        );
      }
    }

    // Phase 10: detect strong internal image features (zipper lines,
    // panel/flap seams) this view's silhouette mask cannot see. Same
    // guard as component detection above -- only runs once Phase 2's own
    // silhouette record actually exists for this view. A failure here
    // degrades to "no surface features from this view" rather than
    // failing the whole request -- carve_hull.py already treats an absent
    // features file as "nothing to apply" (Phase 9's behavior).
    if (silhouette) {
      const featuresPath = path.join(silhouetteDir, `${slot}.features.json`);
      const featuresRun = runPython(RECON_ROOT, "extract_surface_features.py", [
        viewPath,
        "--silhouette",
        silhouetteRecordAbsPaths[slot]!,
        "--slot",
        slot,
        "--out",
        featuresPath,
        "--json",
      ]);
      if (featuresRun.status !== 0) {
        surfaceFeatureFailures.push(
          `${slot}: ${featuresRun.stderr || featuresRun.stdout || "extract_surface_features.py failed"}`
        );
      }
    }

    views[slot] = {
      slot,
      admitted,
      reasons: admissionJson?.reasons ?? (admitted ? [] : ["Could not evaluate this image (admission check failed to run)."]),
      probe: probeJson,
      silhouette,
      componentCandidates,
    };
  }

  await writeFile(
    path.join(jobDir, "manifest.json"),
    JSON.stringify(
      {
        generationId,
        createdAt: new Date().toISOString(),
        viewsProvided,
        viewsRequired: REQUIRED_VIEW_SLOTS,
        views,
      },
      null,
      2
    )
  );

  const requiredRejected = REQUIRED_VIEW_SLOTS.filter((slot) => views[slot] && !views[slot]!.admitted);
  if (requiredRejected.length > 0) {
    return NextResponse.json({
      generationId,
      stage: "views-rejected",
      message: `${requiredRejected.length} required view(s) were rejected -- see each view for its specific reason.`,
      viewsProvided,
      viewsRequired: REQUIRED_VIEW_SLOTS,
      views,
    });
  }

  if (silhouetteFailures.length > 0) {
    return NextResponse.json({
      generationId,
      stage: "silhouette-extraction-failed",
      message: `Silhouette extraction failed for ${silhouetteFailures.length} view(s): ${silhouetteFailures.join("; ")}`,
      viewsProvided,
      viewsRequired: REQUIRED_VIEW_SLOTS,
      views,
    });
  }

  // Phase 3: combine the required views' silhouettes (plus top/bottom, if
  // provided and admitted) into estimated relative dimensions. Every
  // required view is guaranteed to have a silhouette record path here --
  // requiredRejected and silhouetteFailures both returned early otherwise.
  const alignArgs = [
    "--front",
    silhouetteRecordAbsPaths.front!,
    "--back",
    silhouetteRecordAbsPaths.back!,
    "--left",
    silhouetteRecordAbsPaths.left!,
    "--right",
    silhouetteRecordAbsPaths.right!,
  ];
  if (silhouetteRecordAbsPaths.top) alignArgs.push("--top", silhouetteRecordAbsPaths.top);
  if (silhouetteRecordAbsPaths.bottom) alignArgs.push("--bottom", silhouetteRecordAbsPaths.bottom);
  const alignmentPath = path.join(jobDir, "alignment.json");
  alignArgs.push("--out", alignmentPath, "--depth-calibration-mode", depthCalibrationMode, "--json");

  const alignRun = runPython(RECON_ROOT, "align_views.py", alignArgs);
  let alignment: AlignmentResult | undefined;
  if (alignRun.status === 0) {
    try {
      alignment = JSON.parse(alignRun.stdout);
    } catch {
      // alignment stays undefined -> handled as a failure below
    }
  }

  if (!alignment) {
    return NextResponse.json({
      generationId,
      stage: "alignment-failed",
      message: `View alignment failed: ${alignRun.stderr || alignRun.stdout || "align_views.py produced no output"}`,
      viewsProvided,
      viewsRequired: REQUIRED_VIEW_SLOTS,
      views,
    });
  }

  // Phase 4: carve a real visual-hull mesh. front+back and left+right are
  // fused into each axis's mask (auto-detecting whichever mirror/flip of
  // the secondary view best agrees with the primary, rather than assuming
  // a chirality convention -- see build_hull_descriptor.py's docstring);
  // top+bottom fuse the same way when both are provided. front/back/left/
  // right are all required views, guaranteed to have silhouette records
  // here; top/bottom are passed only when provided and admitted.
  const hullDir = path.join(jobDir, "hull");
  const descriptorPath = path.join(hullDir, "descriptor.json");
  const meshPath = path.join(hullDir, "mesh.json");
  const carveSummaryPath = path.join(hullDir, "carve-summary.json");

  const descriptorArgs = [
    "--front",
    silhouetteRecordAbsPaths.front!,
    "--back",
    silhouetteRecordAbsPaths.back!,
    "--left",
    silhouetteRecordAbsPaths.left!,
    "--right",
    silhouetteRecordAbsPaths.right!,
    "--alignment",
    alignmentPath,
    "--out",
    descriptorPath,
  ];
  if (silhouetteRecordAbsPaths.top) descriptorArgs.push("--top", silhouetteRecordAbsPaths.top);
  if (silhouetteRecordAbsPaths.bottom) descriptorArgs.push("--bottom", silhouetteRecordAbsPaths.bottom);
  descriptorArgs.push("--json");

  const descriptorRun = runPython(RECON_ROOT, "build_hull_descriptor.py", descriptorArgs);

  let hull: HullMeshSummary | undefined;
  let hullError: string | undefined;
  let fusion: Record<string, AxisFusionDiagnostic> | undefined;
  if (descriptorRun.status !== 0) {
    hullError = `descriptor build failed: ${descriptorRun.stderr || descriptorRun.stdout || "build_hull_descriptor.py failed"}`;
  } else {
    try {
      fusion = JSON.parse(descriptorRun.stdout).fusion;
    } catch {
      hullError = "descriptor build output could not be parsed";
    }
  }

  // Phase 28: admission-layer evidence-quality gate, added after that
  // phase's own investigation found mesh validity (watertight, non-self-
  // intersecting) is NOT sufficient to trust a reconstruction -- a single
  // severely degraded required-view photo (background contamination,
  // perspective distortion, heavy rotation) can still carve a perfectly
  // valid mesh with materially wrong proportions (measured up to ~86%
  // depth error in that investigation). Deliberately reuses signals the
  // pipeline ALREADY computes for every request rather than adding new
  // ones: `fusion[axis].iou` (build_hull_descriptor.py's own opposing-pair
  // IoU, computed for front/back and left/right regardless of whether this
  // gate exists) and `alignment.depthCalibration.fallback` (align_views.py/
  // depth_calibration.py's own top/bottom-vs-voxel sanity check, Phase 19).
  // Both were measured to correlate strongly with severely wrong geometry
  // while staying clear of the real fixture's own natural opposing-pair
  // IoU (~0.86) and of genuinely orthogonal, non-opposing pairs (~0.75-
  // 0.78) -- see the Phase 28 investigation notes for the full evidence
  // and threshold justification. Only the REQUIRED axes ("front" = front/
  // back, "side" = left/right) gate the request; "top" is deliberately
  // excluded -- a non-cuboid product's top legitimately disagreeing with
  // its body proportions is an established, expected finding (see
  // align_views.py's own warning text), not a photo-quality defect, and
  // gating on it would reject valid, unusual product shapes (Task 9's own
  // explicit concern). Runs BEFORE carve_hull.py, so a request that fails
  // this check never pays for the comparatively expensive visual-hull
  // carve. When redundant good photos exist for a required view, Phase
  // 27's own best-of-N selection already prefers them (verified directly:
  // a contaminated photo alongside 4 clean ones was excluded before this
  // gate ever saw it) -- this gate only fires when NO combination among
  // everything supplied was internally consistent enough to trust.
  const REQUIRED_AXIS_IOU_TRUST_THRESHOLD = 0.7;
  let untrustworthyEvidence = false;
  if (!hullError && fusion) {
    const lowConfidenceAxes = (["front", "side"] as const).filter((axis) => {
      const iou = fusion?.[axis]?.iou;
      return typeof iou === "number" && iou < REQUIRED_AXIS_IOU_TRUST_THRESHOLD;
    });
    const depthCalibrationRejected = alignment.depthCalibration?.fallback === true;
    untrustworthyEvidence = lowConfidenceAxes.length > 0 || depthCalibrationRejected;
  }

  if (untrustworthyEvidence) {
    return NextResponse.json({
      generationId,
      stage: "insufficient-trustworthy-evidence",
      message: "Please add another clear photo from a different angle.",
      viewsProvided,
      viewsRequired: REQUIRED_VIEW_SLOTS,
      views,
      alignment,
      viewClassification,
    });
  }

  if (!hullError) {
    // carve_hull.py reuses the vendored visual_hull.py for descriptor
    // validation, per-view sampling, and the boundary-surface mesher
    // itself -- it only adds the diagonal-voxel-adjacency fix (see its
    // docstring) between computing occupancy and meshing it.
    const carveRun = runPython(RECON_ROOT, "carve_hull.py", [
      descriptorPath,
      "--out",
      meshPath,
      "--json",
      "--surface-features-dir",
      silhouetteDir,
      "--silhouettes-dir",
      silhouetteDir,
      "--assembly-mode",
      assemblyMode,
      "--attachment-topology",
      attachmentTopology,
    ]);
    if (carveRun.status === 0) {
      try {
        const mesh = JSON.parse(carveRun.stdout);
        hull = {
          triangleCount: mesh.triangleCount,
          resolution: mesh.resolution,
          occupiedVoxelCount: mesh.occupiedVoxelCount,
          totalVoxelCount: mesh.totalVoxelCount,
          occupiedFraction: mesh.occupiedFraction,
          viewAxes: mesh.viewAxes,
          unconstrainedAxes: mesh.unconstrainedAxes,
          limitations: mesh.limitations,
          diagonalAmbiguitiesResolved: mesh.diagonalAmbiguitiesResolved,
          meshPath: path.relative(GENERATED_ROOT, meshPath),
          assemblyMode,
          attachmentTopology,
          components: mesh.components ?? [],
          surfaceFeaturesApplied: mesh.surfaceFeaturesApplied ?? [],
          fusion,
        };
        // Phase 9: carve_hull.py's full summary (including the per-component
        // bridging report) is only in stdout above -- persisted here so
        // reconstruction_fidelity.py can read it back after smoothing, same
        // pattern as every other stage's own JSON artifact on disk.
        await writeFile(carveSummaryPath, carveRun.stdout);
      } catch {
        hullError = "hull mesh record could not be parsed";
      }
    } else {
      hullError = `carve_hull.py failed: ${carveRun.stderr || carveRun.stdout || "no output"}`;
    }
  }

  if (!hull) {
    return NextResponse.json({
      generationId,
      stage: "hull-carve-failed",
      message: `Visual-hull carving failed: ${hullError}`,
      viewsProvided,
      viewsRequired: REQUIRED_VIEW_SLOTS,
      views,
      alignment,
      viewClassification,
    });
  }

  if (componentDetectionFailures.length > 0) {
    return NextResponse.json({
      generationId,
      stage: "component-detection-failed",
      message: `Structural component detection failed for ${componentDetectionFailures.length} view(s): ${componentDetectionFailures.join("; ")}`,
      viewsProvided,
      viewsRequired: REQUIRED_VIEW_SLOTS,
      views,
      alignment,
      viewClassification,
      hull,
    });
  }

  const totalComponents = Object.values(views).reduce((sum, v) => sum + (v?.componentCandidates?.length ?? 0), 0);

  // Phase 6, part 0: ordinary mesh hygiene (weld, drop degenerate/
  // duplicate faces, fix winding) ahead of validation. Does not repair
  // non-manifold edges -- carve_hull.py already prevents those from
  // existing in the raw mesh; see repair_mesh.py's docstring for why a
  // post-mesh repair can't fix them for this pipeline's validator anyway.
  const repairedMeshPath = path.join(hullDir, "mesh.repaired.json");
  const repairRun = runPython(RECON_ROOT, "repair_mesh.py", [meshPath, "--out", repairedMeshPath, "--json"]);
  let meshRepair: MeshRepairSummary | undefined;
  if (repairRun.status === 0) {
    try {
      const parsed = JSON.parse(repairRun.stdout);
      meshRepair = { ...parsed, repairedMeshPath: path.relative(GENERATED_ROOT, repairedMeshPath) };
    } catch {
      // meshRepair stays undefined -> handled as a failure below
    }
  }

  if (!meshRepair) {
    return NextResponse.json({
      generationId,
      stage: "mesh-repair-failed",
      message: `Mesh repair failed: ${repairRun.stderr || repairRun.stdout || "repair_mesh.py produced no output"}`,
      viewsProvided,
      viewsRequired: REQUIRED_VIEW_SLOTS,
      views,
      alignment,
      viewClassification,
      hull,
    });
  }

  // Phase 6a: validate the repaired mesh's topology and self-intersection.
  // visual_hull.py's own docstring claims its output is a closed
  // 2-manifold by construction -- this checks that claim against the
  // actual mesh rather than trusting the comment.
  const validationPath = path.join(hullDir, "validation.json");
  const validateRun = runPython(RECON_ROOT, "validate_mesh.py", [
    repairedMeshPath,
    "--resolution",
    String(hull.resolution),
    "--out",
    validationPath,
    "--json",
  ]);
  let meshValidation: MeshValidation | undefined;
  if (validateRun.status === 0) {
    try {
      meshValidation = JSON.parse(validateRun.stdout);
    } catch {
      // meshValidation stays undefined -> handled as a failure below
    }
  }

  if (!meshValidation) {
    return NextResponse.json({
      generationId,
      stage: "mesh-validation-failed",
      message: `Mesh validation failed: ${validateRun.stderr || validateRun.stdout || "validate_mesh.py produced no output"}`,
      viewsProvided,
      viewsRequired: REQUIRED_VIEW_SLOTS,
      views,
      alignment,
      viewClassification,
      hull,
      meshRepair,
    });
  }

  if (!meshValidation.watertight || meshValidation.selfIntersecting) {
    return NextResponse.json({
      generationId,
      stage: "mesh-invalid",
      message:
        `The carved mesh failed validation: ${meshValidation.boundaryEdges} boundary edge(s), ` +
        `${meshValidation.nonManifoldEdges} non-manifold edge(s), self-intersecting: ${meshValidation.selfIntersecting}. ` +
        "This is a real geometry defect in the carve, not a crash.",
      viewsProvided,
      viewsRequired: REQUIRED_VIEW_SLOTS,
      views,
      alignment,
      viewClassification,
      hull,
      meshRepair,
      meshValidation,
    });
  }

  // Phase 6b: smooth the (now-validated) mesh. Only runs on a mesh already
  // confirmed watertight and non-self-intersecting -- smoothing a mesh
  // with topology defects could hide or worsen them in ways this script
  // has no way to detect.
  const smoothedMeshPath = path.join(hullDir, "mesh.smoothed.json");
  const smoothRun = runPython(RECON_ROOT, "smooth_mesh.py", [repairedMeshPath, "--out", smoothedMeshPath, "--json"]);
  let smoothing: MeshSmoothingSummary | undefined;
  if (smoothRun.status === 0) {
    try {
      const parsed = JSON.parse(smoothRun.stdout);
      smoothing = {
        iterations: parsed.iterations,
        lambda: parsed.lambda,
        diagonalShrinkFraction: parsed.diagonalShrinkFraction,
        smoothedMeshPath: path.relative(GENERATED_ROOT, smoothedMeshPath),
      };
    } catch {
      // smoothing stays undefined -> handled as a failure below
    }
  }

  if (!smoothing) {
    return NextResponse.json({
      generationId,
      stage: "smoothing-failed",
      message: `Mesh smoothing failed: ${smoothRun.stderr || smoothRun.stdout || "smooth_mesh.py produced no output"}`,
      viewsProvided,
      viewsRequired: REQUIRED_VIEW_SLOTS,
      views,
      alignment,
      viewClassification,
      hull,
      meshRepair,
      meshValidation,
    });
  }

  // Phase 9: reconstruction fidelity is a SEPARATE measurement from mesh
  // validity above -- it asks whether the (already-valid) mesh actually
  // looks like the photographed product, by projecting it back into every
  // supplied view and comparing against that view's own real silhouette,
  // plus proportion/consistency/structural-component checks. A low score
  // here does not mean the mesh is invalid; a high score here never
  // substitutes for the validity gate already passed above.
  let reconstructionFidelity: ReconstructionFidelity | undefined;
  const fidelityRun = runPython(RECON_ROOT, "reconstruction_fidelity.py", [
    smoothedMeshPath,
    "--descriptor",
    descriptorPath,
    "--carve-summary",
    carveSummaryPath,
    "--alignment",
    alignmentPath,
    "--silhouettes-dir",
    silhouetteDir,
    "--json",
  ]);
  if (fidelityRun.status === 0) {
    try {
      reconstructionFidelity = JSON.parse(fidelityRun.stdout);
    } catch {
      // reconstructionFidelity stays undefined -- reported as unavailable, not faked
    }
  }

  // Phase 12: the six-view diagnostic (WHERE the reconstruction differs,
  // not just whether it does) and its visual comparison artifact. Neither
  // gates the response -- a failure here degrades to "diagnostic
  // unavailable", the same graceful-degradation pattern reconstructionFidelity
  // already uses.
  let reconstructionDiagnostic: MultiViewGenerationResult["reconstructionDiagnostic"];
  const diagnosticRun = runPython(RECON_ROOT, "diagnose_reconstruction.py", [
    smoothedMeshPath,
    "--descriptor",
    descriptorPath,
    "--carve-summary",
    carveSummaryPath,
    "--alignment",
    alignmentPath,
    "--silhouettes-dir",
    silhouetteDir,
    "--json",
  ]);
  if (diagnosticRun.status === 0) {
    try {
      reconstructionDiagnostic = JSON.parse(diagnosticRun.stdout);
    } catch {
      // stays undefined -- reported as unavailable, not faked
    }
  }

  const comparisonArtifactPath = path.join(hullDir, "comparison-artifact.png");
  runPython(RECON_ROOT, "build_comparison_artifact.py", [
    smoothedMeshPath,
    "--descriptor",
    descriptorPath,
    "--carve-summary",
    carveSummaryPath,
    "--alignment",
    alignmentPath,
    "--silhouettes-dir",
    silhouetteDir,
    "--reference-dir",
    inputDir,
    "--out",
    comparisonArtifactPath,
  ]);
  const comparisonArtifactRelPath = existsSync(comparisonArtifactPath)
    ? path.relative(GENERATED_ROOT, comparisonArtifactPath)
    : undefined;

  return NextResponse.json({
    generationId,
    diagnosticId,
    stage: "mesh-smoothed",
    message:
      `A visual-hull mesh was carved from ${hull.viewAxes.join("+")} views (${hull.triangleCount} triangles, ` +
      `${(hull.occupiedFraction * 100).toFixed(1)}% of the ${hull.resolution}³ voxel grid occupied), validated as ` +
      `watertight and non-self-intersecting, and smoothed (${(smoothing.diagonalShrinkFraction * 100).toFixed(2)}% ` +
      `bounding-diagonal shrink from ${smoothing.iterations} Laplacian iteration(s)). ` +
      `${totalComponents} unlabeled structural component candidate(s) detected across all views. ` +
      "This mesh is not yet wired into the real product configurator -- it's shown in a standalone viewer here." +
      (alignment.warnings.length > 0 ? ` Alignment warnings: ${alignment.warnings.join(" ")}` : "") +
      (reconstructionFidelity
        ? ` Reconstruction fidelity: ${reconstructionFidelity.compositeScore}/100 (mesh validity is a separate, already-passed check).`
        : ""),
    viewsProvided,
    viewsRequired: REQUIRED_VIEW_SLOTS,
    views,
    alignment,
    viewClassification,
    hull,
    meshRepair,
    meshValidation,
    smoothing,
    reconstructionFidelity,
    reconstructionDiagnostic,
    comparisonArtifactPath: comparisonArtifactRelPath,
  });
}
