import { createHash } from "node:crypto";
import { spawnSync } from "node:child_process";
import { existsSync } from "node:fs";
import { mkdir, writeFile } from "node:fs/promises";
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
  ReconstructionFidelity,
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
  for (const slot of ALL_VIEW_SLOTS) {
    const entry = formData.get(slot);
    if (entry instanceof File && entry.size > 0) {
      provided[slot] = { file: entry, bytes: Buffer.from(await entry.arrayBuffer()) };
    }
  }

  const viewsProvided = ALL_VIEW_SLOTS.filter((slot) => provided[slot]);
  const missingRequired = REQUIRED_VIEW_SLOTS.filter((slot) => !provided[slot]);

  if (missingRequired.length > 0) {
    return NextResponse.json({
      generationId: "",
      stage: "awaiting-views",
      message: `Missing required view(s): ${missingRequired.join(", ")}. Front, back, left, and right are all required.`,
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
    hull,
    meshRepair,
    meshValidation,
    smoothing,
    reconstructionFidelity,
    reconstructionDiagnostic,
    comparisonArtifactPath: comparisonArtifactRelPath,
  });
}
