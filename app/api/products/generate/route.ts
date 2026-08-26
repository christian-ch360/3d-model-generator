import { createHash } from "node:crypto";
import { spawnSync } from "node:child_process";
import { existsSync } from "node:fs";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { NextRequest, NextResponse } from "next/server";
import type { AuthoringAttemptLog, GenerationResult } from "@/types/generation";
import { requestSpecFragment } from "@/lib/product-generation/specAuthoring";
import { mergeSpecFragment } from "@/lib/product-generation/mergeSpecFragment";
import {
  checkGeneratedSourceIsSafe,
  transpileGeneratedSource,
  typeCheckGeneratedSource,
} from "@/lib/product-generation/validateGeneratedSource";

// Dev-only proof-of-concept route. No database, no auth, no queue: a "job"
// is a directory under generated-products/<slug>/ on the local filesystem,
// and this whole request (including the LLM round-trip(s) and the Python
// subprocess calls) runs synchronously inside one POST handler.
//
// That's a deliberate choice, not an oversight: this is a local `next dev`
// process with no hard request timeout, the slow steps here (one or two
// LLM calls, a handful of fast Python scripts, one `tsc` invocation) sum to
// well under a minute in practice, and a real job queue/worker/DB would be
// meaningfully more infrastructure for no behavioral difference at this
// scale. If this ever needs to survive a serverless deployment with a hard
// request timeout, this is the seam to split into an async job + polling
// endpoint -- the GenerationResult shape returned here was kept small
// enough on purpose that doing so later wouldn't require reshaping it.
//
// The LLM is used for exactly one thing: authoring the judgment-heavy
// fields of an ObjectSculptSpec from the reference image (see
// lib/product-generation/specAuthoring.ts). It never touches code
// generation -- forge/stage3_build/generate_threejs_factory.py (vendored,
// unmodified, deterministic) still does 100% of the actual TypeScript
// emission from whatever spec comes out of that step.

export const runtime = "nodejs";

const PROJECT_ROOT = path.resolve(process.cwd());
const VENDOR_ROOT = path.join(PROJECT_ROOT, "lib/product-generation/img2threejs-vendor");
const GENERATED_ROOT = path.join(PROJECT_ROOT, "generated-products");
const KNOWN_JOB_SLUG = "backpack-recon-test";
const MAX_AUTHORING_ATTEMPTS = 3;

function runPython(scriptRelPath: string, args: string[]) {
  const result = spawnSync("python3", [path.join(VENDOR_ROOT, scriptRelPath), ...args], {
    encoding: "utf-8",
  });
  return { stdout: result.stdout, stderr: result.stderr, status: result.status };
}

function mediaTypeFor(file: File): string {
  if (file.type === "image/png" || file.type === "image/jpeg" || file.type === "image/webp") return file.type;
  return "image/png";
}

export async function POST(req: NextRequest): Promise<NextResponse<GenerationResult>> {
  const formData = await req.formData();
  const file = formData.get("image");
  if (!(file instanceof File)) {
    return NextResponse.json(
      { slug: "", stage: "rejected", message: "No image file in request." },
      { status: 400 }
    );
  }

  const bytes = Buffer.from(await file.arrayBuffer());
  const sha256 = createHash("sha256").update(bytes).digest("hex");
  const slug = `upload-${sha256.slice(0, 12)}`;
  const jobDir = path.join(GENERATED_ROOT, slug);
  await mkdir(jobDir, { recursive: true });

  const ext = file.name.toLowerCase().endsWith(".png") ? ".png" : ".jpg";
  const sourcePath = path.join(jobDir, `source${ext}`);
  await writeFile(sourcePath, bytes);

  const probe = runPython("forge/stage1_intake/probe_image.py", [sourcePath]);
  let probeJson: unknown = null;
  try {
    probeJson = JSON.parse(probe.stdout);
  } catch {
    // probe failed to produce parseable JSON -- surfaced via probe.stderr below
  }

  const admission = runPython("forge/stage1_intake/check_reference_admission.py", [
    sourcePath,
    "--viewpoint",
    "front",
    "--json",
  ]);
  let admissionJson: { admitted?: boolean } | null = null;
  try {
    admissionJson = JSON.parse(admission.stdout);
  } catch {
    // same as above
  }

  // Check whether this exact image was already fully processed before
  // (content-hash match) -- true today for the bundled test image at
  // generated-products/backpack-recon-test/, and for any re-upload of an
  // image this route has already generated a real model for.
  const knownManifestPath = path.join(GENERATED_ROOT, KNOWN_JOB_SLUG, "manifest.json");
  if (existsSync(knownManifestPath)) {
    const manifest = JSON.parse(await readFile(knownManifestPath, "utf-8"));
    if (manifest.sourceImageSha256 === sha256) {
      return NextResponse.json({
        slug: KNOWN_JOB_SLUG,
        stage: "matched-existing-artifact",
        message: "This exact image was already reconstructed. Serving the existing artifact.",
        probe: probeJson,
        admission: admissionJson,
        artifact: {
          modelPath: `generated-products/${KNOWN_JOB_SLUG}/model.ts`,
          specPath: `generated-products/${KNOWN_JOB_SLUG}/object-sculpt-spec.json`,
          manifestPath: `generated-products/${KNOWN_JOB_SLUG}/manifest.json`,
        },
      });
    }
  }
  // A prior request already generated a real model.ts for this exact image
  // -- re-serve it (re-transpiled fresh, in case the transpile step itself
  // has changed since) rather than re-running the LLM authoring step.
  const ownManifestPath = path.join(jobDir, "manifest.json");
  const ownModelPath = path.join(jobDir, "model.ts");
  if (existsSync(ownManifestPath) && existsSync(ownModelPath)) {
    const existingSource = await readFile(ownModelPath, "utf-8");
    const existingFactoryMatch = existingSource.match(/export function (create\w+Model)\(/);
    if (existingFactoryMatch && checkGeneratedSourceIsSafe(existingSource).ok) {
      return NextResponse.json({
        slug,
        stage: "generated",
        message: "This exact image was already reconstructed. Re-serving the existing generated model.",
        probe: probeJson,
        admission: admissionJson,
        generatedModel: {
          compiledJs: transpileGeneratedSource(existingSource),
          factoryExportName: existingFactoryMatch[1],
          modelPath: `generated-products/${slug}/model.ts`,
          specPath: `generated-products/${slug}/object-sculpt-spec.json`,
        },
      });
    }
  }

  if (admissionJson?.admitted !== true) {
    return NextResponse.json({
      slug,
      stage: "rejected",
      message: "Reference-admission gate rejected this image -- see `admission` for the reason.",
      probe: probeJson,
      admission: admissionJson,
    });
  }

  if (!process.env.ANTHROPIC_API_KEY) {
    return NextResponse.json({
      slug,
      stage: "awaiting-agent-authoring",
      message:
        "Image probed and admitted. No ANTHROPIC_API_KEY is configured on this server, so the judgment-heavy " +
        "spec-authoring step cannot run automatically -- it requires a real vision-capable LLM call, and this " +
        "route will not fake that result.",
      probe: probeJson,
      admission: admissionJson,
    });
  }

  // --- Real spec authoring, from here on -----------------------------------

  const targetName = "Uploaded Product Reference";
  const assessmentPath = path.join(jobDir, "assessment.json");
  const specPath = path.join(jobDir, "object-sculpt-spec.json");

  const assessmentRun = runPython("forge/stage2_spec/new_pre_spec_assessment.py", [
    targetName,
    "--image",
    sourcePath,
    "--complexity",
    "moderate",
    "--out",
    assessmentPath,
    // A prior failed attempt (e.g. the authoring/validation loop below
    // exhausting its retries) leaves these files on disk in this same job
    // directory. Without --force, a retry of the same upload fails here
    // with "already exists" before it ever reaches the step that actually
    // failed last time.
    "--force",
  ]);
  if (assessmentRun.status !== 0 || !existsSync(assessmentPath)) {
    return NextResponse.json({
      slug,
      stage: "authoring-failed",
      message: `Pre-spec assessment failed: ${assessmentRun.stderr || assessmentRun.stdout}`,
      probe: probeJson,
      admission: admissionJson,
    });
  }
  const assessment = JSON.parse(await readFile(assessmentPath, "utf-8"));

  const specGenRun = runPython("forge/stage2_spec/new_sculpt_spec.py", [
    targetName,
    "--image",
    sourcePath,
    "--assessment",
    assessmentPath,
    "--out",
    specPath,
    "--force",
  ]);
  if (specGenRun.status !== 0 || !existsSync(specPath)) {
    return NextResponse.json({
      slug,
      stage: "authoring-failed",
      message: `Starter spec generation failed: ${specGenRun.stderr || specGenRun.stdout}`,
      probe: probeJson,
      admission: admissionJson,
    });
  }
  const starterSpec = JSON.parse(await readFile(specPath, "utf-8"));

  const imageBase64 = bytes.toString("base64");
  const imageMediaType = mediaTypeFor(file);

  const authoringLog: AuthoringAttemptLog[] = [];
  let validatedSpec: Record<string, unknown> | null = null;
  let previousAttempt: { fragment: unknown; validatorOutput: string } | undefined;

  for (let attempt = 1; attempt <= MAX_AUTHORING_ATTEMPTS; attempt++) {
    let fragment;
    try {
      fragment = await requestSpecFragment({
        imageBase64,
        imageMediaType,
        targetName,
        qualityContract: assessment.qualityContract,
        previousAttempt,
      });
    } catch (err) {
      return NextResponse.json({
        slug,
        stage: "authoring-failed",
        message: `Agent authoring failed on attempt ${attempt}: ${err instanceof Error ? err.message : String(err)}`,
        probe: probeJson,
        admission: admissionJson,
        authoringLog,
      });
    }

    const merged = mergeSpecFragment(starterSpec, fragment);
    await writeFile(specPath, JSON.stringify(merged, null, 2));

    const validation = runPython("forge/stage2_spec/validate_sculpt_spec.py", [specPath, "--strict-quality"]);
    const validatorOutput = (validation.stdout + validation.stderr).trim();
    const passed = validation.status === 0 && validatorOutput.startsWith("PASS");

    authoringLog.push({ attempt, outcome: passed ? "validated" : "invalid", validatorOutput });

    if (passed) {
      validatedSpec = merged;
      break;
    }
    previousAttempt = { fragment, validatorOutput };
  }

  if (!validatedSpec) {
    return NextResponse.json({
      slug,
      stage: "authoring-failed",
      message: `The authored spec did not pass strict validation after ${MAX_AUTHORING_ATTEMPTS} attempts. See authoringLog for the validator's actual output.`,
      probe: probeJson,
      admission: admissionJson,
      authoringLog,
    });
  }

  // --- Deterministic codegen, unchanged from the vendored script -----------

  const modelPath = path.join(jobDir, "model.ts");
  const codegenRun = runPython("forge/stage3_build/generate_threejs_factory.py", [specPath, "--out", modelPath, "--force"]);
  if (codegenRun.status !== 0 || !existsSync(modelPath)) {
    return NextResponse.json({
      slug,
      stage: "generation-failed",
      message: `Deterministic code generation failed: ${codegenRun.stderr || codegenRun.stdout}`,
      probe: probeJson,
      admission: admissionJson,
      authoringLog,
    });
  }

  const source = await readFile(modelPath, "utf-8");

  const safety = checkGeneratedSourceIsSafe(source);
  if (!safety.ok) {
    return NextResponse.json({
      slug,
      stage: "generation-failed",
      message: `Generated source failed the safety check: ${safety.reason}`,
      probe: probeJson,
      admission: admissionJson,
      authoringLog,
    });
  }

  const typeCheck = typeCheckGeneratedSource(source, PROJECT_ROOT);
  if (!typeCheck.ok) {
    return NextResponse.json({
      slug,
      stage: "validation-failed",
      message: `Generated model.ts failed type-checking:\n${typeCheck.output}`,
      probe: probeJson,
      admission: admissionJson,
      authoringLog,
    });
  }

  const factoryMatch = source.match(/export function (create\w+Model)\(/);
  if (!factoryMatch) {
    return NextResponse.json({
      slug,
      stage: "generation-failed",
      message: "Could not locate the expected `export function createXModel(...)` in the generated source.",
      probe: probeJson,
      admission: admissionJson,
      authoringLog,
    });
  }
  const factoryExportName = factoryMatch[1];
  const compiledJs = transpileGeneratedSource(source);

  const componentIds = (validatedSpec.componentTree as { id: string }[]).map((c) => c.id);
  const materialIds = (validatedSpec.materials as { id: string }[]).map((m) => m.id);

  await writeFile(
    ownManifestPath,
    JSON.stringify(
      {
        jobId: slug,
        productName: targetName,
        sourceImageSha256: sha256,
        sourceImageNote: `User-uploaded reference image (${file.name}).`,
        pipeline: {
          probeImage: "pass",
          referenceAdmission: "admitted",
          preSpecAssessment: "generated (forge/stage2_spec/new_pre_spec_assessment.py)",
          specAuthoring: `LLM (${authoringLog.length} attempt(s)) via lib/product-generation/specAuthoring.ts`,
          specValidation: "PASS (forge/stage2_spec/validate_sculpt_spec.py --strict-quality)",
          codeGeneration: "forge/stage3_build/generate_threejs_factory.py (deterministic, zero LLM calls)",
          typeCheck: "PASS (real tsc --noEmit against the generated file)",
        },
        componentTree: componentIds,
        materials: materialIds,
        fidelityTier: "blockout",
        factoryExport: `${factoryExportName}(options: ProceduralModelOptions = {}): THREE.Group`,
      },
      null,
      2
    )
  );

  return NextResponse.json({
    slug,
    stage: "generated",
    message: `A new ObjectSculptSpec and TypeScript model were generated from this upload in ${authoringLog.length} authoring attempt(s).`,
    probe: probeJson,
    admission: admissionJson,
    authoringLog,
    generatedModel: {
      compiledJs,
      factoryExportName,
      modelPath: `generated-products/${slug}/model.ts`,
      specPath: `generated-products/${slug}/object-sculpt-spec.json`,
    },
  });
}
