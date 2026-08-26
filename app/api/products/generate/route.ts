import { createHash } from "node:crypto";
import { spawnSync } from "node:child_process";
import { existsSync } from "node:fs";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { NextRequest, NextResponse } from "next/server";
import type { GenerationResult } from "@/types/generation";
import { checkGeneratedSourceIsSafe, transpileGeneratedSource } from "@/lib/product-generation/validateGeneratedSource";

// Dev-only proof-of-concept route. No database, no auth, no queue: a "job"
// is a directory under generated-products/<slug>/ on the local filesystem,
// and this whole request (including the Python subprocess calls) runs
// synchronously inside one POST handler.
//
// LEGACY AI PIPELINE — DISABLED: this route used to hand an admitted image
// off to an LLM (lib/product-generation/specAuthoring.ts, now legacy) to
// author the judgment-heavy fields of an ObjectSculptSpec, then merge that
// into a spec (lib/product-generation/mergeSpecFragment.ts, now legacy) and
// run the deterministic codegen against it. Production reconstruction no
// longer calls an LLM at all -- neither of those modules is imported here
// anymore. Until the new deterministic multi-view reconstruction pipeline
// replaces that step, an admitted image that isn't already a known artifact
// has no path to a generated model, and this route says so honestly rather
// than faking a result.

export const runtime = "nodejs";

const PROJECT_ROOT = path.resolve(process.cwd());
const VENDOR_ROOT = path.join(PROJECT_ROOT, "lib/product-generation/img2threejs-vendor");
const GENERATED_ROOT = path.join(PROJECT_ROOT, "generated-products");
const KNOWN_JOB_SLUG = "backpack-recon-test";

function runPython(scriptRelPath: string, args: string[]) {
  const result = spawnSync("python3", [path.join(VENDOR_ROOT, scriptRelPath), ...args], {
    encoding: "utf-8",
  });
  return { stdout: result.stdout, stderr: result.stderr, status: result.status };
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
  // (from before the LLM pipeline was disabled, or from a future deterministic
  // run) -- re-serve it (re-transpiled fresh, in case the transpile step
  // itself has changed since) rather than regenerating.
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

  return NextResponse.json({
    slug,
    stage: "deterministic-pipeline-pending",
    message:
      "Image probed and admitted. The deterministic multi-view reconstruction pipeline that replaces the old " +
      "LLM-based spec authoring has not been built yet, so no 3D model can be generated from this image.",
    probe: probeJson,
    admission: admissionJson,
  });
}
