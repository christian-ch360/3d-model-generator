"use client";

import { useCallback, useMemo, useState } from "react";
import Link from "next/link";
import { SiteHeader } from "@/components/site/SiteHeader";
import { ImageDropzone } from "@/components/product-generation/ImageDropzone";
import { GeneratedArtifactPreview } from "@/components/product-generation/GeneratedArtifactPreview";
import { DynamicModelViewer } from "@/components/product-generation/DynamicModelViewer";
import { GenerationStages, type Stage, type StageState } from "@/components/product-generation/GenerationStages";
import type { GenerationResult } from "@/types/generation";

type ViewerStatus = "idle" | "loading" | "loaded" | "error";

const HOW_IT_WORKS = [
  { n: "01", title: "Analyze", body: "We inspect the reference image and identify the product structure." },
  { n: "02", title: "Sculpt", body: "The system converts the analysis into structured 3D geometry." },
  { n: "03", title: "Build", body: "A deterministic TypeScript model is generated." },
  { n: "04", title: "Customize", body: "The resulting model can be customized inside TOTE&CARRY." },
] as const;

const AUTHORING_SUCCESSOR_STAGES = new Set([
  "generated",
  "generation-failed",
  "validation-failed",
  "matched-existing-artifact",
]);
const CODEGEN_SUCCESSOR_STAGES = new Set(["generated", "validation-failed", "matched-existing-artifact"]);
const VALIDATED_STAGES = new Set(["generated", "matched-existing-artifact"]);

function admissionRejectionReason(admission: unknown): string {
  const reasons = (admission as { reasons?: unknown[] } | null)?.reasons;
  if (Array.isArray(reasons) && reasons.length > 0) return reasons.map(String).join("; ");
  return "The reference-admission gate rejected this image.";
}

function lastAuthoringDetail(result: GenerationResult | null): string | undefined {
  const log = result?.authoringLog;
  if (!log || log.length === 0) return result?.message;
  return `${log.length} attempt(s). Last validator output: ${log[log.length - 1].validatorOutput.slice(0, 300)}`;
}

export default function GeneratePage() {
  const [file, setFile] = useState<File | null>(null);
  const [validationError, setValidationError] = useState<string | null>(null);
  const [status, setStatus] = useState<"idle" | "working" | "done" | "error">("idle");
  const [result, setResult] = useState<GenerationResult | null>(null);
  const [fetchError, setFetchError] = useState<string | null>(null);
  const [viewerStatus, setViewerStatus] = useState<ViewerStatus>("idle");
  const [viewerError, setViewerError] = useState<string | null>(null);

  const handleViewerStatus = useCallback((next: "loading" | "loaded" | "error", message?: string) => {
    setViewerStatus(next);
    setViewerError(message ?? null);
  }, []);

  async function handleGenerate() {
    if (!file) return;
    setStatus("working");
    setFetchError(null);
    setResult(null);
    setViewerStatus("idle");
    setViewerError(null);
    try {
      const formData = new FormData();
      formData.set("image", file);
      const res = await fetch("/api/products/generate", { method: "POST", body: formData });
      if (!res.ok) {
        const body = await res.json().catch(() => null);
        throw new Error(body?.message || `Request failed with status ${res.status}.`);
      }
      const json = (await res.json()) as GenerationResult;
      setResult(json);
      setStatus("done");
    } catch (err) {
      setFetchError(err instanceof Error ? err.message : String(err));
      setStatus("error");
    }
  }

  const stages: Stage[] = useMemo(() => {
    let analyzed: StageState = "pending";
    if (status === "working") analyzed = "active";
    else if (result) analyzed = "done";
    else if (fetchError) analyzed = "failed";

    const admissionAdmitted = (result?.admission as { admitted?: boolean } | undefined)?.admitted;
    let admission: StageState = "pending";
    let admissionDetail: string | undefined;
    if (result?.stage === "rejected") {
      admission = "failed";
      admissionDetail = admissionRejectionReason(result.admission);
    } else if (admissionAdmitted === true) {
      admission = "done";
    }

    let authoring: StageState = "pending";
    let authoringDetail: string | undefined;
    if (result?.stage === "authoring-failed") {
      authoring = "failed";
      authoringDetail = lastAuthoringDetail(result);
    } else if (result && AUTHORING_SUCCESSOR_STAGES.has(result.stage)) {
      authoring = "done";
    }

    const specValidated: StageState = authoring === "done" ? "done" : authoring === "failed" ? "failed" : "pending";

    let tsGenerated: StageState = "pending";
    if (result?.stage === "generation-failed") tsGenerated = "failed";
    else if (result && CODEGEN_SUCCESSOR_STAGES.has(result.stage)) tsGenerated = "done";

    let modelValidated: StageState = "pending";
    let modelValidatedDetail: string | undefined;
    if (result?.stage === "validation-failed") {
      modelValidated = "failed";
      modelValidatedDetail = result.message;
    } else if (result && VALIDATED_STAGES.has(result.stage)) {
      modelValidated = "done";
    }

    let viewer: StageState = "pending";
    let viewerDetail: string | undefined;
    if (result && VALIDATED_STAGES.has(result.stage)) {
      if (viewerStatus === "loading" || viewerStatus === "idle") viewer = "active";
      else if (viewerStatus === "loaded") viewer = "done";
      else if (viewerStatus === "error") {
        viewer = "failed";
        viewerDetail = viewerError ?? "The generated model failed to load in the viewer.";
      }
    }

    return [
      { id: "analyzed", label: "Image analyzed", state: analyzed },
      { id: "admission", label: "Reference admission checked", state: admission, detail: admissionDetail },
      { id: "authoring", label: "Authoring 3D structure", state: authoring, detail: authoringDetail },
      { id: "spec-validated", label: "ObjectSculptSpec validated", state: specValidated },
      { id: "typescript", label: "TypeScript model generated", state: tsGenerated },
      { id: "model-validated", label: "Model validated", state: modelValidated, detail: modelValidatedDetail },
      { id: "viewer", label: "Loading 3D viewer", state: viewer, detail: viewerDetail },
    ];
  }, [status, result, fetchError, viewerStatus, viewerError]);

  const showStages = status === "working" || result != null;
  const isFailure =
    result &&
    (result.stage === "authoring-failed" || result.stage === "generation-failed" || result.stage === "validation-failed");
  const canCustomize = result?.stage === "matched-existing-artifact" && viewerStatus === "loaded";

  return (
    <div className="min-h-dvh bg-[var(--background)] text-[var(--foreground)]">
      <SiteHeader generateActive />

      <main className="mx-auto max-w-3xl px-6 pb-24 pt-16 sm:px-8">
        <section className="text-center">
          <h1 className="font-display text-[34px] italic leading-tight tracking-tight sm:text-[42px]">
            Create From Reference
          </h1>
          <p className="mx-auto mt-3 max-w-lg text-[14px] leading-relaxed text-[var(--secondary)]">
            Turn a product image into a customizable 3D model.
          </p>
        </section>

        <section className="mt-12 border border-[var(--border)] bg-[var(--panel-bg)] p-6 sm:p-8">
          <ImageDropzone
            onFileSelected={(f) => {
              setFile(f);
              setResult(null);
              setStatus("idle");
              setFetchError(null);
            }}
            onValidationError={setValidationError}
          />

          {validationError && <p className="mt-4 text-[12.5px] text-red-600">{validationError}</p>}

          <div className="mt-6 flex flex-col items-center gap-2">
            <button
              type="button"
              disabled={!file || status === "working"}
              onClick={handleGenerate}
              className="border border-[var(--foreground)] px-8 py-3 text-[11.5px] font-semibold uppercase tracking-[0.16em] text-[var(--foreground)] transition-colors hover:bg-[var(--foreground)] hover:text-[var(--panel-bg)] disabled:cursor-not-allowed disabled:border-[var(--border)] disabled:text-[var(--secondary)] disabled:hover:bg-transparent disabled:hover:text-[var(--secondary)]"
            >
              {status === "working" ? "Generating…" : isFailure ? "Retry Generation" : "Generate 3D"}
            </button>
            {status === "working" && (
              <p className="text-[11px] text-[var(--secondary)]">
                This can take up to a minute — a vision model is analyzing the reference and authoring the 3D structure.
              </p>
            )}
          </div>

          {fetchError && (
            <div className="mt-6 border border-red-200 bg-red-50 px-4 py-3">
              <p className="text-[12.5px] font-medium text-red-700">Generation request failed</p>
              <p className="mt-1 text-[12px] text-red-600">{fetchError}</p>
            </div>
          )}

          {showStages && !fetchError && (
            <div className="mt-8 border-t border-[var(--border)] pt-6">
              <p className="text-[10.5px] font-semibold uppercase tracking-[0.16em] text-[var(--secondary)]">
                Reference Uploaded
              </p>
              <div className="mt-4">
                <GenerationStages stages={stages} />
              </div>

              {result?.authoringLog && result.authoringLog.length > 0 && (
                <details className="mt-4 text-[11px]">
                  <summary className="cursor-pointer font-medium text-[var(--secondary)]">
                    Authoring attempt log ({result.authoringLog.length})
                  </summary>
                  <div className="mt-2 space-y-2">
                    {result.authoringLog.map((entry) => (
                      <pre key={entry.attempt} className="overflow-x-auto rounded bg-black/5 p-2">
                        {`attempt ${entry.attempt} — ${entry.outcome}\n${entry.validatorOutput}`}
                      </pre>
                    ))}
                  </div>
                </details>
              )}

              {result?.stage === "awaiting-agent-authoring" && (
                <div className="mt-6 border border-[var(--border)] bg-[var(--background)] px-4 py-3.5">
                  <p className="text-[12.5px] leading-relaxed text-[var(--foreground)]">
                    Reference analysis complete. This image requires agent authoring before a final
                    ObjectSculptSpec can be generated.
                  </p>
                  <p className="mt-2 text-[11.5px] leading-relaxed text-[var(--secondary)]">{result.message}</p>
                </div>
              )}

              {isFailure && (
                <div className="mt-6 border border-red-200 bg-red-50 px-4 py-3.5">
                  <p className="text-[12.5px] font-medium text-red-700">Generation did not complete</p>
                  <p className="mt-1 text-[12px] leading-relaxed text-red-600">{result?.message}</p>
                </div>
              )}

              {result?.stage === "matched-existing-artifact" && result.artifact && (
                <div className="mt-6">
                  <p className="text-[11px] text-[var(--secondary)]">
                    model: <span className="font-mono">{result.artifact.modelPath}</span>
                  </p>
                  <div className="mt-4">
                    <GeneratedArtifactPreview slug={result.slug} onStatusChange={handleViewerStatus} />
                  </div>

                  {canCustomize && (
                    <div className="mt-6 flex justify-center">
                      <Link
                        href={`/?product=${result.slug}`}
                        className="border border-[var(--foreground)] bg-[var(--foreground)] px-8 py-3 text-[11.5px] font-semibold uppercase tracking-[0.16em] text-[var(--panel-bg)] transition-opacity hover:opacity-85"
                      >
                        Customize This Design
                      </Link>
                    </div>
                  )}
                </div>
              )}

              {result?.stage === "generated" && result.generatedModel && (
                <div className="mt-6">
                  <p className="text-[11px] text-[var(--secondary)]">
                    model: <span className="font-mono">{result.generatedModel.modelPath}</span>
                  </p>
                  <p className="mt-1 text-[11px] text-[var(--secondary)]">
                    A new spec and model were generated from your upload — this is not the bundled demo artifact.
                  </p>
                  <div className="mt-4">
                    <DynamicModelViewer
                      compiledJs={result.generatedModel.compiledJs}
                      factoryExportName={result.generatedModel.factoryExportName}
                      onStatusChange={handleViewerStatus}
                    />
                  </div>
                </div>
              )}
            </div>
          )}
        </section>

        <section className="mt-20 grid grid-cols-1 gap-8 sm:grid-cols-2 sm:gap-10 lg:grid-cols-4">
          {HOW_IT_WORKS.map((step) => (
            <div key={step.n}>
              <p className="text-[11px] font-semibold tracking-[0.2em] text-[var(--secondary)]">{step.n}</p>
              <p className="mt-2 text-[12.5px] font-semibold uppercase tracking-[0.14em] text-[var(--foreground)]">
                {step.title}
              </p>
              <p className="mt-2 text-[13px] leading-relaxed text-[var(--secondary)]">{step.body}</p>
            </div>
          ))}
        </section>
      </main>
    </div>
  );
}
