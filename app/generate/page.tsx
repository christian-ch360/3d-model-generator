"use client";

import { useCallback, useMemo, useState } from "react";
import { SiteHeader } from "@/components/site/SiteHeader";
import { ViewSlotUpload } from "@/components/product-generation/ViewSlotUpload";
import { HullMeshViewer } from "@/components/product-generation/HullMeshViewer";
import { GenerationStages, type Stage, type StageState } from "@/components/product-generation/GenerationStages";
import { ALL_VIEW_SLOTS, REQUIRED_VIEW_SLOTS } from "@/types/generation";
import type { MultiViewGenerationResult, ViewSlot } from "@/types/generation";

type ViewerStatus = "idle" | "loading" | "loaded" | "error";

const VIEW_LABELS: Record<ViewSlot, string> = {
  front: "Front",
  back: "Back",
  left: "Left",
  right: "Right",
  top: "Top",
  bottom: "Bottom",
};

const HOW_IT_WORKS = [
  { n: "01", title: "Capture", body: "Photograph the product from four required angles, plus top/bottom for accuracy." },
  { n: "02", title: "Reconstruct", body: "Deterministic computer vision extracts silhouettes and aligns the views." },
  { n: "03", title: "Build", body: "A procedural mesh is generated from the reconstructed geometry." },
  { n: "04", title: "Customize", body: "The resulting model can be customized inside TOTE&CARRY." },
] as const;

type Status = "idle" | "working" | "done" | "error";

export default function GeneratePage() {
  const [files, setFiles] = useState<Partial<Record<ViewSlot, File>>>({});
  const [slotErrors, setSlotErrors] = useState<Partial<Record<ViewSlot, string | null>>>({});
  const [status, setStatus] = useState<Status>("idle");
  const [result, setResult] = useState<MultiViewGenerationResult | null>(null);
  const [fetchError, setFetchError] = useState<string | null>(null);
  const [viewerStatus, setViewerStatus] = useState<ViewerStatus>("idle");
  const [viewerError, setViewerError] = useState<string | null>(null);
  // Phase 16/17: isolated A/B experiments against the Phase 15 control --
  // "phase15_symmetric" (the default) reproduces Phase 15 exactly.
  const [assemblyMode, setAssemblyMode] = useState<
    "phase15_symmetric" | "phase16_confidence_gated" | "phase17_handle_evidence"
  >("phase15_symmetric");

  const providedRequiredCount = REQUIRED_VIEW_SLOTS.filter((slot) => files[slot]).length;
  const canBuild = providedRequiredCount === REQUIRED_VIEW_SLOTS.length;

  const handleViewerStatus = useCallback((next: "loading" | "loaded" | "error", message?: string) => {
    setViewerStatus(next);
    setViewerError(message ?? null);
  }, []);

  function setFileForSlot(slot: ViewSlot, file: File | null) {
    setFiles((prev) => {
      const next = { ...prev };
      if (file) next[slot] = file;
      else delete next[slot];
      return next;
    });
    setResult(null);
    setStatus("idle");
    setFetchError(null);
    setViewerStatus("idle");
    setViewerError(null);
  }

  async function handleBuild() {
    if (!canBuild) return;
    setStatus("working");
    setFetchError(null);
    setResult(null);
    setViewerStatus("idle");
    setViewerError(null);
    try {
      const formData = new FormData();
      for (const slot of ALL_VIEW_SLOTS) {
        const file = files[slot];
        if (file) formData.set(slot, file);
      }
      if (assemblyMode !== "phase15_symmetric") formData.set("assemblyMode", assemblyMode);
      const res = await fetch("/api/products/generate", { method: "POST", body: formData });
      if (!res.ok) {
        const body = await res.json().catch(() => null);
        throw new Error(body?.message || `Request failed with status ${res.status}.`);
      }
      const json = (await res.json()) as MultiViewGenerationResult;
      setResult(json);
      setStatus("done");
    } catch (err) {
      setFetchError(err instanceof Error ? err.message : String(err));
      setStatus("error");
    }
  }

  const stages: Stage[] = useMemo(() => {
    let selected: StageState = "pending";
    if (canBuild) selected = "done";
    else if (providedRequiredCount > 0) selected = "active";

    // Rather than enumerating every terminal stage name at each checklist
    // step, use the presence of the field that step's phase produces --
    // it's automatically correct as later phases add more stages.
    const reachedValidation = !!result && result.stage !== "awaiting-views" && result.stage !== "views-rejected";
    const reachedAlignment = !!result?.alignment;
    const reachedHull = !!result?.hull;

    let validated: StageState = "pending";
    let validatedDetail: string | undefined;
    if (status === "working") validated = "active";
    else if (reachedValidation) validated = "done";
    else if (result?.stage === "views-rejected") {
      validated = "failed";
      const rejected = REQUIRED_VIEW_SLOTS.filter((slot) => result.views[slot] && !result.views[slot]!.admitted);
      validatedDetail = `${rejected.map((slot) => VIEW_LABELS[slot]).join(", ")} rejected -- see details below.`;
    }

    let silhouettes: StageState = "pending";
    let silhouettesDetail: string | undefined;
    if (reachedAlignment) silhouettes = "done";
    else if (result?.stage === "silhouette-extraction-failed") {
      silhouettes = "failed";
      silhouettesDetail = result.message;
    } else if (status === "working") silhouettes = "active";

    let aligned: StageState = "pending";
    let alignedDetail: string | undefined;
    if (reachedAlignment) aligned = "done";
    else if (result?.stage === "alignment-failed") {
      aligned = "failed";
      alignedDetail = result.message;
    } else if (status === "working") aligned = "active";

    let hullCarved: StageState = "pending";
    let hullCarvedDetail: string | undefined;
    if (reachedHull) hullCarved = "done";
    else if (result?.stage === "hull-carve-failed") {
      hullCarved = "failed";
      hullCarvedDetail = result.message;
    } else if (status === "working") hullCarved = "active";

    const reachedMeshRepair = !!result?.meshRepair;
    const reachedMeshValidation = !!result?.meshValidation;

    let componentsDetected: StageState = "pending";
    let componentsDetectedDetail: string | undefined;
    if (reachedMeshRepair || result?.stage === "mesh-repair-failed") componentsDetected = "done";
    else if (result?.stage === "component-detection-failed") {
      componentsDetected = "failed";
      componentsDetectedDetail = result.message;
    } else if (status === "working") componentsDetected = "active";

    let meshRepaired: StageState = "pending";
    let meshRepairedDetail: string | undefined;
    if (reachedMeshValidation || result?.stage === "mesh-validation-failed") meshRepaired = "done";
    else if (result?.stage === "mesh-repair-failed") {
      meshRepaired = "failed";
      meshRepairedDetail = result.message;
    } else if (status === "working") meshRepaired = "active";

    let meshValidated: StageState = "pending";
    let meshValidatedDetail: string | undefined;
    if (result?.stage === "mesh-smoothed" || result?.stage === "smoothing-failed") meshValidated = "done";
    else if (result?.stage === "mesh-validation-failed" || result?.stage === "mesh-invalid") {
      meshValidated = "failed";
      meshValidatedDetail = result.message;
    } else if (status === "working") meshValidated = "active";

    let smoothed: StageState = "pending";
    let smoothedDetail: string | undefined;
    if (result?.stage === "mesh-smoothed") smoothed = "done";
    else if (result?.stage === "smoothing-failed") {
      smoothed = "failed";
      smoothedDetail = result.message;
    } else if (status === "working") smoothed = "active";

    let viewer: StageState = "pending";
    let viewerDetail: string | undefined;
    if (result?.stage === "mesh-smoothed") {
      if (viewerStatus === "loading" || viewerStatus === "idle") viewer = "active";
      else if (viewerStatus === "loaded") viewer = "done";
      else if (viewerStatus === "error") {
        viewer = "failed";
        viewerDetail = viewerError ?? "The carved mesh failed to load in the viewer.";
      }
    }

    return [
      { id: "selected", label: "Required views selected", state: selected },
      { id: "validated", label: "Required views validated", state: validated, detail: validatedDetail },
      { id: "silhouettes", label: "Image silhouettes extracted", state: silhouettes, detail: silhouettesDetail },
      { id: "aligned", label: "Multi-view geometry calculated", state: aligned, detail: alignedDetail },
      { id: "hull", label: "3D structure carved", state: hullCarved, detail: hullCarvedDetail },
      { id: "components", label: "Structural components detected", state: componentsDetected, detail: componentsDetectedDetail },
      { id: "mesh-repaired", label: "Mesh repaired", state: meshRepaired, detail: meshRepairedDetail },
      { id: "mesh-valid", label: "Mesh validated", state: meshValidated, detail: meshValidatedDetail },
      { id: "smoothed", label: "Mesh smoothed", state: smoothed, detail: smoothedDetail },
      { id: "viewer", label: "Loading 3D viewer", state: viewer, detail: viewerDetail },
    ];
  }, [canBuild, providedRequiredCount, status, result, viewerStatus, viewerError]);

  const showStages = status === "working" || result != null;

  return (
    <div className="min-h-dvh bg-[var(--background)] text-[var(--foreground)]">
      <SiteHeader generateActive />

      <main className="mx-auto max-w-3xl px-6 pb-24 pt-16 sm:px-8">
        <section className="text-center">
          <h1 className="font-display text-[34px] italic leading-tight tracking-tight sm:text-[42px]">
            Create From Reference
          </h1>
          <p className="mx-auto mt-3 max-w-lg text-[14px] leading-relaxed text-[var(--secondary)]">
            Upload front, back, left, and right views of a product to build a customizable 3D model. Top and
            bottom views improve accuracy but aren&apos;t required.
          </p>
        </section>

        <section className="mt-12 border border-[var(--border)] bg-[var(--panel-bg)] p-6 sm:p-8">
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-3">
            {ALL_VIEW_SLOTS.map((slot) => (
              <ViewSlotUpload
                key={slot}
                slot={slot}
                label={VIEW_LABELS[slot]}
                required={REQUIRED_VIEW_SLOTS.includes(slot)}
                file={files[slot] ?? null}
                error={slotErrors[slot] ?? null}
                onFileSelected={(file) => setFileForSlot(slot, file)}
                onValidationError={(message) => setSlotErrors((prev) => ({ ...prev, [slot]: message }))}
              />
            ))}
          </div>

          <div className="mt-6 flex flex-col items-center gap-2">
            <label className="flex items-center gap-2 text-[11px] text-[var(--secondary)]">
              Assembly mode (experimental):
              <select
                value={assemblyMode}
                onChange={(e) => setAssemblyMode(e.target.value as typeof assemblyMode)}
                className="border border-[var(--border)] bg-[var(--background)] px-1 py-0.5 text-[11px]"
              >
                <option value="phase15_symmetric">Phase 15 (default)</option>
                <option value="phase16_confidence_gated">Phase 16: confidence-gated asymmetric assembly</option>
                <option value="phase17_handle_evidence">Phase 17: handle material evidence recovery</option>
              </select>
            </label>
            <button
              type="button"
              disabled={!canBuild || status === "working"}
              onClick={handleBuild}
              className="border border-[var(--foreground)] px-8 py-3 text-[11.5px] font-semibold uppercase tracking-[0.16em] text-[var(--foreground)] transition-colors hover:bg-[var(--foreground)] hover:text-[var(--panel-bg)] disabled:cursor-not-allowed disabled:border-[var(--border)] disabled:text-[var(--secondary)] disabled:hover:bg-transparent disabled:hover:text-[var(--secondary)]"
            >
              {status === "working" ? "Validating…" : "Build 3D Model"}
            </button>
            {!canBuild && (
              <p className="text-[11px] text-[var(--secondary)]">
                {REQUIRED_VIEW_SLOTS.length - providedRequiredCount} more required view(s) needed (front, back, left, right).
              </p>
            )}
            {status === "working" && (
              <p className="text-[11px] text-[var(--secondary)]">
                Checking each uploaded view against the deterministic reference-admission gate.
              </p>
            )}
          </div>

          {fetchError && (
            <div className="mt-6 border border-red-200 bg-red-50 px-4 py-3">
              <p className="text-[12.5px] font-medium text-red-700">Request failed</p>
              <p className="mt-1 text-[12px] text-red-600">{fetchError}</p>
            </div>
          )}

          {showStages && !fetchError && (
            <div className="mt-8 border-t border-[var(--border)] pt-6">
              <p className="text-[10.5px] font-semibold uppercase tracking-[0.16em] text-[var(--secondary)]">
                Ingestion
              </p>
              <div className="mt-4">
                <GenerationStages stages={stages} />
              </div>

              {result?.stage === "views-rejected" && (
                <div className="mt-6 space-y-2">
                  {REQUIRED_VIEW_SLOTS.filter((slot) => result.views[slot] && !result.views[slot]!.admitted).map((slot) => (
                    <div key={slot} className="border border-red-200 bg-red-50 px-4 py-3">
                      <p className="text-[12.5px] font-medium text-red-700">{VIEW_LABELS[slot]} view rejected</p>
                      <ul className="mt-1 list-disc pl-4 text-[12px] leading-relaxed text-red-600">
                        {result.views[slot]!.reasons.map((reason, i) => (
                          <li key={i}>{reason}</li>
                        ))}
                      </ul>
                    </div>
                  ))}
                </div>
              )}

              {result?.stage === "silhouette-extraction-failed" && (
                <div className="mt-6 border border-red-200 bg-red-50 px-4 py-3.5">
                  <p className="text-[12.5px] font-medium text-red-700">Silhouette extraction failed</p>
                  <p className="mt-1 text-[12px] leading-relaxed text-red-600">{result.message}</p>
                </div>
              )}

              {result && result.stage !== "views-rejected" && result.stage !== "silhouette-extraction-failed" && (
                <div className="mt-6 grid grid-cols-2 gap-3 sm:grid-cols-3">
                  {result.viewsProvided.map((slot) => {
                    const silhouette = result.views[slot]?.silhouette;
                    if (!silhouette) return null;
                    const componentCount = result.views[slot]?.componentCandidates?.length ?? 0;
                    return (
                      <div key={slot} className="border border-[var(--border)] p-2">
                        {/* eslint-disable-next-line @next/next/no-img-element */}
                        <img
                          src={`/api/products/generate/preview/${silhouette.previewPath}`}
                          alt={`${VIEW_LABELS[slot]} silhouette`}
                          className="aspect-square w-full bg-white object-contain"
                        />
                        <p className="mt-1.5 text-[10px] font-medium uppercase tracking-[0.1em] text-[var(--foreground)]">
                          {VIEW_LABELS[slot]}
                        </p>
                        <p className="text-[9.5px] text-[var(--secondary)]">
                          coverage {(silhouette.foregroundCoverage * 100).toFixed(1)}% · aspect{" "}
                          {silhouette.aspectRatio.toFixed(2)}
                        </p>
                        {componentCount > 0 && (
                          <p className="text-[9.5px] text-[var(--secondary)]">
                            {componentCount} structural candidate{componentCount === 1 ? "" : "s"}
                          </p>
                        )}
                      </div>
                    );
                  })}
                </div>
              )}

              {result?.stage === "alignment-failed" && (
                <div className="mt-4 border border-red-200 bg-red-50 px-4 py-3.5">
                  <p className="text-[12.5px] font-medium text-red-700">View alignment failed</p>
                  <p className="mt-1 text-[12px] leading-relaxed text-red-600">{result.message}</p>
                </div>
              )}

              {result?.alignment && (
                <div className="mt-4">
                  <div className="border border-[var(--border)] bg-[var(--background)] px-4 py-3.5">
                    <p className="text-[12.5px] leading-relaxed text-[var(--foreground)]">
                      Estimated relative dimensions -- width {result.alignment.dimensions.width.toFixed(2)}, height{" "}
                      {result.alignment.dimensions.height.toFixed(2)}, depth {result.alignment.dimensions.depth.toFixed(2)}{" "}
                      (largest axis normalized to 1.0).
                    </p>
                  </div>

                  {result.alignment.warnings.length > 0 && (
                    <div className="mt-3 border border-amber-200 bg-amber-50 px-4 py-3">
                      <p className="text-[12px] font-medium text-amber-800">Alignment consistency warnings</p>
                      <ul className="mt-1 list-disc pl-4 text-[11.5px] leading-relaxed text-amber-700">
                        {result.alignment.warnings.map((warning, i) => (
                          <li key={i}>{warning}</li>
                        ))}
                      </ul>
                    </div>
                  )}
                </div>
              )}

              {result?.stage === "hull-carve-failed" && (
                <div className="mt-4 border border-red-200 bg-red-50 px-4 py-3.5">
                  <p className="text-[12.5px] font-medium text-red-700">Visual-hull carving failed</p>
                  <p className="mt-1 text-[12px] leading-relaxed text-red-600">{result.message}</p>
                </div>
              )}

              {result?.hull && (
                <div className="mt-4 border border-[var(--border)] bg-[var(--background)] px-4 py-3.5">
                  <p className="text-[12.5px] leading-relaxed text-[var(--foreground)]">
                    Visual hull carved from {result.hull.viewAxes.join(" + ")} views: {result.hull.triangleCount}{" "}
                    triangles, {(result.hull.occupiedFraction * 100).toFixed(1)}% of the {result.hull.resolution}³
                    voxel grid occupied.
                    {result.hull.assemblyMode === "phase16_confidence_gated" && (
                      <> Assembly mode: Phase 16 (confidence-gated asymmetric).</>
                    )}
                  </p>
                  {result.hull.components?.some((c) => (c as { asymmetryDiagnostics?: unknown }).asymmetryDiagnostics) && (
                    <ul className="mt-2 space-y-0.5 text-[11px] leading-relaxed text-[var(--secondary)]">
                      {result.hull.components
                        .filter((c) => (c as { asymmetryDiagnostics?: unknown }).asymmetryDiagnostics)
                        .map((c, i) => {
                          const diag = (c as unknown as { asymmetryDiagnostics: Record<string, unknown> }).asymmetryDiagnostics;
                          return (
                            <li key={i}>
                              {String(diag.feature)}: gate={String(diag.asymmetryGate)}, front={String(diag.frontMeasurement)}
                              (conf {String(diag.frontConfidence)}), back={String(diag.backMeasurement)} (conf{" "}
                              {String(diag.backConfidence)}), disagreement={String(diag.normalizedDisagreement)}, final=
                              {String(diag.finalValue)}
                            </li>
                          );
                        })}
                    </ul>
                  )}
                  {result.hull.limitations.length > 0 && (
                    <ul className="mt-2 list-disc pl-4 text-[11px] leading-relaxed text-[var(--secondary)]">
                      {result.hull.limitations.map((note, i) => (
                        <li key={i}>{note}</li>
                      ))}
                    </ul>
                  )}
                  {result.hull.fusion && (
                    <ul className="mt-2 space-y-0.5 text-[11px] leading-relaxed text-[var(--secondary)]">
                      {Object.entries(result.hull.fusion).map(([axis, diag]) => (
                        <li key={axis}>
                          {axis}:{" "}
                          {diag.fused
                            ? `fused opposing views (${diag.secondaryTransform}, IoU ${diag.iou?.toFixed(2)})`
                            : "single view only, no opposing view to fuse"}
                        </li>
                      ))}
                    </ul>
                  )}
                </div>
              )}

              {result?.stage === "component-detection-failed" && (
                <div className="mt-4 border border-red-200 bg-red-50 px-4 py-3.5">
                  <p className="text-[12.5px] font-medium text-red-700">Structural component detection failed</p>
                  <p className="mt-1 text-[12px] leading-relaxed text-red-600">{result.message}</p>
                </div>
              )}

              {result?.stage === "mesh-repair-failed" && (
                <div className="mt-4 border border-red-200 bg-red-50 px-4 py-3.5">
                  <p className="text-[12.5px] font-medium text-red-700">Mesh repair failed</p>
                  <p className="mt-1 text-[12px] leading-relaxed text-red-600">{result.message}</p>
                </div>
              )}

              {result?.meshRepair && (
                <div className="mt-4 border border-[var(--border)] bg-[var(--background)] px-4 py-3.5">
                  <p className="text-[12.5px] leading-relaxed text-[var(--foreground)]">
                    Mesh hygiene: {result.meshRepair.degenerateTrianglesRemoved} degenerate,{" "}
                    {result.meshRepair.duplicateFacesRemoved} duplicate face(s) removed;{" "}
                    {result.meshRepair.windingFlips} winding flip(s); {result.meshRepair.triangleCountBefore} →{" "}
                    {result.meshRepair.triangleCountAfter} triangles.
                  </p>
                </div>
              )}

              {(result?.stage === "mesh-validation-failed" || result?.stage === "mesh-invalid") && (
                <div className="mt-4 border border-red-200 bg-red-50 px-4 py-3.5">
                  <p className="text-[12.5px] font-medium text-red-700">
                    {result.stage === "mesh-invalid" ? "Mesh failed validation" : "Mesh validation failed"}
                  </p>
                  <p className="mt-1 text-[12px] leading-relaxed text-red-600">{result.message}</p>
                </div>
              )}

              {/* This panel is the "validation passed" indicator, so it must only ever render when the
                  mesh genuinely passed both checks -- never merely because a meshValidation record
                  exists, since one exists on the "mesh-invalid" failure response too (with the specific
                  failing numbers), and showing both panels at once contradicted each other. */}
              {result?.meshValidation && result.meshValidation.watertight && !result.meshValidation.selfIntersecting && (
                <div className="mt-4 border border-[var(--border)] bg-[var(--background)] px-4 py-3.5">
                  <p className="text-[12.5px] leading-relaxed text-[var(--foreground)]">
                    Mesh validated: watertight, no self-intersection ({result.meshValidation.sampledVertexCount}{" "}
                    vertices sampled).
                  </p>
                </div>
              )}

              {/* Reconstruction fidelity is a SEPARATE measurement from mesh validity above --
                  it can be low even though the mesh validated cleanly (validity says the geometry
                  is well-formed; this says whether it looks like the photographed product). It
                  must never be styled or worded as a pass/fail gate the way the validity panel is. */}
              {result?.reconstructionFidelity && (
                <div className="mt-4 border border-[var(--border)] bg-[var(--background)] px-4 py-3.5">
                  <p className="text-[12.5px] font-medium text-[var(--foreground)]">
                    Reconstruction fidelity: {result.reconstructionFidelity.compositeScore}/100
                  </p>
                  <p className="mt-1 text-[11.5px] leading-relaxed text-[var(--secondary)]">
                    Separate from mesh validity above -- measures how closely the model matches the
                    supplied photographs, not whether the geometry is well-formed.
                  </p>
                  <ul className="mt-2 space-y-0.5 text-[11.5px] leading-relaxed text-[var(--secondary)]">
                    <li>Silhouette match: {(result.reconstructionFidelity.silhouetteFidelity.meanIoU * 100).toFixed(1)}%</li>
                    <li>Proportions: {(result.reconstructionFidelity.proportionFidelity.score * 100).toFixed(1)}%</li>
                    <li>
                      Component recovery: {(result.reconstructionFidelity.componentRecovery.score * 100).toFixed(1)}% (
                      {result.reconstructionFidelity.componentRecovery.bridged.length}/
                      {result.reconstructionFidelity.componentRecovery.expected.length} found
                      {result.reconstructionFidelity.componentRecovery.missingEntirely.length > 0 &&
                        `, missing: ${result.reconstructionFidelity.componentRecovery.missingEntirely.join(", ")}`}
                      )
                    </li>
                    <li>
                      Surface-feature recovery: {(result.reconstructionFidelity.surfaceFeatureRecovery.score * 100).toFixed(1)}% (
                      {result.reconstructionFidelity.surfaceFeatureRecovery.appliedAsGeometry.length}/
                      {result.reconstructionFidelity.surfaceFeatureRecovery.expected.length} applied as geometry
                      {result.reconstructionFidelity.surfaceFeatureRecovery.missingEntirely.length > 0 &&
                        `, missing: ${result.reconstructionFidelity.surfaceFeatureRecovery.missingEntirely.join(", ")}`}
                      )
                    </li>
                    <li>Multi-view consistency: {(result.reconstructionFidelity.multiViewConsistency.score * 100).toFixed(1)}%</li>
                  </ul>
                  <p className="mt-3 text-[11px] font-medium text-[var(--foreground)]">
                    Component-level detail (not part of the composite score above):
                  </p>
                  <ul className="mt-1 space-y-0.5 text-[11.5px] leading-relaxed text-[var(--secondary)]">
                    <li>
                      Handle: {result.reconstructionFidelity.handleRecovery.reconstructed ? "reconstructed" : "not reconstructed"}
                      {" "}({(result.reconstructionFidelity.handleRecovery.score * 100).toFixed(1)}%
                      {result.reconstructionFidelity.handleRecovery.sourceViews &&
                        result.reconstructionFidelity.handleRecovery.sourceViews.length > 0 &&
                        `, from ${result.reconstructionFidelity.handleRecovery.sourceViews.join("+")}`}
                      )
                    </li>
                    <li>Straps: {(result.reconstructionFidelity.strapRecovery.score * 100).toFixed(1)}%</li>
                    <li>Front structure (zipper/flap seam): {(result.reconstructionFidelity.frontStructureRecovery.score * 100).toFixed(1)}%</li>
                  </ul>
                  <p className="mt-3 text-[11px] font-medium text-[var(--foreground)]">
                    Phase 13: does the built shape match what was measured (not part of the composite score):
                  </p>
                  <ul className="mt-1 space-y-0.5 text-[11.5px] leading-relaxed text-[var(--secondary)]">
                    <li>
                      Handle shape fidelity:{" "}
                      {result.reconstructionFidelity.handleShapeFidelity.score == null
                        ? result.reconstructionFidelity.handleShapeFidelity.reason ?? "n/a"
                        : `${(result.reconstructionFidelity.handleShapeFidelity.score * 100).toFixed(1)}%`}
                    </li>
                    <li>
                      Handle negative-space fidelity:{" "}
                      {result.reconstructionFidelity.handleNegativeSpaceFidelity.score == null
                        ? result.reconstructionFidelity.handleNegativeSpaceFidelity.reason ?? "n/a"
                        : `${(result.reconstructionFidelity.handleNegativeSpaceFidelity.score * 100).toFixed(1)}%`}
                    </li>
                    <li>
                      Strap shape fidelity:{" "}
                      {result.reconstructionFidelity.strapShapeFidelity.score == null
                        ? result.reconstructionFidelity.strapShapeFidelity.reason ?? "n/a"
                        : `${(result.reconstructionFidelity.strapShapeFidelity.score * 100).toFixed(1)}%`}
                    </li>
                    <li>
                      Top structure fidelity:{" "}
                      {result.reconstructionFidelity.topStructureFidelity.score == null
                        ? result.reconstructionFidelity.topStructureFidelity.reason ?? "n/a"
                        : `${(result.reconstructionFidelity.topStructureFidelity.score * 100).toFixed(1)}%`}
                    </li>
                    <li>
                      Handle assembly fidelity (complete system):{" "}
                      {result.reconstructionFidelity.handleAssemblyFidelity.score == null
                        ? result.reconstructionFidelity.handleAssemblyFidelity.reason ?? "n/a"
                        : `${(result.reconstructionFidelity.handleAssemblyFidelity.score * 100).toFixed(1)}%`}
                    </li>
                    <li>
                      Evidence-weighted assembly fidelity (vs. realistically achievable):{" "}
                      {result.reconstructionFidelity.evidenceWeightedAssemblyFidelity.score == null
                        ? result.reconstructionFidelity.evidenceWeightedAssemblyFidelity.reason ?? "n/a"
                        : `${(result.reconstructionFidelity.evidenceWeightedAssemblyFidelity.score * 100).toFixed(1)}%`}
                    </li>
                    <li>
                      Top-resolution gain:{" "}
                      {result.reconstructionFidelity.topResolutionGain.score == null
                        ? result.reconstructionFidelity.topResolutionGain.reason ?? "n/a"
                        : `${(result.reconstructionFidelity.topResolutionGain.score * 100).toFixed(1)}%`}
                    </li>
                    <li>
                      Handle error breakdown (dominant:{" "}
                      {result.reconstructionFidelity.handleContourBreakdown.dominantErrorSource ?? "n/a"}):{" "}
                      {Object.entries(result.reconstructionFidelity.handleContourBreakdown.components)
                        .filter(([, v]) => v != null)
                        .map(([k, v]) => `${k}=${((v as number) * 100).toFixed(0)}%`)
                        .join(", ") || "n/a"}
                    </li>
                  </ul>
                </div>
              )}

              {result?.stage === "smoothing-failed" && (
                <div className="mt-4 border border-red-200 bg-red-50 px-4 py-3.5">
                  <p className="text-[12.5px] font-medium text-red-700">Mesh smoothing failed</p>
                  <p className="mt-1 text-[12px] leading-relaxed text-red-600">{result.message}</p>
                </div>
              )}

              {result?.stage === "mesh-smoothed" && result.smoothing && (
                <div className="mt-4">
                  <div className="border border-[var(--border)] bg-[var(--background)] px-4 py-3.5">
                    <p className="text-[12.5px] leading-relaxed text-[var(--foreground)]">
                      Smoothed with {result.smoothing.iterations} Laplacian iteration(s) --{" "}
                      {(result.smoothing.diagonalShrinkFraction * 100).toFixed(2)}% bounding-diagonal shrink.
                    </p>
                    <p className="mt-2 text-[11.5px] leading-relaxed text-[var(--secondary)]">{result.message}</p>
                  </div>
                  <div className="mt-4">
                    <HullMeshViewer meshPath={result.smoothing.smoothedMeshPath} onStatusChange={handleViewerStatus} />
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
