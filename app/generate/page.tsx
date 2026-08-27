"use client";

import { useEffect, useRef, useState } from "react";
import { SiteHeader } from "@/components/site/SiteHeader";
import { HullMeshViewer } from "@/components/product-generation/HullMeshViewer";
import { PhotoUpload, type UploadedPhoto } from "@/components/product-generation/PhotoUpload";
import { validateUploadFile } from "@/lib/product-generation/uploadValidation";
import type { MultiViewGenerationResult } from "@/types/generation";

// Phase 22B: the production upload experience is deliberately "upload
// photos -> build 3D model", full stop. Every reconstruction decision
// (which internal pipeline/estimator/calibration mode to use, how to
// reconcile disagreeing views, whether a photo is a front/back/left/
// right/top/bottom shot) is made by the backend -- see classify_views.py
// and depth_calibration.py. None of that belongs on this page; the
// full-control research version of this page lives at
// /debug/reconstruction, unlinked from ordinary navigation.

type Status = "idle" | "working" | "done" | "error";
type ViewerStatus = "idle" | "loading" | "loaded" | "error";

const PROGRESS_MESSAGES = [
  "Analyzing photos…",
  "Identifying product views…",
  "Reconstructing geometry…",
  "Refining proportions…",
  "Generating 3D model…",
] as const;

const GUIDANCE = [
  "Use 4–8 photos",
  "Photograph the entire product",
  "Use different angles",
  "Keep the product well lit",
  "Avoid heavy cropping",
];

let nextPhotoId = 0;

export default function GeneratePage() {
  const [photos, setPhotos] = useState<UploadedPhoto[]>([]);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [status, setStatus] = useState<Status>("idle");
  const [result, setResult] = useState<MultiViewGenerationResult | null>(null);
  const [fetchError, setFetchError] = useState<string | null>(null);
  const [viewerStatus, setViewerStatus] = useState<ViewerStatus>("idle");
  const [progressIndex, setProgressIndex] = useState(0);
  const progressTimer = useRef<ReturnType<typeof setInterval> | null>(null);

  useEffect(() => {
    return () => {
      if (progressTimer.current) clearInterval(progressTimer.current);
      for (const photo of photos) URL.revokeObjectURL(photo.previewUrl);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  function addPhotos(files: File[]) {
    const accepted: UploadedPhoto[] = [];
    let firstProblem: string | null = null;
    for (const file of files) {
      const problem = validateUploadFile(file);
      if (problem) {
        firstProblem = firstProblem ?? problem;
        continue;
      }
      accepted.push({ id: `photo-${nextPhotoId++}`, file, previewUrl: URL.createObjectURL(file) });
    }
    setUploadError(firstProblem);
    if (accepted.length > 0) {
      setPhotos((prev) => [...prev, ...accepted]);
      setResult(null);
      setStatus("idle");
      setFetchError(null);
      setViewerStatus("idle");
    }
  }

  function removePhoto(id: string) {
    setPhotos((prev) => {
      const target = prev.find((p) => p.id === id);
      if (target) URL.revokeObjectURL(target.previewUrl);
      return prev.filter((p) => p.id !== id);
    });
    setResult(null);
    setStatus("idle");
    setFetchError(null);
  }

  async function handleBuild() {
    if (photos.length === 0 || status === "working") return;
    setStatus("working");
    setFetchError(null);
    setResult(null);
    setViewerStatus("idle");
    setProgressIndex(0);
    progressTimer.current = setInterval(() => {
      setProgressIndex((i) => Math.min(i + 1, PROGRESS_MESSAGES.length - 1));
    }, 1800);

    try {
      const formData = new FormData();
      for (const photo of photos) formData.append("photos", photo.file);
      const res = await fetch("/api/products/generate", { method: "POST", body: formData });
      if (!res.ok) {
        const body = await res.json().catch(() => null);
        throw new Error(body?.message || `Request failed with status ${res.status}.`);
      }
      const json = (await res.json()) as MultiViewGenerationResult;
      setResult(json);
      setStatus(json.stage === "mesh-smoothed" ? "done" : "error");
    } catch (err) {
      setFetchError(err instanceof Error ? err.message : String(err));
      setStatus("error");
    } finally {
      if (progressTimer.current) {
        clearInterval(progressTimer.current);
        progressTimer.current = null;
      }
    }
  }

  // Plain-language outcome messaging (Task 5/13): never surface a raw
  // backend stage name or technical reason on this page. "awaiting-views"
  // (not enough usable photos yet) and, since Phase 28, "insufficient-
  // trustworthy-evidence" (enough photos, but the backend couldn't trust
  // what they show -- see route.ts's own evidence-quality gate) both
  // already carry a plain-language message from the backend; every other
  // non-success stage collapses to one friendly, generic message -- the
  // specific technical reason is still in `result`/the network response
  // for anyone debugging, just never rendered here.
  const friendlyErrorMessage =
    (result?.stage === "awaiting-views" || result?.stage === "insufficient-trustworthy-evidence") && result.message
      ? result.message
      : "We couldn't build a 3D model from these photos. Try uploading a few more clear, well-lit photos that show the whole product from different angles.";

  const showResult = status === "done" && result?.stage === "mesh-smoothed" && result.smoothing;
  const showProblem = status === "error" || fetchError;

  return (
    <div className="min-h-dvh bg-[var(--background)] text-[var(--foreground)]">
      <SiteHeader generateActive />

      <main className="mx-auto max-w-3xl px-6 pb-24 pt-16 sm:px-8">
        <section className="text-center">
          <h1 className="font-display text-[34px] italic leading-tight tracking-tight sm:text-[42px]">
            Upload Product Photos
          </h1>
          <p className="mx-auto mt-3 max-w-lg text-[14px] leading-relaxed text-[var(--secondary)]">
            Upload photos of the product from a few different angles, then build a 3D model.
          </p>
        </section>

        <section className="mt-12 border border-[var(--border)] bg-[var(--panel-bg)] p-6 sm:p-8">
          <PhotoUpload
            photos={photos}
            onAdd={addPhotos}
            onRemove={removePhoto}
            error={uploadError}
            disabled={status === "working"}
          />

          <div className="mt-6 flex flex-col items-center gap-2">
            <button
              type="button"
              disabled={photos.length === 0 || status === "working"}
              onClick={handleBuild}
              className="border border-[var(--foreground)] px-8 py-3 text-[11.5px] font-semibold uppercase tracking-[0.16em] text-[var(--foreground)] transition-colors hover:bg-[var(--foreground)] hover:text-[var(--panel-bg)] disabled:cursor-not-allowed disabled:border-[var(--border)] disabled:text-[var(--secondary)] disabled:hover:bg-transparent disabled:hover:text-[var(--secondary)]"
            >
              {status === "working" ? "Building…" : "Build 3D Model"}
            </button>

            {status === "working" && (
              <p className="text-[12px] text-[var(--secondary)]" aria-live="polite">
                {PROGRESS_MESSAGES[progressIndex]}
              </p>
            )}
          </div>

          {showProblem && (
            <div className="mt-6 border border-red-200 bg-red-50 px-4 py-3.5">
              <p className="text-[12.5px] leading-relaxed text-red-700">
                {fetchError ? "Something went wrong. Please try again." : friendlyErrorMessage}
              </p>
            </div>
          )}

          {showResult && (
            <div className="mt-8 border-t border-[var(--border)] pt-6">
              <p className="text-[12.5px] font-medium text-[var(--foreground)]">Your 3D model is ready.</p>
              <div className="mt-4">
                <HullMeshViewer
                  meshPath={result!.smoothing!.smoothedMeshPath}
                  onStatusChange={(next) => setViewerStatus(next)}
                />
              </div>
              {viewerStatus === "loading" && (
                <p className="mt-2 text-[11.5px] text-[var(--secondary)]">Loading model…</p>
              )}
            </div>
          )}
        </section>

        <section className="mx-auto mt-8 max-w-lg">
          <p className="text-[11px] font-semibold uppercase tracking-[0.16em] text-[var(--secondary)]">
            Best results
          </p>
          <ul className="mt-2 space-y-1 text-[13px] leading-relaxed text-[var(--secondary)]">
            {GUIDANCE.map((tip) => (
              <li key={tip}>• {tip}</li>
            ))}
          </ul>
        </section>
      </main>
    </div>
  );
}
