"use client";

import { useEffect, useState } from "react";
import * as THREE from "three";
import { GeneratedModelViewer } from "./GeneratedModelViewer";

interface GeneratedArtifactPreviewProps {
  slug: string;
  /** Fires once, with the real outcome of the dynamic import + factory call
   * -- not a fixed timer -- so the page's own progress checklist and error
   * panel reflect what actually happened. */
  onStatusChange?: (status: "loading" | "loaded" | "error", message?: string) => void;
}

type ModelModule = { createModel: (options?: Record<string, unknown>) => THREE.Group };

/**
 * Loads the one known, already-agent-authored generated model this MVP
 * ships with (generated-products/backpack-recon-test/model.ts) via a real
 * dynamic import -- not a fetch of served bytes. There is no dynamic
 * job->module registry here on purpose: this proves "a generated factory
 * mounts and rotates in a real R3F scene," not a general loader for
 * arbitrary future jobs (those don't have a compiled module to import yet
 * until an agent session produces one).
 */
export function GeneratedArtifactPreview({ slug, onStatusChange }: GeneratedArtifactPreviewProps) {
  const [modModule, setModModule] = useState<ModelModule | null>(null);
  const [error, setError] = useState<string | null>(null);

  const supported = slug === "backpack-recon-test";
  const unsupportedMessage = supported ? null : `No compiled module to import for job "${slug}" yet.`;

  useEffect(() => {
    if (unsupportedMessage) {
      Promise.resolve().then(() => onStatusChange?.("error", unsupportedMessage));
    }
  }, [unsupportedMessage, onStatusChange]);

  useEffect(() => {
    if (!supported) return;
    let cancelled = false;
    onStatusChange?.("loading");
    import("@/generated-products/backpack-recon-test/model")
      .then((mod) => {
        if (cancelled) return;
        const factory = (mod as Record<string, unknown>)["createStatementBackpackReconstructionModel"];
        if (typeof factory !== "function") {
          const message = "Generated module loaded but does not export the expected factory function.";
          setError(message);
          onStatusChange?.("error", message);
          return;
        }
        setModModule({ createModel: factory as ModelModule["createModel"] });
        onStatusChange?.("loaded");
      })
      .catch((err) => {
        if (cancelled) return;
        const message = err instanceof Error ? err.message : String(err);
        setError(message);
        onStatusChange?.("error", message);
      });
    return () => {
      cancelled = true;
    };
  }, [supported, slug, onStatusChange]);

  if (unsupportedMessage) {
    return <p className="text-sm text-red-600">{unsupportedMessage}</p>;
  }
  if (error) {
    return <p className="text-sm text-red-600">{error}</p>;
  }
  if (!modModule) {
    return <p className="text-sm text-[var(--secondary)]">Loading generated module…</p>;
  }
  return <GeneratedModelViewer createModel={modModule.createModel} />;
}
