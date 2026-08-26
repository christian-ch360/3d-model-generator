"use client";

import { useEffect, useState } from "react";
import * as THREE from "three";
import { GeneratedModelViewer } from "./GeneratedModelViewer";

interface HullMeshViewerProps {
  /** Path relative to generated-products/, e.g. result.smoothing.smoothedMeshPath. */
  meshPath: string;
  onStatusChange?: (status: "loading" | "loaded" | "error", message?: string) => void;
}

interface RawMesh {
  vertices: [number, number, number][];
  indices: number[];
}

/**
 * Phase 7: renders the real carved-and-smoothed visual-hull mesh (Phase 4/6
 * output) in the same small standalone R3F scene GeneratedModelViewer
 * already provides. Unlike the legacy LLM pipeline's DynamicModelViewer,
 * there's no generated TypeScript to transpile/eval here -- the mesh is
 * plain {vertices, indices} JSON this pipeline produced end-to-end itself,
 * so it's built directly into a THREE.BufferGeometry client-side.
 *
 * Material is a flat, uncolored matte gray -- this pipeline has not
 * determined the object's real material/color from the photos (that isn't
 * built yet), so showing anything else would overstate what's known.
 */
export function HullMeshViewer({ meshPath, onStatusChange }: HullMeshViewerProps) {
  const [createModel, setCreateModel] = useState<(() => THREE.Group) | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;

    // Deferred to a microtask (not called synchronously in the effect body)
    // so this doesn't trigger a same-tick cascading render.
    Promise.resolve().then(() => {
      if (cancelled) return;
      onStatusChange?.("loading");
      setCreateModel(null);
      setError(null);
    });

    fetch(`/api/products/generate/preview/${meshPath}`)
      .then((res) => {
        if (!res.ok) throw new Error(`Failed to fetch mesh (status ${res.status}).`);
        return res.json() as Promise<RawMesh>;
      })
      .then((mesh) => {
        if (cancelled) return;
        if (!Array.isArray(mesh.vertices) || !Array.isArray(mesh.indices)) {
          throw new Error("Mesh response is missing vertices/indices.");
        }
        const factory = () => {
          const geometry = new THREE.BufferGeometry();
          const positions = new Float32Array(mesh.vertices.flat());
          geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
          geometry.setIndex(mesh.indices);
          geometry.computeVertexNormals();

          const material = new THREE.MeshStandardMaterial({ color: 0x9a958c, roughness: 0.85, metalness: 0.02 });
          const meshObject = new THREE.Mesh(geometry, material);
          meshObject.castShadow = true;
          meshObject.receiveShadow = true;

          const group = new THREE.Group();
          group.add(meshObject);
          return group;
        };
        setCreateModel(() => factory);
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
  }, [meshPath, onStatusChange]);

  if (error) {
    return <p className="text-sm text-red-600">{error}</p>;
  }
  if (!createModel) {
    return <p className="text-sm text-[var(--secondary)]">Loading carved mesh…</p>;
  }
  return <GeneratedModelViewer createModel={createModel} />;
}
