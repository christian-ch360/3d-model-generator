"use client";

import { useEffect, useState } from "react";
import * as THREE from "three";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import { EffectComposer } from "three/examples/jsm/postprocessing/EffectComposer.js";
import { RenderPass } from "three/examples/jsm/postprocessing/RenderPass.js";
import { BokehPass } from "three/examples/jsm/postprocessing/BokehPass.js";
import { UnrealBloomPass } from "three/examples/jsm/postprocessing/UnrealBloomPass.js";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { GeneratedModelViewer } from "./GeneratedModelViewer";

interface DynamicModelViewerProps {
  /** CommonJS JS, transpiled server-side from the freshly generated
   * model.ts (see validateGeneratedSource.ts for why CommonJS, not ESM). */
  compiledJs: string;
  factoryExportName: string;
  onStatusChange?: (status: "loading" | "loaded" | "error", message?: string) => void;
}

type ModelFactory = (options?: Record<string, unknown>) => THREE.Group;

// Every module the vendored generator's template can emit an import for
// (see generate_threejs_factory.py's fixed header) -- resolved to the
// SAME instances this app already uses, so a generated model's THREE
// objects satisfy `instanceof` checks against our own three.js copy
// instead of a second, incompatible one.
const MODULE_MAP: Record<string, unknown> = {
  three: THREE,
  "three/examples/jsm/environments/RoomEnvironment.js": { RoomEnvironment },
  "three/examples/jsm/postprocessing/EffectComposer.js": { EffectComposer },
  "three/examples/jsm/postprocessing/RenderPass.js": { RenderPass },
  "three/examples/jsm/postprocessing/BokehPass.js": { BokehPass },
  "three/examples/jsm/postprocessing/UnrealBloomPass.js": { UnrealBloomPass },
  "three/examples/jsm/controls/OrbitControls.js": { OrbitControls },
};

function sandboxedRequire(specifier: string): unknown {
  if (specifier in MODULE_MAP) return MODULE_MAP[specifier];
  throw new Error(`Generated module tried to import an unexpected module: "${specifier}"`);
}

export function DynamicModelViewer({ compiledJs, factoryExportName, onStatusChange }: DynamicModelViewerProps) {
  const [createModel, setCreateModel] = useState<ModelFactory | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    onStatusChange?.("loading");
    // Deferred to a microtask (not called synchronously in the effect body)
    // so this doesn't trigger a same-tick cascading render.
    Promise.resolve().then(() => {
      try {
        const cjsModule = { exports: {} as Record<string, unknown> };
        const evaluate = new Function("module", "exports", "require", compiledJs);
        evaluate(cjsModule, cjsModule.exports, sandboxedRequire);
        const factory = cjsModule.exports[factoryExportName];
        if (typeof factory !== "function") {
          const message = `Compiled module does not export "${factoryExportName}".`;
          setError(message);
          onStatusChange?.("error", message);
          return;
        }
        setCreateModel(() => factory as ModelFactory);
        onStatusChange?.("loaded");
      } catch (err) {
        const message = err instanceof Error ? err.message : String(err);
        setError(message);
        onStatusChange?.("error", message);
      }
    });
  }, [compiledJs, factoryExportName, onStatusChange]);

  if (error) {
    return <p className="text-sm text-red-600">{error}</p>;
  }
  if (!createModel) {
    return <p className="text-sm text-[var(--secondary)]">Loading generated module…</p>;
  }
  return <GeneratedModelViewer createModel={createModel} />;
}
