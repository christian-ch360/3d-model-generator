import ts from "typescript";
import { spawnSync } from "node:child_process";
import { mkdtempSync, writeFileSync, rmSync } from "node:fs";
import path from "node:path";

const DISALLOWED_TOKENS = [
  "require(", "process.", "child_process", "fs.", "net.", "eval(", "Function(",
  "XMLHttpRequest", "WebSocket", "localStorage", "document.cookie",
];

const IMPORT_RE = /^import\s.*?\sfrom\s+["']([^"']+)["'];?\s*$/gm;

/**
 * The only guard between untrusted spec-derived content and code that runs
 * in a browser: generated TypeScript is treated as untrusted, full stop, and
 * is never eval'd/required server-side. This is a lightweight, string-level
 * check (not a full AST sandbox) appropriate to what's actually at risk
 * here -- generate_threejs_factory.py (deterministic, vendored, unmodified)
 * only ever embeds spec VALUES as JSON literals into a fixed code template;
 * whatever produced the spec never supplies executable code, only data.
 * This check exists to catch the code template itself drifting outside its
 * expected shape, not to sandbox arbitrary attacker-authored programs.
 */
export function checkGeneratedSourceIsSafe(source: string): { ok: true } | { ok: false; reason: string } {
  for (const token of DISALLOWED_TOKENS) {
    if (source.includes(token)) {
      return { ok: false, reason: `Generated source contains a disallowed token: "${token}"` };
    }
  }

  let match: RegExpExecArray | null;
  IMPORT_RE.lastIndex = 0;
  while ((match = IMPORT_RE.exec(source))) {
    const spec = match[1];
    if (spec !== "three" && !spec.startsWith("three/")) {
      return { ok: false, reason: `Generated source imports from an unexpected module: "${spec}"` };
    }
  }

  return { ok: true };
}

/** Real TypeScript type-check (not just transpile) via the actual `tsc`
 * CLI against a real temp file placed inside the project so it resolves
 * "three"/"three/examples/jsm/..." against the project's own node_modules
 * -- so "model.ts compiles" is a genuine, tool-verified claim rather than a
 * hand-rolled partial compiler host. */
export function typeCheckGeneratedSource(source: string, projectRoot: string): { ok: true } | { ok: false; output: string } {
  // Must live inside the project tree (not the OS tmpdir) so TypeScript's
  // node-style resolution, walking up from the file, actually finds this
  // project's own node_modules/three -- an external tmp path never would.
  const dir = mkdtempSync(path.join(projectRoot, ".tmp-typecheck-"));
  const filePath = path.join(dir, "model.ts");
  writeFileSync(filePath, source);
  try {
    const result = spawnSync(
      "npx",
      [
        "tsc", "--noEmit", "--strict", "--skipLibCheck", "--esModuleInterop",
        "--target", "ES2020", "--module", "ESNext", "--moduleResolution", "bundler",
        filePath,
      ],
      { cwd: projectRoot, encoding: "utf-8" }
    );
    if (result.status === 0) return { ok: true };
    return { ok: false, output: (result.stdout + result.stderr).slice(0, 4000) };
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}

/** Transpiles (not type-checks) to CommonJS -- necessary because a file
 * written to disk at request time was never part of Next.js's build-time
 * module graph, so a static `import()` of it can never resolve. CommonJS
 * (not ESM) is deliberate: the browser has no way to resolve the bare
 * specifier "three" for a module loaded outside the bundler's module graph
 * (a Blob-URL `import()` of ESM output fails with "Failed to resolve
 * module specifier"), and pointing an import map at a CDN copy of three.js
 * would load a second, incompatible THREE instance alongside the app's own
 * -- a well-known source of `instanceof` failures in three.js apps. CommonJS
 * output instead takes `require` as a plain function argument, so the
 * caller can hand back its own already-imported THREE/jsm modules directly
 * (see DynamicModelViewer.tsx). */
export function transpileGeneratedSource(source: string): string {
  const result = ts.transpileModule(source, {
    compilerOptions: {
      target: ts.ScriptTarget.ES2020,
      module: ts.ModuleKind.CommonJS,
      esModuleInterop: true,
    },
  });
  return result.outputText;
}
