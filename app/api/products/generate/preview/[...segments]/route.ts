import { readFile } from "node:fs/promises";
import path from "node:path";
import { NextRequest, NextResponse } from "next/server";

// Serves PNGs written under generated-products/ (silhouette previews, etc)
// to the browser -- that directory isn't under public/, so nothing else
// makes these fetchable. Read-only, PNG-only, and path-traversal-checked:
// this is a dev convenience for viewing pipeline intermediates, not a
// general file server.

const PROJECT_ROOT = path.resolve(process.cwd());
const GENERATED_ROOT = path.join(PROJECT_ROOT, "generated-products");

export async function GET(_req: NextRequest, context: { params: Promise<{ segments: string[] }> }) {
  const { segments } = await context.params;
  const last = segments?.[segments.length - 1];
  if (!segments || segments.length === 0 || !last?.toLowerCase().endsWith(".png")) {
    return new NextResponse("Not found", { status: 404 });
  }

  const resolved = path.resolve(GENERATED_ROOT, ...segments);
  if (resolved !== GENERATED_ROOT && !resolved.startsWith(GENERATED_ROOT + path.sep)) {
    return new NextResponse("Not found", { status: 404 });
  }

  try {
    const data = await readFile(resolved);
    return new NextResponse(data, {
      headers: { "content-type": "image/png", "cache-control": "no-store" },
    });
  } catch {
    return new NextResponse("Not found", { status: 404 });
  }
}
