export const ACCEPTED_IMAGE_TYPES = ["image/jpeg", "image/png", "image/webp"];
export const MAX_IMAGE_BYTES = 15 * 1024 * 1024; // 15 MB

export function formatBytes(bytes: number): string {
  if (bytes < 1024 * 1024) return `${Math.round(bytes / 1024)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

/** Client-side sanity checks only (type/size/non-empty) -- the real,
 * deterministic per-view quality gate (resolution floor, foreground
 * coverage, mask coherence, cross-view duplicate detection) runs
 * server-side via the vendored probe/admission scripts. */
export function validateUploadFile(file: File): string | null {
  if (!ACCEPTED_IMAGE_TYPES.includes(file.type)) {
    return `Unsupported file type (${file.type || "unknown"}). Use JPG, PNG, or WEBP.`;
  }
  if (file.size > MAX_IMAGE_BYTES) {
    return `File is too large (${formatBytes(file.size)}). Maximum is ${formatBytes(MAX_IMAGE_BYTES)}.`;
  }
  if (file.size === 0) {
    return "This file is empty.";
  }
  return null;
}
