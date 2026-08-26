"use client";

import { useRef, useState } from "react";

const ACCEPTED_TYPES = ["image/jpeg", "image/png", "image/webp"];
const MAX_BYTES = 15 * 1024 * 1024; // 15 MB

interface ImageDropzoneProps {
  onFileSelected: (file: File | null) => void;
  /** Surfaces a validation problem to the parent so it can render it as one
   * of the page's real error states, rather than swallowing it here. */
  onValidationError: (message: string | null) => void;
}

function formatBytes(bytes: number): string {
  if (bytes < 1024 * 1024) return `${Math.round(bytes / 1024)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function ImageDropzone({ onFileSelected, onValidationError }: ImageDropzoneProps) {
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [fileName, setFileName] = useState<string | null>(null);
  const [fileSize, setFileSize] = useState<number | null>(null);
  const [dragOver, setDragOver] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);

  function validate(file: File): string | null {
    if (!ACCEPTED_TYPES.includes(file.type)) {
      return `Unsupported file type (${file.type || "unknown"}). Use JPG, PNG, or WEBP.`;
    }
    if (file.size > MAX_BYTES) {
      return `File is too large (${formatBytes(file.size)}). Maximum is ${formatBytes(MAX_BYTES)}.`;
    }
    if (file.size === 0) {
      return "This file is empty.";
    }
    return null;
  }

  function handleFile(file: File | null | undefined) {
    if (!file) return;
    const problem = validate(file);
    if (problem) {
      onValidationError(problem);
      onFileSelected(null);
      return;
    }
    onValidationError(null);
    setFileName(file.name);
    setFileSize(file.size);
    setPreviewUrl((prev) => {
      if (prev) URL.revokeObjectURL(prev);
      return URL.createObjectURL(file);
    });
    onFileSelected(file);
  }

  function handleRemove() {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setPreviewUrl(null);
    setFileName(null);
    setFileSize(null);
    onValidationError(null);
    onFileSelected(null);
    if (inputRef.current) inputRef.current.value = "";
  }

  if (previewUrl) {
    return (
      <div className="border border-[var(--border)] p-6">
        <div className="flex flex-col items-center gap-4 sm:flex-row sm:items-start">
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img
            src={previewUrl}
            alt={fileName ?? "reference"}
            className="h-40 w-40 shrink-0 rounded object-cover"
          />
          <div className="min-w-0 flex-1">
            <p className="truncate text-[13px] font-medium tracking-wide text-[var(--foreground)]">{fileName}</p>
            <p className="mt-1 text-[11px] text-[var(--secondary)]">{fileSize != null && formatBytes(fileSize)}</p>
            <div className="mt-4 flex gap-3">
              <button
                type="button"
                onClick={() => inputRef.current?.click()}
                className="border border-[var(--border)] px-4 py-2 text-[11px] font-medium uppercase tracking-[0.12em] text-[var(--foreground)] transition-colors hover:border-[var(--foreground)]"
              >
                Replace
              </button>
              <button
                type="button"
                onClick={handleRemove}
                className="px-4 py-2 text-[11px] font-medium uppercase tracking-[0.12em] text-[var(--secondary)] underline-offset-4 transition-colors hover:text-[var(--foreground)] hover:underline"
              >
                Remove
              </button>
            </div>
          </div>
        </div>
        <input
          ref={inputRef}
          type="file"
          accept={ACCEPTED_TYPES.join(",")}
          className="hidden"
          onChange={(e) => handleFile(e.target.files?.[0])}
        />
      </div>
    );
  }

  return (
    <div
      className={`flex flex-col items-center justify-center gap-3 border border-dashed p-12 text-center transition-colors ${
        dragOver ? "border-[var(--foreground)] bg-[var(--foreground)]/[0.02]" : "border-[var(--border)]"
      }`}
      onDragOver={(e) => {
        e.preventDefault();
        setDragOver(true);
      }}
      onDragLeave={() => setDragOver(false)}
      onDrop={(e) => {
        e.preventDefault();
        setDragOver(false);
        handleFile(e.dataTransfer.files[0]);
      }}
    >
      <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.25" className="text-[var(--secondary)]">
        <path d="M12 16V4m0 0-4 4m4-4 4 4" />
        <path d="M4 16v2a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-2" />
      </svg>
      <p className="text-[13px] text-[var(--secondary)]">Drag a reference image here, or</p>
      <button
        type="button"
        onClick={() => inputRef.current?.click()}
        className="border border-[var(--foreground)] px-5 py-2.5 text-[11px] font-medium uppercase tracking-[0.12em] text-[var(--foreground)] transition-colors hover:bg-[var(--foreground)] hover:text-[var(--panel-bg)]"
      >
        Upload Image
      </button>
      <p className="text-[10.5px] uppercase tracking-[0.1em] text-[var(--secondary)]/70">
        JPG, PNG, or WEBP — up to {formatBytes(MAX_BYTES)}
      </p>
      <input
        ref={inputRef}
        type="file"
        accept={ACCEPTED_TYPES.join(",")}
        className="hidden"
        onChange={(e) => handleFile(e.target.files?.[0])}
      />
    </div>
  );
}
