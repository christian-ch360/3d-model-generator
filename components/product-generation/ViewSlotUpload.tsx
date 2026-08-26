"use client";

import { useRef, useState } from "react";
import type { ViewSlot } from "@/types/generation";
import { validateUploadFile } from "@/lib/product-generation/uploadValidation";

interface ViewSlotUploadProps {
  slot: ViewSlot;
  label: string;
  required: boolean;
  file: File | null;
  error: string | null;
  onFileSelected: (file: File | null) => void;
  onValidationError: (message: string | null) => void;
}

export function ViewSlotUpload({ slot, label, required, file, error, onFileSelected, onValidationError }: ViewSlotUploadProps) {
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [dragOver, setDragOver] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);

  function handleFile(candidate: File | null | undefined) {
    if (!candidate) return;
    const problem = validateUploadFile(candidate);
    if (problem) {
      onValidationError(problem);
      onFileSelected(null);
      return;
    }
    onValidationError(null);
    setPreviewUrl((prev) => {
      if (prev) URL.revokeObjectURL(prev);
      return URL.createObjectURL(candidate);
    });
    onFileSelected(candidate);
  }

  function handleRemove() {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setPreviewUrl(null);
    onValidationError(null);
    onFileSelected(null);
    if (inputRef.current) inputRef.current.value = "";
  }

  const borderClass = error
    ? "border-red-300"
    : file
      ? "border-[var(--foreground)]"
      : dragOver
        ? "border-[var(--foreground)] bg-[var(--foreground)]/[0.02]"
        : "border-[var(--border)]";

  return (
    <div
      className={`relative flex aspect-square flex-col items-center justify-center gap-1.5 border border-dashed p-3 text-center transition-colors ${borderClass}`}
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
      {previewUrl && file ? (
        <>
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img src={previewUrl} alt={`${label} reference`} className="absolute inset-0 h-full w-full object-cover" />
          <div className="absolute inset-x-0 bottom-0 flex items-center justify-between gap-1 bg-black/55 px-2 py-1.5">
            <span className="truncate text-[10px] font-medium uppercase tracking-[0.1em] text-white">{label}</span>
            <button
              type="button"
              onClick={handleRemove}
              className="shrink-0 text-[10px] font-medium uppercase tracking-[0.1em] text-white/80 underline-offset-2 hover:text-white hover:underline"
            >
              Remove
            </button>
          </div>
        </>
      ) : (
        <button type="button" onClick={() => inputRef.current?.click()} className="flex flex-col items-center gap-1.5">
          <span className="flex h-6 w-6 items-center justify-center rounded-full border border-[var(--secondary)] text-[13px] leading-none text-[var(--secondary)]">
            +
          </span>
          <span className="text-[11px] font-medium uppercase tracking-[0.12em] text-[var(--foreground)]">{label}</span>
          <span className="text-[9.5px] uppercase tracking-[0.08em] text-[var(--secondary)]/70">
            {required ? "Required" : "Optional"}
          </span>
        </button>
      )}

      {error && (
        <p className="absolute inset-x-1 bottom-1 rounded bg-red-50 px-1.5 py-1 text-[9.5px] leading-tight text-red-600">
          {error}
        </p>
      )}

      <input
        ref={inputRef}
        name={slot}
        type="file"
        accept="image/jpeg,image/png,image/webp"
        className="hidden"
        onChange={(e) => handleFile(e.target.files?.[0])}
      />
    </div>
  );
}
