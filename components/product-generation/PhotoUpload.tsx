"use client";

import { useRef, useState } from "react";
import { validateUploadFile } from "@/lib/product-generation/uploadValidation";

export interface UploadedPhoto {
  id: string;
  file: File;
  previewUrl: string;
}

interface PhotoUploadProps {
  photos: UploadedPhoto[];
  onAdd: (files: File[]) => void;
  onRemove: (id: string) => void;
  error: string | null;
  disabled?: boolean;
}

/**
 * The single, zero-configuration upload surface for the production
 * /generate page (Phase 22B). The user adds any number of photos, in any
 * order, with no per-photo labeling at all -- the backend decides which
 * photo is which view (see classify_views.py). This deliberately has no
 * concept of "slots": it is a plain multi-photo picker, drag-and-drop or
 * click-to-select, rendering whatever has been added as a thumbnail grid.
 */
export function PhotoUpload({ photos, onAdd, onRemove, error, disabled }: PhotoUploadProps) {
  const [dragOver, setDragOver] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);

  function acceptFiles(fileList: FileList | File[] | null) {
    if (!fileList) return;
    const files = Array.from(fileList);
    if (files.length === 0) return;
    onAdd(files);
  }

  return (
    <div>
      <div
        className={`flex min-h-[220px] flex-col items-center justify-center gap-3 border border-dashed p-8 text-center transition-colors ${
          error
            ? "border-red-300"
            : dragOver
              ? "border-[var(--foreground)] bg-[var(--foreground)]/[0.02]"
              : "border-[var(--border)]"
        } ${disabled ? "pointer-events-none opacity-60" : ""}`}
        onDragOver={(e) => {
          e.preventDefault();
          setDragOver(true);
        }}
        onDragLeave={() => setDragOver(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragOver(false);
          acceptFiles(e.dataTransfer.files);
        }}
      >
        <span className="flex h-10 w-10 items-center justify-center rounded-full border border-[var(--secondary)] text-[18px] leading-none text-[var(--secondary)]">
          +
        </span>
        <div>
          <button
            type="button"
            onClick={() => inputRef.current?.click()}
            className="text-[12.5px] font-semibold uppercase tracking-[0.14em] text-[var(--foreground)] underline-offset-4 hover:underline"
          >
            Upload Photos
          </button>
          <p className="mt-1 text-[12px] text-[var(--secondary)]">or drag and drop images here</p>
        </div>
        <input
          ref={inputRef}
          type="file"
          multiple
          accept="image/jpeg,image/png,image/webp"
          className="hidden"
          onChange={(e) => {
            acceptFiles(e.target.files);
            e.target.value = "";
          }}
        />
      </div>

      {error && <p className="mt-2 text-[12px] text-red-600">{error}</p>}

      {photos.length > 0 && (
        <div className="mt-5 grid grid-cols-3 gap-3 sm:grid-cols-4 md:grid-cols-6">
          {photos.map((photo) => (
            <div key={photo.id} className="group relative aspect-square border border-[var(--border)]">
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img src={photo.previewUrl} alt="" className="h-full w-full object-cover" />
              <button
                type="button"
                onClick={() => onRemove(photo.id)}
                disabled={disabled}
                className="absolute right-1 top-1 flex h-5 w-5 items-center justify-center rounded-full bg-black/60 text-[11px] leading-none text-white opacity-0 transition-opacity group-hover:opacity-100 disabled:opacity-0"
                aria-label="Remove photo"
              >
                ×
              </button>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

export function validatePhotoFile(file: File): string | null {
  return validateUploadFile(file);
}
