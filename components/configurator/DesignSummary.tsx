"use client";

import { useState } from "react";
import type { DesignSummaryLine } from "@/lib/configuration";

interface DesignSummaryProps {
  productName: string;
  basePrice: number;
  designId: string;
  lines: DesignSummaryLine[];
  shareUrl: string;
  shareJson: string;
  onReset: () => void;
  onDownload: () => void;
  compact?: boolean;
}

export function DesignSummary({
  productName,
  basePrice,
  designId,
  lines,
  shareUrl,
  shareJson,
  onReset,
  onDownload,
  compact = false,
}: DesignSummaryProps) {
  const [sharing, setSharing] = useState(false);
  const [copied, setCopied] = useState<"link" | "json" | null>(null);
  const [added, setAdded] = useState(false);

  const handleAddToCart = () => {
    // Display-only — this customizer has no cart or checkout behind it.
    setAdded(true);
    setTimeout(() => setAdded(false), 1800);
  };

  const copy = async (text: string, kind: "link" | "json") => {
    try {
      await navigator.clipboard.writeText(text);
      setCopied(kind);
      setTimeout(() => setCopied(null), 1800);
    } catch {
      // Clipboard API unavailable — no-op for MVP.
    }
  };

  return (
    <div className="relative">
      <div
        className={`border border-[var(--border)] bg-[var(--panel-bg)]/95 backdrop-blur-md ${
          compact ? "px-4 py-3.5" : "px-5 py-4"
        }`}
      >
        <div className="flex items-start justify-between gap-4">
          <div className="min-w-0">
            <p className="text-[10px] uppercase tracking-[0.16em] text-[var(--secondary)]">Your Design</p>
            <p className="mt-0.5 truncate text-[15px] font-medium tracking-wide text-[var(--foreground)]">
              {productName}
            </p>
            <p className="mt-1.5 flex flex-wrap gap-x-1.5 gap-y-0.5 text-[11.5px] text-[var(--secondary)]">
              {lines.map((line, i) => (
                <span key={line.label}>
                  {line.value}
                  {i < lines.length - 1 && <span className="text-[var(--border)]"> · </span>}
                </span>
              ))}
            </p>
            <p className="mt-1.5 text-[10px] uppercase tracking-[0.14em] text-[var(--secondary)]/80">
              {designId}
            </p>
          </div>

          <div className="flex shrink-0 flex-col items-end gap-1.5">
            <div className="flex gap-1.5">
              <button
                type="button"
                onClick={onReset}
                title="Reset Design"
                className="rounded-full border border-[var(--border)] p-2 text-[var(--foreground)] transition-colors hover:border-[var(--foreground)]"
              >
                <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                  <path d="M3 12a9 9 0 1 0 3-6.7" />
                  <path d="M3 4v5h5" />
                </svg>
              </button>
              <button
                type="button"
                onClick={() => setSharing((s) => !s)}
                title="Share Design"
                className={`rounded-full border p-2 transition-colors ${
                  sharing
                    ? "border-[var(--foreground)] bg-[var(--foreground)] text-[var(--panel-bg)]"
                    : "border-[var(--border)] text-[var(--foreground)] hover:border-[var(--foreground)]"
                }`}
              >
                <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                  <circle cx="18" cy="5" r="3" />
                  <circle cx="6" cy="12" r="3" />
                  <circle cx="18" cy="19" r="3" />
                  <path d="M8.6 10.6 15.4 6.4M8.6 13.4l6.8 4.2" />
                </svg>
              </button>
              <button
                type="button"
                onClick={onDownload}
                title="Download Design"
                className="rounded-full border border-[var(--border)] p-2 text-[var(--foreground)] transition-colors hover:border-[var(--foreground)]"
              >
                <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                  <path d="M12 3v12m0 0-4-4m4 4 4-4" />
                  <path d="M4 19h16" />
                </svg>
              </button>
            </div>
          </div>
        </div>

        <div className="mt-3.5 flex items-center justify-between gap-4 border-t border-[var(--border)] pt-3.5">
          <div>
            <p className="text-[9.5px] uppercase tracking-[0.14em] text-[var(--secondary)]">Price</p>
            <p className="text-[16px] font-medium tracking-wide text-[var(--foreground)]">
              ${basePrice.toLocaleString()}
            </p>
          </div>
          <button
            type="button"
            onClick={handleAddToCart}
            className={`shrink-0 border px-5 py-2.5 text-[11px] font-medium uppercase tracking-[0.12em] transition-colors ${
              added
                ? "border-[var(--foreground)] bg-[var(--foreground)] text-[var(--panel-bg)]"
                : "border-[var(--foreground)] text-[var(--foreground)] hover:bg-[var(--foreground)] hover:text-[var(--panel-bg)]"
            }`}
          >
            {added ? "Added" : "Add to Cart"}
          </button>
        </div>
      </div>

      {sharing && (
        <div className="absolute bottom-[calc(100%+8px)] right-0 z-20 w-72 border border-[var(--border)] bg-[var(--panel-bg)] p-4 shadow-[0_12px_32px_rgba(0,0,0,0.12)]">
          <p className="text-[10px] uppercase tracking-[0.14em] text-[var(--secondary)]">Share Design</p>
          <p className="mt-2 truncate text-[12px] text-[var(--foreground)]">{shareUrl}</p>
          <button
            type="button"
            onClick={() => copy(shareUrl, "link")}
            className="mt-2.5 w-full border border-[var(--border)] py-2 text-[11px] uppercase tracking-[0.1em] text-[var(--foreground)] transition-colors hover:border-[var(--foreground)]"
          >
            {copied === "link" ? "Copied" : "Copy Link"}
          </button>
          <button
            type="button"
            onClick={() => copy(shareJson, "json")}
            className="mt-2 w-full py-2 text-[11px] uppercase tracking-[0.1em] text-[var(--secondary)] underline-offset-4 transition-colors hover:text-[var(--foreground)] hover:underline"
          >
            {copied === "json" ? "Copied JSON" : "Copy Configuration JSON"}
          </button>
        </div>
      )}
    </div>
  );
}
