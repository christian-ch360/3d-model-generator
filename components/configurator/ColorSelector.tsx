"use client";

import { memo } from "react";
import type { ColorOption } from "@/types/configurator";

/** A tiny bag-silhouette glyph tinted with the swatch color — a miniature
 * preview rather than an abstract color dot. */
function ColorSwatchIcon({ hex }: { hex: string }) {
  return (
    <svg width="26" height="26" viewBox="0 0 32 32" aria-hidden="true">
      <path
        d="M11 13 Q11 6 16 6 Q21 6 21 13"
        fill="none"
        stroke="rgba(0,0,0,0.32)"
        strokeWidth="1.4"
      />
      <path
        d="M8 13 H24 L22.5 27 Q22.3 29 20.3 29 H11.7 Q9.7 29 9.5 27 Z"
        fill={hex}
        stroke="rgba(0,0,0,0.15)"
        strokeWidth="0.6"
      />
    </svg>
  );
}

interface ColorSelectorProps {
  colors: ColorOption[];
  selectedId: string;
  onSelect: (id: string) => void;
}

function ColorSelectorInner({ colors, selectedId, onSelect }: ColorSelectorProps) {
  return (
    <div className="flex flex-wrap gap-4">
      {colors.map((color) => {
        const selected = color.id === selectedId;
        return (
          <button
            key={color.id}
            type="button"
            onClick={() => onSelect(color.id)}
            aria-pressed={selected}
            aria-label={color.name}
            className="flex flex-col items-center gap-2"
          >
            <span
              className={`flex h-11 w-11 items-center justify-center rounded-full border transition-all duration-300 ${
                selected
                  ? "border-[var(--foreground)] ring-1 ring-[var(--foreground)] ring-offset-2 ring-offset-[var(--panel-bg)]"
                  : "border-[var(--border)]"
              } bg-[var(--background)] group-hover:scale-105`}
            >
              <ColorSwatchIcon hex={color.hex} />
            </span>
            <span
              className={`text-[10px] uppercase tracking-[0.08em] transition-colors ${
                selected ? "text-[var(--foreground)]" : "text-[var(--secondary)]"
              }`}
            >
              {color.name}
            </span>
          </button>
        );
      })}
    </div>
  );
}

export const ColorSelector = memo(ColorSelectorInner);
