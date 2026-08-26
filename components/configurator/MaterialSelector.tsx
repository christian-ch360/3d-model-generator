"use client";

import { memo } from "react";
import type { MaterialOption } from "@/types/configurator";

interface MaterialSelectorProps {
  materials: MaterialOption[];
  selectedId: string;
  onSelect: (id: string) => void;
}

const TEXTURE_PREVIEW: Record<string, string> = {
  "smooth-leather": "linear-gradient(135deg, rgba(255,255,255,0.5), rgba(0,0,0,0.08) 70%)",
  "pebbled-leather":
    "radial-gradient(circle at 35% 35%, rgba(0,0,0,0.16) 1px, transparent 1.6px) 0 0/7px 7px, linear-gradient(135deg, rgba(255,255,255,0.2), rgba(0,0,0,0.08))",
  suede: "linear-gradient(160deg, rgba(0,0,0,0.22), rgba(0,0,0,0.03))",
};

function MaterialSelectorInner({ materials, selectedId, onSelect }: MaterialSelectorProps) {
  return (
    <div className="flex flex-col gap-2.5">
      {materials.map((material) => {
        const selected = material.id === selectedId;
        return (
          <button
            key={material.id}
            type="button"
            onClick={() => onSelect(material.id)}
            aria-pressed={selected}
            className={`flex items-center gap-4 border px-4 py-3.5 text-left transition-all duration-300 ${
              selected
                ? "border-[var(--foreground)] bg-[var(--foreground)]/[0.03]"
                : "border-[var(--border)] hover:border-[var(--foreground)]/40"
            }`}
          >
            <span
              className="h-11 w-11 shrink-0 rounded-full border border-black/10 bg-[#c9bfa8]"
              style={{ backgroundImage: TEXTURE_PREVIEW[material.id] }}
            />
            <span className="min-w-0 flex-1">
              <span className="block text-[13px] font-medium tracking-wide text-[var(--foreground)]">
                {material.name}
              </span>
              <span className="mt-0.5 block text-[11px] leading-snug text-[var(--secondary)]">
                {material.description}
              </span>
            </span>
          </button>
        );
      })}
    </div>
  );
}

export const MaterialSelector = memo(MaterialSelectorInner);
