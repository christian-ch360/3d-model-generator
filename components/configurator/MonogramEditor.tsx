"use client";

import { memo } from "react";
import type { ProductConfig, ProductConfiguration } from "@/types/configurator";
import { sanitizeMonogramText } from "@/lib/configuration";

type MonogramState = NonNullable<ProductConfiguration["monogram"]>;

interface MonogramEditorProps {
  product: ProductConfig;
  monogram: MonogramState;
  onChange: (monogram: Partial<MonogramState>) => void;
}

function MonogramEditorInner({ product, monogram, onChange }: MonogramEditorProps) {
  if (!product.monogram) return null;
  const { fonts, colors } = product.monogram;
  return (
    <div className="flex flex-col gap-6">
      <div className="flex items-center justify-between">
        <div>
          <p className="text-[13px] font-medium tracking-wide text-[var(--foreground)]">Add a monogram</p>
          <p className="mt-0.5 text-[11px] text-[var(--secondary)]">Up to 3 characters, front placement.</p>
        </div>
        <button
          type="button"
          role="switch"
          aria-checked={monogram.enabled}
          onClick={() => onChange({ enabled: !monogram.enabled })}
          className={`relative h-6 w-11 shrink-0 rounded-full transition-colors duration-300 ${
            monogram.enabled ? "bg-[var(--foreground)]" : "bg-[var(--border)]"
          }`}
        >
          <span
            className={`absolute top-0.5 h-5 w-5 rounded-full bg-[var(--panel-bg)] shadow transition-transform duration-300 ${
              monogram.enabled ? "translate-x-[22px]" : "translate-x-0.5"
            }`}
          />
        </button>
      </div>

      <div
        className={`flex flex-col gap-6 overflow-hidden transition-all duration-500 ${
          monogram.enabled ? "max-h-[420px] opacity-100" : "pointer-events-none max-h-0 opacity-0"
        }`}
      >
        <div>
          <label className="mb-2 block text-[11px] uppercase tracking-[0.14em] text-[var(--secondary)]">
            Initials
          </label>
          <input
            type="text"
            value={monogram.text}
            onChange={(e) => onChange({ text: sanitizeMonogramText(e.target.value) })}
            placeholder="CBJ"
            maxLength={3}
            className="w-full border border-[var(--border)] bg-transparent px-4 py-3 text-[15px] uppercase tracking-[0.2em] text-[var(--foreground)] outline-none transition-colors focus:border-[var(--foreground)]"
          />
        </div>

        <div>
          <label className="mb-2 block text-[11px] uppercase tracking-[0.14em] text-[var(--secondary)]">
            Font
          </label>
          <div className="grid grid-cols-3 gap-2.5">
            {fonts.map((font) => {
              const selected = font.id === monogram.font;
              return (
                <button
                  key={font.id}
                  type="button"
                  onClick={() => onChange({ font: font.id })}
                  aria-pressed={selected}
                  className={`flex flex-col items-center gap-2 border px-2 py-3 transition-all duration-300 ${
                    selected
                      ? "border-[var(--foreground)] bg-[var(--foreground)]/[0.03]"
                      : "border-[var(--border)] hover:border-[var(--foreground)]/40"
                  }`}
                >
                  <span
                    className="text-xl text-[var(--foreground)]"
                    style={{ fontFamily: font.cssFontFamily }}
                  >
                    Aa
                  </span>
                  <span className="text-center text-[9.5px] uppercase tracking-[0.06em] text-[var(--secondary)]">
                    {font.name}
                  </span>
                </button>
              );
            })}
          </div>
        </div>

        <div>
          <label className="mb-2 block text-[11px] uppercase tracking-[0.14em] text-[var(--secondary)]">
            Thread Color
          </label>
          <div className="flex gap-4">
            {colors.map((color) => {
              const selected = color.id === monogram.color;
              return (
                <button
                  key={color.id}
                  type="button"
                  onClick={() => onChange({ color: color.id })}
                  aria-pressed={selected}
                  className="flex flex-col items-center gap-2"
                >
                  <span
                    className={`flex h-10 w-10 items-center justify-center rounded-full transition-all duration-300 ${
                      selected ? "ring-1 ring-[var(--foreground)] ring-offset-2 ring-offset-[var(--panel-bg)]" : ""
                    }`}
                  >
                    <span
                      className="h-7 w-7 rounded-full border border-black/10 shadow-sm"
                      style={{ backgroundColor: color.hex }}
                    />
                  </span>
                  <span className="text-[10px] uppercase tracking-[0.08em] text-[var(--secondary)]">
                    {color.name}
                  </span>
                </button>
              );
            })}
          </div>
        </div>
      </div>
    </div>
  );
}

export const MonogramEditor = memo(MonogramEditorInner);
