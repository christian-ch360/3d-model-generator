"use client";

import { memo, type ReactNode } from "react";

interface BaseOption {
  id: string;
  name: string;
  description?: string;
}

interface OptionSelectorProps<T extends BaseOption> {
  options: T[];
  selectedId: string;
  onSelect: (id: string) => void;
  renderSwatch?: (option: T) => ReactNode;
  columns?: 1 | 2;
}

function OptionSelectorInner<T extends BaseOption>({
  options,
  selectedId,
  onSelect,
  renderSwatch,
  columns = 2,
}: OptionSelectorProps<T>) {
  return (
    <div className={`grid gap-2.5 ${columns === 2 ? "grid-cols-2" : "grid-cols-1"}`}>
      {options.map((option) => {
        const selected = option.id === selectedId;
        return (
          <button
            key={option.id}
            type="button"
            onClick={() => onSelect(option.id)}
            aria-pressed={selected}
            className={`group flex items-center gap-3 border px-3.5 py-3 text-left transition-all duration-300 ${
              selected
                ? "border-[var(--foreground)] bg-[var(--foreground)]/[0.03]"
                : "border-[var(--border)] hover:border-[var(--foreground)]/40"
            }`}
          >
            {renderSwatch?.(option)}
            <span className="min-w-0 flex-1">
              <span className="block truncate text-[13px] font-medium tracking-wide text-[var(--foreground)]">
                {option.name}
              </span>
              {option.description && (
                <span className="mt-0.5 block text-[11px] leading-snug text-[var(--secondary)]">
                  {option.description}
                </span>
              )}
            </span>
          </button>
        );
      })}
    </div>
  );
}

export const OptionSelector = memo(OptionSelectorInner) as typeof OptionSelectorInner;
