"use client";

import type { ReactNode } from "react";

interface AccordionSectionProps {
  index: string;
  title: string;
  summary?: string;
  isOpen: boolean;
  onToggle: () => void;
  children: ReactNode;
}

export function AccordionSection({
  index,
  title,
  summary,
  isOpen,
  onToggle,
  children,
}: AccordionSectionProps) {
  return (
    <div className="border-b border-[var(--border)]">
      <button
        type="button"
        onClick={onToggle}
        aria-expanded={isOpen}
        className="flex w-full items-center justify-between gap-4 py-5 text-left"
      >
        <span className="flex items-baseline gap-3">
          <span className="text-[11px] font-medium tracking-[0.14em] text-[var(--secondary)]">{index}</span>
          <span className="text-[15px] font-medium tracking-wide text-[var(--foreground)]">{title}</span>
        </span>
        <span className="flex items-center gap-3">
          {!isOpen && summary && (
            <span className="hidden max-w-[160px] truncate text-[12px] text-[var(--secondary)] sm:inline">
              {summary}
            </span>
          )}
          <svg
            width="11"
            height="11"
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="2"
            className={`shrink-0 text-[var(--foreground)] transition-transform duration-400 motion-reduce:transition-none ${
              isOpen ? "rotate-45" : ""
            }`}
          >
            <path d="M12 5v14M5 12h14" />
          </svg>
        </span>
      </button>
      <div
        className="grid transition-[grid-template-rows] duration-500 ease-[cubic-bezier(0.16,1,0.3,1)] motion-reduce:transition-none"
        style={{ gridTemplateRows: isOpen ? "1fr" : "0fr" }}
      >
        <div className="overflow-hidden">
          <div className="pb-6">{children}</div>
        </div>
      </div>
    </div>
  );
}
