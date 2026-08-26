"use client";

import Link from "next/link";
import type { ReactNode } from "react";

interface SiteHeaderProps {
  /** Rendered to the left of the "Generate from Image" link -- e.g. the
   * active product name on the configurator page. */
  right?: ReactNode;
  /** True on /generate itself, to visually mark the nav link as active. */
  generateActive?: boolean;
}

/**
 * The one header shared by the configurator and the /generate workspace, so
 * both pages read as the same product rather than two different apps. Kept
 * intentionally tiny -- a wordmark, an optional right-hand slot, and the one
 * nav link the generation entry point needed.
 */
export function SiteHeader({ right, generateActive = false }: SiteHeaderProps) {
  return (
    <header className="sticky top-0 z-30 flex h-14 shrink-0 items-center justify-between border-b border-[var(--border)] bg-[var(--background)]/90 px-5 backdrop-blur-md lg:px-8">
      <Link
        href="/"
        className="text-[12px] font-semibold uppercase tracking-[0.24em] text-[var(--foreground)]"
      >
        TOTE&amp;CARRY
      </Link>
      <nav className="flex items-center gap-6">
        {right}
        <Link
          href="/generate"
          className={`text-[11px] font-semibold uppercase tracking-[0.18em] transition-colors ${
            generateActive
              ? "border-b border-[var(--foreground)] text-[var(--foreground)]"
              : "border-b border-transparent text-[var(--foreground)] hover:border-[var(--foreground)]/40"
          }`}
        >
          Generate from Image
        </Link>
      </nav>
    </header>
  );
}
