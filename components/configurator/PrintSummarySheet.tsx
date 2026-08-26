"use client";

import type { DesignSummaryLine } from "@/lib/configuration";

interface PrintSummarySheetProps {
  productName: string;
  tagline: string;
  designId: string;
  lines: DesignSummaryLine[];
  snapshot: string | null;
  date: string;
}

/** Rendered only for print/PDF output (see globals.css `@media print`). */
export function PrintSummarySheet({
  productName,
  tagline,
  designId,
  lines,
  snapshot,
  date,
}: PrintSummarySheetProps) {
  return (
    <div className="hidden print:block">
      <div className="mx-auto max-w-2xl px-10 py-12">
        <p className="text-[10px] uppercase tracking-[0.2em] text-black/50">Design Summary</p>
        <h1 className="mt-2 font-[var(--font-display)] text-4xl text-black">{productName}</h1>
        <p className="mt-1 text-sm text-black/60">{tagline}</p>

        {snapshot && (
          <img
            src={snapshot}
            alt={`${productName} preview`}
            className="mt-8 w-full border border-black/10"
          />
        )}

        <div className="mt-8 border-t border-black/15 pt-6">
          <table className="w-full text-sm">
            <tbody>
              {lines.map((line) => (
                <tr key={line.label} className="border-b border-black/10">
                  <td className="py-2.5 pr-4 uppercase tracking-[0.1em] text-black/50">{line.label}</td>
                  <td className="py-2.5 text-right font-medium text-black">{line.value}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="mt-8 flex items-center justify-between text-[11px] uppercase tracking-[0.14em] text-black/50">
          <span>Design ID: {designId}</span>
          <span>{date}</span>
        </div>
      </div>
    </div>
  );
}
