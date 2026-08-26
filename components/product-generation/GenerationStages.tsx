"use client";

export type StageState = "pending" | "active" | "done" | "failed";

export interface Stage {
  id: string;
  label: string;
  state: StageState;
  /** Shown under the label when failed, or as extra context when done. */
  detail?: string;
}

function StageIcon({ state }: { state: StageState }) {
  if (state === "done") {
    return (
      <span className="flex h-4 w-4 shrink-0 items-center justify-center rounded-full border border-[var(--foreground)] bg-[var(--foreground)] text-[9px] leading-none text-[var(--panel-bg)]">
        ✓
      </span>
    );
  }
  if (state === "failed") {
    return (
      <span className="flex h-4 w-4 shrink-0 items-center justify-center rounded-full border border-red-600 text-[9px] leading-none text-red-600">
        ✕
      </span>
    );
  }
  if (state === "active") {
    return <span className="h-4 w-4 shrink-0 animate-pulse rounded-full border border-[var(--foreground)] bg-[var(--foreground)]/40" />;
  }
  return <span className="h-4 w-4 shrink-0 rounded-full border border-[var(--border)]" />;
}

/**
 * Reflects the real, already-known outcome of a single (non-streaming)
 * pipeline response -- every checkmark here corresponds to a field the
 * backend actually returned, not a fabricated timer. The stagger between
 * items is presentation pacing on facts we already have, never a stand-in
 * for computation that didn't happen.
 */
export function GenerationStages({ stages }: { stages: Stage[] }) {
  return (
    <ol className="flex flex-col gap-3">
      {stages.map((stage) => (
        <li key={stage.id} className="flex items-start gap-3">
          <span className="mt-0.5">
            <StageIcon state={stage.state} />
          </span>
          <div className="min-w-0">
            <p
              className={`text-[12.5px] tracking-wide ${
                stage.state === "pending" ? "text-[var(--secondary)]" : "text-[var(--foreground)]"
              } ${stage.state === "failed" ? "text-red-600" : ""}`}
            >
              {stage.label}
            </p>
            {stage.detail && (
              <p className={`mt-0.5 text-[11px] ${stage.state === "failed" ? "text-red-600/80" : "text-[var(--secondary)]"}`}>
                {stage.detail}
              </p>
            )}
          </div>
        </li>
      ))}
    </ol>
  );
}
