"use client";

interface ViewerControlsProps {
  hasInteracted: boolean;
  onReset: () => void;
}

export function ViewerControls({ hasInteracted, onReset }: ViewerControlsProps) {
  return (
    <>
      <div
        className={`pointer-events-none absolute inset-x-0 top-16 flex justify-center transition-opacity duration-700 ease-out lg:top-5 ${
          hasInteracted ? "opacity-0" : "opacity-100"
        }`}
      >
        <div className="flex items-center gap-2.5 rounded-full border border-[var(--border)]/70 bg-[var(--background)]/70 px-4 py-2 text-[9.5px] font-medium uppercase tracking-[0.12em] text-[var(--secondary)] backdrop-blur-sm lg:gap-4 lg:px-5 lg:text-[10px] lg:tracking-[0.18em]">
          <span>Drag to rotate</span>
          <span className="h-3 w-px bg-[var(--border)]" />
          <span>Scroll to zoom</span>
        </div>
      </div>

      <button
        type="button"
        onClick={onReset}
        className="group absolute right-5 top-5 flex items-center gap-2 rounded-full border border-[var(--border)] bg-[var(--background)]/80 p-2.5 text-[10px] font-medium uppercase tracking-[0.14em] text-[var(--foreground)] backdrop-blur-sm transition-colors hover:border-[var(--foreground)] lg:px-4 lg:py-2"
      >
        <svg
          width="12"
          height="12"
          viewBox="0 0 24 24"
          fill="none"
          stroke="currentColor"
          strokeWidth="2"
          className="transition-transform duration-500 group-active:-rotate-180"
        >
          <path d="M3 12a9 9 0 1 0 3-6.7" />
          <path d="M3 4v5h5" />
        </svg>
        <span className="hidden lg:inline">Reset View</span>
      </button>
    </>
  );
}
