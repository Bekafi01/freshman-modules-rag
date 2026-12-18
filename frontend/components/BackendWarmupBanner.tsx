"use client";

import { useEffect, useState } from "react";
import { Activity, CheckCircle2, Loader2 } from "lucide-react";

export type BackendHealthState = "checking" | "waking" | "ready";

export function useBackendHealth(): {
  state: BackendHealthState;
  vectorCount: number | null;
} {
  const [state, setState] = useState<BackendHealthState>("checking");
  const [vectorCount, setVectorCount] = useState<number | null>(null);

  useEffect(() => {
    let active = true;
    let timer: ReturnType<typeof setTimeout> | null = null;

    const probeHealth = async () => {
      try {
        const res = await fetch("/api/health", { cache: "no-store" });
        if (!active) {
          return;
        }
        if (res.ok) {
          const data = (await res.json()) as { status?: string; vector_count?: number };
          if (data.status === "ok") {
            setVectorCount(typeof data.vector_count === "number" ? data.vector_count : null);
            setState("ready");
            return;
          }
        }
        setState("waking");
      } catch {
        if (!active) {
          return;
        }
        setState("waking");
      }
      timer = setTimeout(probeHealth, 3000);
    };

    const slowNotice = setTimeout(() => {
      setState((prev) => (prev === "checking" ? "waking" : prev));
    }, 1200);

    void probeHealth();

    return () => {
      active = false;
      clearTimeout(slowNotice);
      if (timer) {
        clearTimeout(timer);
      }
    };
  }, []);

  return { state, vectorCount };
}

export function BackendStatusPill({
  state,
  vectorCount,
}: {
  state: BackendHealthState;
  vectorCount: number | null;
}) {
  if (state === "checking") {
    return (
      <span className="hidden items-center gap-1.5 rounded-full border border-[var(--border-hairline)] bg-[var(--paper-card)] px-2.5 py-1 text-xs text-[var(--ink-muted)] md:inline-flex">
        <Loader2 className="h-3 w-3 animate-spin" aria-hidden="true" />
        <span>Checking engine</span>
      </span>
    );
  }

  if (state === "ready") {
    return (
      <span
        title="Neon pgvector & FastAPI retrieval online"
        className="hidden items-center gap-1.5 rounded-full border border-[var(--border-hairline)] bg-[var(--paper-card)] px-2.5 py-1 text-xs font-medium text-[var(--accent-pine)] md:inline-flex"
      >
        <CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" />
        <span>Engine ready</span>
        {vectorCount !== null && (
          <span className="font-mono text-[11px] text-[var(--ink-muted)]">
            · {vectorCount}
          </span>
        )}
      </span>
    );
  }

  return (
    <span className="inline-flex items-center gap-1.5 rounded-full border border-[var(--accent-amber)]/40 bg-[var(--accent-amber-soft)] px-2.5 py-1 text-xs font-medium text-[var(--accent-amber)]">
      <Loader2 className="h-3 w-3 animate-spin" aria-hidden="true" />
      <span>Waking…</span>
    </span>
  );
}

export function BackendWakingStrip({ state }: { state: BackendHealthState }) {
  if (state !== "waking") {
    return null;
  }

  return (
    <div
      role="status"
      aria-live="polite"
      className="flex items-center gap-2 border-b border-[var(--border-hairline)] bg-[var(--accent-amber-soft)] px-4 py-1.5 text-xs font-medium text-[var(--accent-amber)]"
    >
      <Activity className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
      <span>Waking retrieval engine &amp; Neon Postgres… Initial responses may take a few seconds.</span>
    </div>
  );
}

export function BackendWarmupBanner() {
  const { state, vectorCount } = useBackendHealth();
  return (
    <>
      <BackendStatusPill state={state} vectorCount={vectorCount} />
      <BackendWakingStrip state={state} />
    </>
  );
}
