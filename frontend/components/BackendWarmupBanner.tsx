"use client";

import { useEffect, useState } from "react";
import { Activity, CheckCircle2, Loader2 } from "lucide-react";

type HealthState = "checking" | "waking" | "ready";

export function BackendWarmupBanner() {
  const [state, setState] = useState<HealthState>("checking");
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

  if (state === "checking") {
    return null;
  }

  if (state === "ready") {
    return (
      <div className="flex items-center gap-2 border-b border-slate-800/80 bg-slate-900/60 px-4 py-1.5 text-xs text-slate-400">
        <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" aria-hidden="true" />
        <span>
          Neon pgvector retrieval online
          {vectorCount !== null ? ` (${vectorCount.toLocaleString()} indexed chunks)` : ""}
        </span>
      </div>
    );
  }

  return (
    <div
      role="status"
      aria-live="polite"
      className="flex items-center gap-2.5 border-b border-amber-500/30 bg-amber-500/10 px-4 py-2 text-xs font-medium text-amber-200"
    >
      <Loader2 className="h-4 w-4 animate-spin text-amber-300" aria-hidden="true" />
      <Activity className="h-3.5 w-3.5 text-amber-300" aria-hidden="true" />
      <span>Waking retrieval engine &amp; Neon Postgres...</span>
    </div>
  );
}
