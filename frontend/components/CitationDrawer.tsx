"use client";

import { AlertTriangle, BookMarked, CheckCircle2, ChevronRight, ShieldAlert } from "lucide-react";

import type { CitationData, GenerationTelemetry, RetrievalTelemetry, RetrievedBlock } from "@/lib/types";

type CitationDrawerProps = {
  blocks: RetrievedBlock[];
  citations: Partial<CitationData> | null;
  retrievalTelemetry: RetrievalTelemetry | null;
  generationTelemetry: GenerationTelemetry | null;
};

export function CitationDrawer({
  blocks,
  citations,
  retrievalTelemetry,
  generationTelemetry,
}: CitationDrawerProps) {
  const hasAnyEvidence = blocks.length > 0 || citations !== null || generationTelemetry !== null;
  if (!hasAnyEvidence) {
    return null;
  }

  const citedSet = new Set(citations?.cited_chunk_ids ?? []);
  const isRefused = citations?.refused === true;
  const isVerified = citations?.citation_verified === true;
  const isDegraded =
    retrievalTelemetry?.degraded === true ||
    generationTelemetry?.degraded_mode === "retrieval_only_fallback";

  const pagesLabel =
    citations?.page_numbers && citations.page_numbers.length > 0
      ? `Pages ${citations.page_numbers.join(", ")}`
      : null;

  return (
    <div className="mt-3 space-y-2 border-t border-slate-800/80 pt-3">
      <div className="flex flex-wrap items-center gap-2 text-xs">
        {isRefused ? (
          <span className="inline-flex items-center gap-1 rounded-full border border-rose-500/40 bg-rose-500/10 px-2.5 py-0.5 font-medium text-rose-200">
            <ShieldAlert className="h-3.5 w-3.5" aria-hidden="true" />
            Insufficient Evidence / Refused
          </span>
        ) : isVerified ? (
          <span className="inline-flex items-center gap-1 rounded-full border border-emerald-500/40 bg-emerald-500/10 px-2.5 py-0.5 font-medium text-emerald-300">
            <CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" />
            Verified Citations
          </span>
        ) : null}

        {isDegraded && (
          <span className="inline-flex items-center gap-1 rounded-full border border-amber-500/40 bg-amber-500/10 px-2.5 py-0.5 font-medium text-amber-200">
            <AlertTriangle className="h-3.5 w-3.5" aria-hidden="true" />
            {generationTelemetry?.degraded_mode === "retrieval_only_fallback"
              ? "Degraded Fallback (Retrieval Excerpts)"
              : "Degraded Mode (Lexical Fallback)"}
          </span>
        )}

        {citations?.module && citations.module !== "Unknown" && (
          <span className="rounded-md bg-slate-800 px-2 py-0.5 font-mono text-slate-200">
            {citations.module}
          </span>
        )}

        {pagesLabel && (
          <span className="rounded-md bg-slate-800 px-2 py-0.5 text-slate-300">{pagesLabel}</span>
        )}

        {generationTelemetry?.cache_hit && (
          <span className="rounded-md bg-sky-500/15 px-2 py-0.5 text-sky-300">Cache hit</span>
        )}
      </div>

      {blocks.length > 0 && (
        <details className="group rounded-xl border border-slate-800 bg-slate-950/70">
          <summary className="flex cursor-pointer list-none items-center justify-between gap-2 px-3 py-2 text-xs font-medium text-slate-300 hover:text-slate-100">
            <span className="flex items-center gap-2">
              <ChevronRight
                className="h-3.5 w-3.5 transition-transform group-open:rotate-90"
                aria-hidden="true"
              />
              <BookMarked className="h-3.5 w-3.5 text-emerald-400" aria-hidden="true" />
              <span>
                Retrieved Textbook Sources ({blocks.length})
                {citedSet.size > 0 ? ` · ${citedSet.size} cited` : ""}
              </span>
            </span>
            {generationTelemetry && (
              <span className="font-mono text-[11px] text-slate-500">
                {generationTelemetry.provider_used}/{generationTelemetry.model_used}
              </span>
            )}
          </summary>

          <div className="space-y-2.5 border-t border-slate-800/80 p-3">
            {blocks.map((block) => {
              const isCited =
                citedSet.has(block.chunk_id) ||
                block.merged_chunk_ids.some((id) => citedSet.has(id));
              const pageSpan =
                block.page_end > block.page_start
                  ? `Pages ${block.page_start}-${block.page_end}`
                  : `Page ${block.page_start}`;
              return (
                <article
                  key={block.chunk_id}
                  className={`rounded-lg border p-2.5 text-xs ${
                    isCited
                      ? "border-emerald-500/40 bg-emerald-950/20"
                      : "border-slate-800 bg-slate-900/60"
                  }`}
                >
                  <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-1.5">
                      <span className="font-semibold text-slate-200">{block.doc_id}</span>
                      <span className="text-slate-500">·</span>
                      <span className="text-slate-300">{pageSpan}</span>
                      {block.section_path && (
                        <>
                          <span className="text-slate-500">·</span>
                          <span className="text-slate-400">{block.section_path}</span>
                        </>
                      )}
                      {isCited && (
                        <span className="rounded bg-emerald-500/20 px-1.5 py-0.5 font-mono text-[10px] text-emerald-300">
                          cited
                        </span>
                      )}
                      {block.is_expanded && (
                        <span className="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] text-slate-400">
                          +neighbor
                        </span>
                      )}
                    </div>
                    <span className="font-mono text-[10px] text-slate-500">
                      {block.chunk_id}
                      {typeof block.rrf_score === "number"
                        ? ` · rrf=${block.rrf_score.toFixed(4)}`
                        : ""}
                      {typeof block.rerank_score === "number"
                        ? ` · rerank=${block.rerank_score.toFixed(3)}`
                        : ""}
                    </span>
                  </div>
                  <p className="whitespace-pre-wrap leading-relaxed text-slate-300">
                    {block.content}
                  </p>
                </article>
              );
            })}
          </div>
        </details>
      )}
    </div>
  );
}
