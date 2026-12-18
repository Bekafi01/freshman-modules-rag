"use client";

import { useEffect, useId, useRef, useState } from "react";
import { BookMarked, CheckCircle2, FileText, Gauge, X } from "lucide-react";

import {
  formatReadablePageSpan,
  getModuleDisplayName,
  type MessageEvidence,
} from "@/lib/curriculum";

type EvidenceInspectorProps = {
  evidence: MessageEvidence | null;
  highlightedChunkId: string | null;
  onSelectChunk: (chunkId: string) => void;
  onCloseMobile?: () => void;
};

export function EvidenceInspector({
  evidence,
  highlightedChunkId,
  onSelectChunk,
  onCloseMobile,
}: EvidenceInspectorProps) {
  const [activeTab, setActiveTab] = useState<"passages" | "diagnostics">("passages");
  const baseId = useId();
  const passagesTabId = `${baseId}-passages-tab`;
  const diagnosticsTabId = `${baseId}-diagnostics-tab`;
  const passagesPanelId = `${baseId}-passages-panel`;
  const diagnosticsPanelId = `${baseId}-diagnostics-panel`;

  const passagesTabRef = useRef<HTMLButtonElement | null>(null);
  const diagnosticsTabRef = useRef<HTMLButtonElement | null>(null);
  const cardRefs = useRef<Record<string, HTMLElement | null>>({});

  useEffect(() => {
    if (!highlightedChunkId) {
      return;
    }
    const target = cardRefs.current[highlightedChunkId];
    if (target) {
      target.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  }, [highlightedChunkId]);

  const handleTabKeyDown = (e: React.KeyboardEvent<HTMLButtonElement>) => {
    if (e.key === "ArrowRight" || e.key === "ArrowLeft" || e.key === "Home" || e.key === "End") {
      e.preventDefault();
      if (activeTab === "passages") {
        setActiveTab("diagnostics");
        diagnosticsTabRef.current?.focus();
      } else {
        setActiveTab("passages");
        passagesTabRef.current?.focus();
      }
    }
  };

  const passageCount = evidence?.entries.length ?? 0;

  return (
    <div className="flex h-full min-h-0 flex-col bg-[var(--paper-rail)] text-[var(--ink-primary)]">
      {/* Inspector Header */}
      <div className="flex items-center justify-between border-b border-[var(--border-hairline)] px-4 py-3">
        <div className="min-w-0">
          <h2 className="font-serif text-base font-semibold tracking-tight text-[var(--ink-primary)]">
            Evidence Inspector
          </h2>
          {evidence?.questionText && (
            <p className="truncate text-xs text-[var(--ink-muted)]">{evidence.questionText}</p>
          )}
        </div>
        {onCloseMobile && (
          <button
            type="button"
            onClick={onCloseMobile}
            aria-label="Close evidence inspector"
            className="rounded-md p-1.5 text-[var(--ink-muted)] hover:bg-[var(--paper-hover)] hover:text-[var(--ink-primary)]"
          >
            <X className="h-4 w-4" aria-hidden="true" />
          </button>
        )}
      </div>

      {/* Accessible ARIA Tablist */}
      <div
        role="tablist"
        aria-label="Evidence inspection views"
        className="flex border-b border-[var(--border-hairline)] bg-[var(--paper-card)] px-2"
      >
        <button
          ref={passagesTabRef}
          id={passagesTabId}
          type="button"
          role="tab"
          aria-selected={activeTab === "passages"}
          tabIndex={activeTab === "passages" ? 0 : -1}
          onClick={() => setActiveTab("passages")}
          onKeyDown={handleTabKeyDown}
          className={`workbench-tab inline-flex min-h-10 items-center gap-1.5 px-3 py-2 text-xs font-semibold transition ${
            activeTab === "passages"
              ? "text-[var(--accent-terracotta)]"
              : "text-[var(--ink-muted)] hover:text-[var(--ink-primary)]"
          }`}
        >
          <BookMarked className="h-3.5 w-3.5" aria-hidden="true" />
          <span>Passages ({passageCount})</span>
        </button>

        <button
          ref={diagnosticsTabRef}
          id={diagnosticsTabId}
          type="button"
          role="tab"
          aria-selected={activeTab === "diagnostics"}
          tabIndex={activeTab === "diagnostics" ? 0 : -1}
          onClick={() => setActiveTab("diagnostics")}
          onKeyDown={handleTabKeyDown}
          className={`workbench-tab inline-flex min-h-10 items-center gap-1.5 px-3 py-2 text-xs font-semibold transition ${
            activeTab === "diagnostics"
              ? "text-[var(--accent-terracotta)]"
              : "text-[var(--ink-muted)] hover:text-[var(--ink-primary)]"
          }`}
        >
          <Gauge className="h-3.5 w-3.5" aria-hidden="true" />
          <span>Diagnostics</span>
        </button>
      </div>

      {/* Tab Panel 1: Grounding Passages */}
      <div
        id={passagesPanelId}
        role="tabpanel"
        aria-labelledby={passagesTabId}
        hidden={activeTab !== "passages"}
        tabIndex={0}
        className="pane-scroll min-h-0 flex-1 overflow-y-auto p-4"
      >
        {!evidence || evidence.entries.length === 0 ? (
          <div className="rounded-xl border border-dashed border-[var(--border-hairline)] bg-[var(--paper-card)] p-5 text-center">
            <FileText
              className="mx-auto mb-2 h-6 w-6 text-[var(--ink-muted)]"
              aria-hidden="true"
            />
            <p className="font-serif text-sm font-semibold text-[var(--ink-primary)]">
              No passages selected
            </p>
            <p className="mt-1 text-xs text-[var(--ink-muted)]">
              Submit a curriculum query or click any inline citation marker to inspect the textbook
              passage and printed page span.
            </p>
          </div>
        ) : (
          <div className="space-y-3">
            {evidence.entries.map((entry) => {
              const block = entry.block;
              const isHighlighted =
                highlightedChunkId === entry.chunkId ||
                (block?.merged_chunk_ids.includes(highlightedChunkId ?? "") ?? false);
              const moduleLabel = getModuleDisplayName(
                block?.doc_id ?? entry.fallbackModule
              );
              const pageLabel = block
                ? formatReadablePageSpan(block)
                : (entry.fallbackPageLabel ?? "Page verified");

              return (
                <article
                  key={entry.chunkId}
                  ref={(el) => {
                    cardRefs.current[entry.chunkId] = el;
                    if (block) {
                      for (const mergedId of block.merged_chunk_ids) {
                        cardRefs.current[mergedId] = el;
                      }
                    }
                  }}
                  onClick={() => onSelectChunk(entry.chunkId)}
                  className={`cursor-pointer rounded-xl border bg-[var(--paper-card)] p-3.5 transition ${
                    isHighlighted
                      ? "passage-pulse border-[var(--accent-terracotta)] ring-1 ring-[var(--accent-terracotta)]/40"
                      : "border-[var(--border-hairline)] hover:border-[var(--ink-muted)]/50"
                  }`}
                >
                  <div className="flex flex-wrap items-start justify-between gap-2">
                    <div className="flex min-w-0 items-center gap-2">
                      <span
                        className={`inline-flex min-h-6 min-w-6 items-center justify-center rounded px-1.5 font-mono text-xs font-semibold ${
                          entry.cited
                            ? "bg-[var(--accent-terracotta)] text-white"
                            : "border border-[var(--border-hairline)] bg-[var(--paper-rail)] text-[var(--ink-muted)]"
                        }`}
                      >
                        [{entry.ordinal}]
                      </span>
                      <div className="min-w-0">
                        <p className="truncate text-xs font-semibold text-[var(--ink-primary)]">
                          {moduleLabel}
                        </p>
                        <p className="font-mono text-[11px] text-[var(--ink-muted)]">
                          {pageLabel}
                          {block?.section_path ? ` · ${block.section_path}` : ""}
                        </p>
                      </div>
                    </div>

                    <div className="flex flex-wrap items-center gap-1">
                      {entry.cited && (
                        <span className="inline-flex items-center gap-1 rounded border border-[var(--accent-pine)]/30 bg-[var(--accent-pine-soft)] px-1.5 py-0.5 text-[11px] font-medium text-[var(--accent-pine)]">
                          <CheckCircle2 className="h-3 w-3" aria-hidden="true" />
                          <span>Cited</span>
                        </span>
                      )}
                      {block?.is_expanded && (
                        <span className="rounded border border-[var(--border-hairline)] bg-[var(--paper-rail)] px-1.5 py-0.5 text-[11px] text-[var(--ink-muted)]">
                          +Neighbor
                        </span>
                      )}
                    </div>
                  </div>

                  {block ? (
                    <p className="mt-2.5 whitespace-pre-wrap text-xs leading-relaxed text-[var(--ink-primary)]">
                      {block.content}
                    </p>
                  ) : (
                    <p className="mt-2 text-xs italic text-[var(--ink-muted)]">
                      Verified reference from saved session archive (chunk `{entry.chunkId}`).
                    </p>
                  )}

                  <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2 border-t border-[var(--border-hairline)]/70 pt-2 font-mono text-[10px] text-[var(--ink-muted)]">
                    <span className="truncate">id:{entry.chunkId}</span>
                    {block && (
                      <span>
                        {block.block_type} · {block.token_count} tok
                      </span>
                    )}
                  </div>
                </article>
              );
            })}
          </div>
        )}
      </div>

      {/* Tab Panel 2: Retrieval & Generation Diagnostics */}
      <div
        id={diagnosticsPanelId}
        role="tabpanel"
        aria-labelledby={diagnosticsTabId}
        hidden={activeTab !== "diagnostics"}
        tabIndex={0}
        className="pane-scroll min-h-0 flex-1 overflow-y-auto p-4"
      >
        {!evidence ? (
          <p className="text-xs text-[var(--ink-muted)]">
            Select or run a query turn to inspect Neon pgvector, RRF, and LLM telemetry.
          </p>
        ) : (
          <div className="space-y-4">
            <section className="rounded-xl border border-[var(--border-hairline)] bg-[var(--paper-card)] p-3.5">
              <h3 className="font-serif text-xs font-semibold uppercase tracking-wider text-[var(--ink-muted)]">
                Stage 4 Retrieval
              </h3>
              {evidence.retrievalTelemetry ? (
                <dl className="mt-2.5 grid grid-cols-2 gap-x-3 gap-y-2 text-xs">
                  <div>
                    <dt className="text-[var(--ink-muted)]">Mode</dt>
                    <dd className="font-mono font-medium">
                      {evidence.retrievalTelemetry.retrieval_mode}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-[var(--ink-muted)]">Course Scope</dt>
                    <dd className="font-mono font-medium">
                      {evidence.retrievalTelemetry.effective_module ?? "all"}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-[var(--ink-muted)]">Dense / Lexical</dt>
                    <dd className="font-mono font-medium">
                      {evidence.retrievalTelemetry.dense_hits} /{" "}
                      {evidence.retrievalTelemetry.strict_lexical_hits}
                      {evidence.retrievalTelemetry.relaxed_lexical_used
                        ? ` (+${evidence.retrievalTelemetry.relaxed_lexical_hits} OR)`
                        : ""}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-[var(--ink-muted)]">Reranker</dt>
                    <dd className="font-mono font-medium">
                      {evidence.retrievalTelemetry.rerank_applied
                        ? "applied"
                        : (evidence.retrievalTelemetry.rerank_skipped_reason ?? "off")}
                    </dd>
                  </div>
                  <div className="col-span-2">
                    <dt className="text-[var(--ink-muted)]">Timings (embed / db / rerank / total)</dt>
                    <dd className="font-mono font-medium">
                      {evidence.retrievalTelemetry.embed_ms.toFixed(1)}ms /{" "}
                      {evidence.retrievalTelemetry.db_ms.toFixed(1)}ms /{" "}
                      {evidence.retrievalTelemetry.rerank_ms.toFixed(1)}ms /{" "}
                      {evidence.retrievalTelemetry.total_ms.toFixed(1)}ms
                    </dd>
                  </div>
                </dl>
              ) : (
                <p className="mt-2 text-xs text-[var(--ink-muted)]">
                  Telemetry unavailable for historical session reload.
                </p>
              )}
            </section>

            <section className="rounded-xl border border-[var(--border-hairline)] bg-[var(--paper-card)] p-3.5">
              <h3 className="font-serif text-xs font-semibold uppercase tracking-wider text-[var(--ink-muted)]">
                Stage 5 Generation
              </h3>
              {evidence.generationTelemetry ? (
                <dl className="mt-2.5 grid grid-cols-2 gap-x-3 gap-y-2 text-xs">
                  <div>
                    <dt className="text-[var(--ink-muted)]">Provider</dt>
                    <dd className="font-mono font-medium">
                      {evidence.generationTelemetry.provider_used}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-[var(--ink-muted)]">Model</dt>
                    <dd className="truncate font-mono font-medium">
                      {evidence.generationTelemetry.model_used}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-[var(--ink-muted)]">Cache / TTFT</dt>
                    <dd className="font-mono font-medium">
                      {evidence.generationTelemetry.cache_hit ? "HIT" : "MISS"} ·{" "}
                      {evidence.generationTelemetry.ttft_ms !== null &&
                      evidence.generationTelemetry.ttft_ms !== undefined
                        ? `${evidence.generationTelemetry.ttft_ms.toFixed(0)}ms`
                        : "n/a"}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-[var(--ink-muted)]">Tokens (in / out)</dt>
                    <dd className="font-mono font-medium">
                      {evidence.generationTelemetry.input_tokens} /{" "}
                      {evidence.generationTelemetry.output_tokens}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-[var(--ink-muted)]">Estimated Cost</dt>
                    <dd className="font-mono font-medium">
                      ${evidence.generationTelemetry.estimated_cost_usd.toFixed(6)}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-[var(--ink-muted)]">Prompt Version</dt>
                    <dd className="truncate font-mono font-medium">
                      {evidence.generationTelemetry.prompt_version}
                    </dd>
                  </div>
                  {evidence.generationTelemetry.guardrail_flags.length > 0 && (
                    <div className="col-span-2">
                      <dt className="text-[var(--ink-muted)]">Guardrail Flags</dt>
                      <dd className="mt-1 flex flex-wrap gap-1 font-mono text-[11px]">
                        {evidence.generationTelemetry.guardrail_flags.map((flag) => (
                          <span
                            key={flag}
                            className="rounded border border-[var(--border-hairline)] bg-[var(--paper-rail)] px-1.5 py-0.5"
                          >
                            {flag}
                          </span>
                        ))}
                      </dd>
                    </div>
                  )}
                  <div className="col-span-2">
                    <dt className="text-[var(--ink-muted)]">Trace ID</dt>
                    <dd className="truncate font-mono text-[11px] text-[var(--ink-muted)]">
                      {evidence.generationTelemetry.trace_id}
                    </dd>
                  </div>
                </dl>
              ) : (
                <p className="mt-2 text-xs text-[var(--ink-muted)]">
                  Generation telemetry unavailable.
                </p>
              )}
            </section>

            {evidence.blocks.length > 0 && (
              <section className="rounded-xl border border-[var(--border-hairline)] bg-[var(--paper-card)] p-3.5">
                <h3 className="font-serif text-xs font-semibold uppercase tracking-wider text-[var(--ink-muted)]">
                  Passage Score Lineage
                </h3>
                <ul className="mt-2.5 space-y-2 font-mono text-[11px]">
                  {evidence.entries.map((entry) => (
                    <li
                      key={entry.chunkId}
                      className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-hairline)]/60 pb-1.5 last:border-none last:pb-0"
                    >
                      <span className="font-semibold text-[var(--ink-primary)]">
                        [{entry.ordinal}] {entry.chunkId.slice(0, 12)}
                      </span>
                      <span className="text-[var(--ink-muted)]">
                        {typeof entry.block?.rrf_score === "number"
                          ? `rrf=${entry.block.rrf_score.toFixed(4)}`
                          : "rrf=n/a"}
                        {typeof entry.block?.dense_score === "number"
                          ? ` · cos=${entry.block.dense_score.toFixed(3)}`
                          : ""}
                        {typeof entry.block?.rerank_score === "number"
                          ? ` · rrk=${entry.block.rerank_score.toFixed(3)}`
                          : ""}
                      </span>
                    </li>
                  ))}
                </ul>
              </section>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
