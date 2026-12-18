"use client";

import { useState } from "react";
import ReactMarkdown from "react-markdown";
import {
  AlertTriangle,
  BookMarked,
  Check,
  CheckCircle2,
  ShieldAlert,
  ThumbsDown,
  ThumbsUp,
} from "lucide-react";

import {
  extractMessageEvidence,
  formatPageNumberList,
  getModuleDisplayName,
  transformInlineCitationsForMarkdown,
} from "@/lib/curriculum";
import type { TutorUIMessage } from "@/lib/types";

type MessageBubbleProps = {
  message: TutorUIMessage;
  precedingQuestion: string;
  sessionId: string | null;
  isInspected: boolean;
  onInspectTurn: (messageId: string, chunkId?: string) => void;
};

export function MessageBubble({
  message,
  precedingQuestion,
  sessionId,
  isInspected,
  onInspectTurn,
}: MessageBubbleProps) {
  const [feedbackRating, setFeedbackRating] = useState<-1 | 1 | null>(null);
  const [feedbackSaving, setFeedbackSaving] = useState(false);

  const textParts = message.parts
    .filter((p): p is { type: "text"; text: string } => p.type === "text")
    .map((p) => p.text)
    .join("");

  if (message.role === "user") {
    return (
      <div className="pt-4">
        <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--paper-rail)] px-4 py-3">
          <p className="mb-1 font-mono text-[11px] font-medium uppercase tracking-wider text-[var(--accent-terracotta)]">
            Inquiry
          </p>
          <p className="font-serif text-lg font-medium leading-snug text-[var(--ink-primary)]">
            {textParts}
          </p>
        </div>
      </div>
    );
  }

  const evidence = extractMessageEvidence(message, precedingQuestion);
  const { citations, retrievalTelemetry, generationTelemetry, traceId, entries, ordinalByChunkId } =
    evidence;

  const isRefused = citations?.refused === true;
  const isVerified = citations?.citation_verified === true;
  const isDegraded =
    retrievalTelemetry?.degraded === true ||
    generationTelemetry?.degraded_mode === "retrieval_only_fallback";

  const moduleDisplay =
    citations?.module && citations.module !== "Unknown"
      ? getModuleDisplayName(citations.module)
      : null;
  const pageListLabel = formatPageNumberList(citations?.page_numbers);

  const handleFeedback = async (rating: -1 | 1) => {
    if (!traceId || feedbackSaving || feedbackRating !== null) {
      return;
    }
    setFeedbackSaving(true);
    try {
      const res = await fetch("/api/feedback", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          trace_id: traceId,
          rating,
          session_id: sessionId,
        }),
      });
      if (res.ok) {
        setFeedbackRating(rating);
      }
    } finally {
      setFeedbackSaving(false);
    }
  };

  const markdownBody = transformInlineCitationsForMarkdown(textParts, ordinalByChunkId);

  return (
    <article
      aria-label="Study note answer"
      className={`border-b border-[var(--border-hairline)] pb-6 transition ${
        isInspected ? "border-l-2 border-l-[var(--accent-terracotta)] pl-4" : "pl-0"
      }`}
    >
      {/* Editorial Markdown Study Note */}
      <div className="academic-prose">
        <ReactMarkdown
          components={{
            a({ href, children }) {
              if (href && href.startsWith("#cite-")) {
                const chunkId = href.slice("#cite-".length);
                return (
                  <button
                    type="button"
                    onClick={() => onInspectTurn(message.id, chunkId)}
                    aria-label={`Inspect textbook source ${String(children)} (${chunkId})`}
                    className="mx-0.5 inline-flex -translate-y-0.5 items-center rounded border border-[var(--accent-terracotta)]/40 bg-[var(--accent-terracotta-soft)] px-1.5 py-0.5 font-mono text-[11px] font-semibold leading-none text-[var(--accent-terracotta)] transition hover:bg-[var(--accent-terracotta)] hover:text-white"
                  >
                    {children}
                  </button>
                );
              }
              return (
                <a
                  href={href}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="text-[var(--accent-cobalt)] underline underline-offset-2"
                >
                  {children}
                </a>
              );
            },
            code({ children, className }) {
              if (className) {
                return <code className={className}>{children}</code>;
              }
              return (
                <code className="rounded bg-[var(--paper-rail)] px-1.5 py-0.5 font-mono text-[0.85em] text-[var(--ink-primary)]">
                  {children}
                </code>
              );
            },
          }}
        >
          {markdownBody}
        </ReactMarkdown>
      </div>

      {/* Quiet Structured Study Note Footer */}
      <footer className="mt-4 flex flex-wrap items-center justify-between gap-2.5 pt-2 text-xs">
        <div className="flex flex-wrap items-center gap-2">
          {isRefused ? (
            <span className="inline-flex items-center gap-1 rounded-md border border-[var(--accent-terracotta)]/35 bg-[var(--accent-terracotta-soft)] px-2 py-1 font-medium text-[var(--accent-terracotta)]">
              <ShieldAlert className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Insufficient Textbook Evidence</span>
            </span>
          ) : isVerified ? (
            <span className="inline-flex items-center gap-1 rounded-md border border-[var(--accent-pine)]/35 bg-[var(--accent-pine-soft)] px-2 py-1 font-medium text-[var(--accent-pine)]">
              <CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Verified Grounding</span>
            </span>
          ) : null}

          {isDegraded && (
            <span className="inline-flex items-center gap-1 rounded-md border border-[var(--accent-amber)]/35 bg-[var(--accent-amber-soft)] px-2 py-1 font-medium text-[var(--accent-amber)]">
              <AlertTriangle className="h-3.5 w-3.5" aria-hidden="true" />
              <span>
                {generationTelemetry?.degraded_mode === "retrieval_only_fallback"
                  ? "Retrieval Excerpts Fallback"
                  : "Lexical Fallback"}
              </span>
            </span>
          )}

          {moduleDisplay && (
            <span className="font-medium text-[var(--ink-muted)]">
              {moduleDisplay}
              {pageListLabel ? ` · ${pageListLabel}` : ""}
            </span>
          )}

          {citations?.confidence && (
            <span className="font-mono text-[11px] text-[var(--ink-muted)]">
              · {citations.confidence} confidence
            </span>
          )}
        </div>

        <div className="flex items-center gap-2">
          {(entries.length > 0 || citations !== null || generationTelemetry !== null) && (
            <button
              type="button"
              onClick={() => onInspectTurn(message.id)}
              aria-pressed={isInspected}
              className={`inline-flex min-h-8 items-center gap-1.5 rounded-md border px-2.5 py-1 text-xs font-medium transition ${
                isInspected
                  ? "border-[var(--accent-terracotta)] bg-[var(--accent-terracotta-soft)] text-[var(--accent-terracotta)]"
                  : "border-[var(--border-hairline)] bg-[var(--paper-card)] text-[var(--ink-primary)] hover:bg-[var(--paper-hover)]"
              }`}
            >
              <BookMarked className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Sources ({entries.length})</span>
            </button>
          )}

          {traceId && (
            <div className="flex items-center gap-1">
              {feedbackRating !== null ? (
                <span className="inline-flex items-center gap-1 px-1.5 text-xs font-medium text-[var(--accent-pine)]">
                  <Check className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>Recorded</span>
                </span>
              ) : (
                <>
                  <button
                    type="button"
                    disabled={feedbackSaving}
                    onClick={() => void handleFeedback(1)}
                    aria-label="Mark study note helpful"
                    className="inline-flex min-h-8 min-w-8 items-center justify-center rounded-md border border-transparent text-[var(--ink-muted)] hover:border-[var(--border-hairline)] hover:bg-[var(--paper-card)] hover:text-[var(--accent-pine)]"
                  >
                    <ThumbsUp className="h-3.5 w-3.5" aria-hidden="true" />
                  </button>
                  <button
                    type="button"
                    disabled={feedbackSaving}
                    onClick={() => void handleFeedback(-1)}
                    aria-label="Mark study note unhelpful"
                    className="inline-flex min-h-8 min-w-8 items-center justify-center rounded-md border border-transparent text-[var(--ink-muted)] hover:border-[var(--border-hairline)] hover:bg-[var(--paper-card)] hover:text-[var(--accent-terracotta)]"
                  >
                    <ThumbsDown className="h-3.5 w-3.5" aria-hidden="true" />
                  </button>
                </>
              )}
            </div>
          )}
        </div>
      </footer>
    </article>
  );
}
