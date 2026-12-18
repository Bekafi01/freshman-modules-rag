"use client";

import { useState } from "react";
import ReactMarkdown from "react-markdown";
import { BookOpen, Check, ThumbsDown, ThumbsUp, User as UserIcon } from "lucide-react";

import { CitationDrawer } from "@/components/CitationDrawer";
import type {
  CitationData,
  GenerationTelemetry,
  RetrievalTelemetry,
  RetrievedBlock,
  TutorUIMessage,
} from "@/lib/types";

type MessageBubbleProps = {
  message: TutorUIMessage;
  sessionId: string | null;
};

function renderMarkdownWithChunkChips(rawText: string): string {
  return rawText.replace(/\[chunk_id=([A-Za-z0-9_-]+)\]/g, "`[chunk:$1]`");
}

export function MessageBubble({ message, sessionId }: MessageBubbleProps) {
  const [feedbackRating, setFeedbackRating] = useState<-1 | 1 | null>(null);
  const [feedbackSaving, setFeedbackSaving] = useState(false);

  const textParts = message.parts
    .filter((p): p is { type: "text"; text: string } => p.type === "text")
    .map((p) => p.text)
    .join("");

  let blocks: RetrievedBlock[] = [];
  let retrievalTelemetry: RetrievalTelemetry | null = null;
  let citations: Partial<CitationData> | null = null;
  let generationTelemetry: GenerationTelemetry | null = null;
  let traceId: string | null = null;

  for (const part of message.parts) {
    if (part.type === "data-retrieval") {
      blocks = part.data.blocks ?? [];
      retrievalTelemetry = part.data.telemetry ?? null;
      if (part.data.trace_id) {
        traceId = part.data.trace_id;
      }
    } else if (part.type === "data-citations") {
      citations = part.data;
    } else if (part.type === "data-telemetry") {
      generationTelemetry = part.data.generation_telemetry;
      if (part.data.trace_id) {
        traceId = part.data.trace_id;
      }
    }
  }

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

  if (message.role === "user") {
    return (
      <div className="flex justify-end">
        <div className="flex max-w-2xl items-start gap-2.5 rounded-2xl rounded-tr-sm border border-emerald-500/30 bg-emerald-500/15 px-4 py-3 text-sm text-slate-100">
          <p className="whitespace-pre-wrap leading-relaxed">{textParts}</p>
          <UserIcon className="mt-0.5 h-4 w-4 shrink-0 text-emerald-300" aria-hidden="true" />
        </div>
      </div>
    );
  }

  const processedText = renderMarkdownWithChunkChips(textParts);

  return (
    <div className="flex justify-start">
      <div className="w-full max-w-3xl rounded-2xl rounded-tl-sm border border-slate-800 bg-slate-900/85 p-4 text-sm text-slate-100 shadow-lg shadow-black/20">
        <div className="mb-2 flex items-center justify-between gap-2 text-xs text-slate-400">
          <span className="inline-flex items-center gap-1.5 font-medium text-emerald-400">
            <BookOpen className="h-3.5 w-3.5" aria-hidden="true" />
            Academic Tutor
          </span>
          {traceId && (
            <div className="flex items-center gap-1.5">
              {feedbackRating !== null ? (
                <span className="inline-flex items-center gap-1 text-emerald-300">
                  <Check className="h-3.5 w-3.5" aria-hidden="true" />
                  Recorded
                </span>
              ) : (
                <>
                  <button
                    type="button"
                    disabled={feedbackSaving}
                    onClick={() => void handleFeedback(1)}
                    aria-label="Mark answer helpful"
                    className="rounded-md p-1 text-slate-400 transition hover:bg-slate-800 hover:text-emerald-300 focus-visible:outline focus-visible:outline-2 focus-visible:outline-emerald-400"
                  >
                    <ThumbsUp className="h-3.5 w-3.5" aria-hidden="true" />
                  </button>
                  <button
                    type="button"
                    disabled={feedbackSaving}
                    onClick={() => void handleFeedback(-1)}
                    aria-label="Mark answer unhelpful"
                    className="rounded-md p-1 text-slate-400 transition hover:bg-slate-800 hover:text-rose-300 focus-visible:outline focus-visible:outline-2 focus-visible:outline-rose-400"
                  >
                    <ThumbsDown className="h-3.5 w-3.5" aria-hidden="true" />
                  </button>
                </>
              )}
            </div>
          )}
        </div>

        <div className="academic-prose text-slate-100">
          <ReactMarkdown
            components={{
              code({ children, className }) {
                const raw = String(children).trim();
                if (!className && raw.startsWith("[chunk:") && raw.endsWith("]")) {
                  return (
                    <span className="mx-0.5 inline-flex items-center rounded border border-emerald-500/40 bg-emerald-500/15 px-1.5 py-0.5 font-mono text-[11px] font-medium text-emerald-300">
                      {raw.slice(1, -1)}
                    </span>
                  );
                }
                return (
                  <code className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-xs text-amber-200">
                    {children}
                  </code>
                );
              },
            }}
          >
            {processedText}
          </ReactMarkdown>
        </div>

        <CitationDrawer
          blocks={blocks}
          citations={citations}
          retrievalTelemetry={retrievalTelemetry}
          generationTelemetry={generationTelemetry}
        />
      </div>
    </div>
  );
}
