import { createUIMessageStream, createUIMessageStreamResponse } from "ai";
import { NextResponse } from "next/server";

import {
  buildBackendAuthHeaders,
  extractBackendError,
  getBackendApiUrl,
} from "@/lib/backend";
import type {
  BlockTypeFilter,
  CitationData,
  GenerationTelemetry,
  RetrievalTelemetry,
  RetrievedBlock,
  TutorUIMessage,
} from "@/lib/types";

type IncomingMessage = TutorUIMessage & {
  content?: unknown;
};

type ChatBody = {
  messages?: IncomingMessage[];
  sessionId?: string | null;
  module?: string | null;
  blockType?: BlockTypeFilter | null;
  topK?: number;
};

function extractLatestQuestion(messages: IncomingMessage[] | undefined): string {
  if (!messages || messages.length === 0) {
    return "";
  }
  const lastUser = [...messages].reverse().find((m) => m.role === "user") ?? messages.at(-1);
  if (!lastUser) {
    return "";
  }
  if (Array.isArray(lastUser.parts) && lastUser.parts.length > 0) {
    const joined = lastUser.parts
      .filter((part): part is { type: "text"; text: string } => part.type === "text")
      .map((part) => part.text)
      .join("")
      .trim();
    if (joined) {
      return joined;
    }
  }
  if (typeof lastUser.content === "string") {
    return lastUser.content.trim();
  }
  return "";
}

function parseSseFrame(rawFrame: string): { event: string; data: string } | null {
  const lines = rawFrame.split(/\r?\n/);
  let eventName = "message";
  const dataLines: string[] = [];

  for (const line of lines) {
    if (!line.trim()) {
      continue;
    }
    if (line.startsWith("event:")) {
      eventName = line.slice("event:".length).trim();
    } else if (line.startsWith("data:")) {
      dataLines.push(line.slice("data:".length).trim());
    }
  }
  if (dataLines.length === 0) {
    return null;
  }
  return { event: eventName, data: dataLines.join("\n") };
}

export async function POST(request: Request): Promise<Response> {
  let body: ChatBody;
  try {
    body = (await request.json()) as ChatBody;
  } catch {
    return NextResponse.json({ error: "Invalid JSON request body." }, { status: 400 });
  }

  const question = extractLatestQuestion(body.messages);
  if (!question) {
    return NextResponse.json({ error: "Question must not be empty." }, { status: 400 });
  }

  const topK =
    typeof body.topK === "number" && Number.isFinite(body.topK)
      ? Math.min(8, Math.max(1, Math.round(body.topK)))
      : 4;

  const headers = await buildBackendAuthHeaders();

  let backendRes: Response;
  try {
    backendRes = await fetch(`${getBackendApiUrl()}/query/stream`, {
      method: "POST",
      headers,
      signal: request.signal,
      body: JSON.stringify({
        question,
        module: body.module?.trim() ? body.module.trim() : null,
        block_type: body.blockType ?? null,
        top_k: topK,
        session_id: body.sessionId?.trim() ? body.sessionId.trim() : null,
      }),
    });
  } catch {
    return NextResponse.json(
      { error: "Unable to reach the FastAPI retrieval engine. It may still be waking up." },
      { status: 503 }
    );
  }

  if (!backendRes.ok) {
    const detail = await extractBackendError(backendRes);
    const retryAfter = backendRes.headers.get("Retry-After");
    const responseHeaders = new Headers();
    if (retryAfter) {
      responseHeaders.set("Retry-After", retryAfter);
    }
    const friendly =
      backendRes.status === 429 && retryAfter
        ? `${detail} Retry in ${retryAfter}s.`
        : detail;
    return NextResponse.json(
      { error: friendly },
      { status: backendRes.status, headers: responseHeaders }
    );
  }

  if (!backendRes.body) {
    return NextResponse.json(
      { error: "Backend returned an empty SSE stream." },
      { status: 502 }
    );
  }

  const backendBody = backendRes.body;

  const stream = createUIMessageStream<TutorUIMessage>({
    execute: async ({ writer }) => {
      writer.write({ type: "start" });

      const textId = crypto.randomUUID();
      let textStarted = false;
      let textEnded = false;

      const handleEvent = (frameRaw: string) => {
        const parsedFrame = parseSseFrame(frameRaw);
        if (!parsedFrame) {
          return;
        }
        let payload: Record<string, unknown>;
        try {
          payload = JSON.parse(parsedFrame.data) as Record<string, unknown>;
        } catch {
          return;
        }

        if (parsedFrame.event === "retrieval") {
          const blocks = Array.isArray(payload.blocks)
            ? (payload.blocks as RetrievedBlock[])
            : [];
          const retrievalData = {
            trace_id: String(payload.trace_id ?? ""),
            prompt_version:
              typeof payload.prompt_version === "string" ? payload.prompt_version : undefined,
            blocks,
            telemetry: (payload.telemetry as RetrievalTelemetry | null) ?? null,
          };
          writer.write({
            type: "data-retrieval",
            data: retrievalData,
          });
          for (const block of blocks) {
            const pageLabel =
              block.page_end > block.page_start
                ? `p.${block.page_start}-${block.page_end}`
                : `p.${block.page_start}`;
            const section = block.section_path ? ` · ${block.section_path}` : "";
            writer.write({
              type: "source-document",
              sourceId: block.chunk_id,
              mediaType: "text/plain",
              title: `${block.doc_id}${section} (${pageLabel})`,
              filename: block.doc_id,
            });
          }
          return;
        }

        if (parsedFrame.event === "delta") {
          const deltaText = typeof payload.text === "string" ? payload.text : "";
          if (!deltaText) {
            return;
          }
          if (!textStarted) {
            writer.write({ type: "text-start", id: textId });
            textStarted = true;
          }
          writer.write({ type: "text-delta", id: textId, delta: deltaText });
          return;
        }

        if (parsedFrame.event === "citations") {
          if (textStarted && !textEnded) {
            writer.write({ type: "text-end", id: textId });
            textEnded = true;
          }
          writer.write({
            type: "data-citations",
            data: payload as unknown as CitationData,
          });
          return;
        }

        if (parsedFrame.event === "done") {
          if (textStarted && !textEnded) {
            writer.write({ type: "text-end", id: textId });
            textEnded = true;
          }
          const genTelemetry = payload.generation_telemetry as GenerationTelemetry | undefined;
          if (genTelemetry) {
            writer.write({
              type: "data-telemetry",
              data: {
                trace_id: String(payload.trace_id ?? genTelemetry.trace_id ?? ""),
                latency_ms: Number(payload.latency_ms ?? 0),
                generation_telemetry: genTelemetry,
              },
            });
          }
        }
      };

      const reader = backendBody.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      try {
        while (true) {
          const { value, done } = await reader.read();
          if (done) {
            break;
          }
          buffer += decoder.decode(value, { stream: true });
          const frames = buffer.split(/\r?\n\r?\n/);
          buffer = frames.pop() ?? "";
          for (const frame of frames) {
            if (frame.trim()) {
              handleEvent(frame);
            }
          }
        }
        buffer += decoder.decode();
        if (buffer.trim()) {
          handleEvent(buffer);
        }
      } finally {
        reader.releaseLock();
      }

      if (textStarted && !textEnded) {
        writer.write({ type: "text-end", id: textId });
      }
      writer.write({ type: "finish", finishReason: "stop" });
    },
    onError: (err) => (err instanceof Error ? err.message : "Streaming error occurred."),
  });

  return createUIMessageStreamResponse({ stream });
}
