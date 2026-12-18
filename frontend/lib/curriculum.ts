import type {
  CitationData,
  GenerationTelemetry,
  RetrievalTelemetry,
  RetrievedBlock,
  TutorUIMessage,
} from "@/lib/types";

export type CurriculumModuleMeta = {
  id: "history" | "physics" | "logic" | "emerging_technologies";
  code: string;
  title: string;
  shortTitle: string;
  chunksCount: number;
  starterPrompt: string;
  summary: string;
};

export const CURRICULUM_MODULES: readonly CurriculumModuleMeta[] = [
  {
    id: "history",
    code: "HIST 1012",
    title: "History of Ethiopia & the Horn",
    shortTitle: "History",
    chunksCount: 197,
    starterPrompt:
      "Why was the royal prison of Amba-Gishen established, and during whose reign?",
    summary: "Ancient state formation, Solomonic restoration, Gadaa governance, and treaty history.",
  },
  {
    id: "physics",
    code: "PHYS 1011",
    title: "General Physics",
    shortTitle: "Physics",
    chunksCount: 168,
    starterPrompt:
      "State Kirchhoff's two circuit rules and the conservation laws they depend on.",
    summary: "Mechanics, fluid statics, thermodynamics, electromagnetism, and semiconductor diodes.",
  },
  {
    id: "logic",
    code: "PHIL 1011",
    title: "Logic & Critical Thinking",
    shortTitle: "Logic",
    chunksCount: 221,
    starterPrompt:
      "What distinguishes a sound deductive argument from a cogent inductive argument?",
    summary: "Argument structure, syllogisms, informal fallacies, definitions, and burden of proof.",
  },
  {
    id: "emerging_technologies",
    code: "EMTE 1012",
    title: "Emerging Technologies",
    shortTitle: "Emerging Tech",
    chunksCount: 92,
    starterPrompt: "What are the five key activities in the Big Data Value Chain?",
    summary: "IR 4.0 cyber-physical systems, AI, IoT architecture, AR/VR, and blockchain.",
  },
] as const;

const MODULE_BY_ID: Record<string, CurriculumModuleMeta> = Object.fromEntries(
  CURRICULUM_MODULES.map((mod) => [mod.id, mod])
);

export function getModuleMeta(docId: string | null | undefined): CurriculumModuleMeta | null {
  if (!docId) {
    return null;
  }
  const normalized = docId.trim().toLowerCase().replaceAll(" ", "_");
  return MODULE_BY_ID[normalized] ?? null;
}

export function getModuleDisplayName(docId: string | null | undefined): string {
  const meta = getModuleMeta(docId);
  if (meta) {
    return meta.title;
  }
  if (!docId || docId === "Unknown") {
    return "Unspecified Course";
  }
  return docId
    .replaceAll("_", " ")
    .replace(/\b\w/g, (ch) => ch.toUpperCase());
}

export function formatReadablePageSpan(source: {
  page_start: number;
  page_end: number;
  printed_page_start?: string | null;
  printed_page_end?: string | null;
}): string {
  const printedStart = source.printed_page_start?.trim();
  const printedEnd = source.printed_page_end?.trim();
  if (printedStart) {
    if (printedEnd && printedEnd !== printedStart) {
      return `pp. ${printedStart}–${printedEnd}`;
    }
    return `p. ${printedStart}`;
  }
  if (source.page_end > source.page_start) {
    return `pp. ${source.page_start}–${source.page_end}`;
  }
  return `p. ${source.page_start}`;
}

export function formatPageNumberList(pages: readonly number[] | undefined): string | null {
  if (!pages || pages.length === 0) {
    return null;
  }
  if (pages.length === 1) {
    return `p. ${pages[0]}`;
  }
  return `pp. ${pages.join(", ")}`;
}

export type CitationEntry = {
  ordinal: number;
  chunkId: string;
  block: RetrievedBlock | null;
  fallbackPageLabel: string | null;
  fallbackModule: string | null;
  cited: boolean;
};

export type MessageEvidence = {
  messageId: string;
  questionText: string;
  blocks: RetrievedBlock[];
  citations: Partial<CitationData> | null;
  retrievalTelemetry: RetrievalTelemetry | null;
  generationTelemetry: GenerationTelemetry | null;
  traceId: string | null;
  entries: CitationEntry[];
  ordinalByChunkId: Record<string, number>;
};

export function buildCitationIndex(
  blocks: RetrievedBlock[],
  citations: Partial<CitationData> | null
): {
  entries: CitationEntry[];
  ordinalByChunkId: Record<string, number>;
} {
  const ordinalByChunkId: Record<string, number> = {};
  const citedSet = new Set(citations?.cited_chunk_ids ?? []);
  const entries: CitationEntry[] = [];

  if (blocks.length > 0) {
    blocks.forEach((block, index) => {
      const ordinal = index + 1;
      ordinalByChunkId[block.chunk_id] = ordinal;
      for (const mergedId of block.merged_chunk_ids) {
        if (ordinalByChunkId[mergedId] === undefined) {
          ordinalByChunkId[mergedId] = ordinal;
        }
      }
      const isCited =
        citedSet.has(block.chunk_id) ||
        block.merged_chunk_ids.some((id) => citedSet.has(id));
      entries.push({
        ordinal,
        chunkId: block.chunk_id,
        block,
        fallbackPageLabel: formatReadablePageSpan(block),
        fallbackModule: block.doc_id,
        cited: isCited,
      });
    });
    return { entries, ordinalByChunkId };
  }

  // Fallback for persisted DB session reloads where only CitationData is stored
  const citedIds = citations?.cited_chunk_ids ?? [];
  const pageLabel = formatPageNumberList(citations?.page_numbers);
  citedIds.forEach((chunkId, index) => {
    const ordinal = index + 1;
    ordinalByChunkId[chunkId] = ordinal;
    entries.push({
      ordinal,
      chunkId,
      block: null,
      fallbackPageLabel: pageLabel,
      fallbackModule: citations?.module ?? null,
      cited: true,
    });
  });

  return { entries, ordinalByChunkId };
}

export function extractMessageEvidence(
  message: TutorUIMessage,
  precedingQuestion = ""
): MessageEvidence {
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

  const { entries, ordinalByChunkId } = buildCitationIndex(blocks, citations);

  return {
    messageId: message.id,
    questionText: precedingQuestion,
    blocks,
    citations,
    retrievalTelemetry,
    generationTelemetry,
    traceId,
    entries,
    ordinalByChunkId,
  };
}

/**
 * Replace complete `[chunk_id=<id>]` markers with interactive inline markdown links
 * `#cite-<chunkId>` so ReactMarkdown renders accessible clickable `[1]` superscripts,
 * while stripping partial trailing `[chunk_id=` prefixes mid-stream to avoid flicker.
 */
export function transformInlineCitationsForMarkdown(
  rawText: string,
  ordinalByChunkId: Record<string, number>
): string {
  // Strip incomplete streaming tag at the end of buffer (e.g. "[chunk" or "[chunk_id=abc")
  const withoutTrailingPartial = rawText.replace(/\[(?:c(?:h(?:u(?:n(?:k(?:_(?:i(?:d(?:=[^\]]*)?)?)?)?)?)?)?)?)?$/, "");

  const knownOrder: string[] = [];
  const resolveOrdinal = (chunkId: string): number => {
    if (ordinalByChunkId[chunkId] !== undefined) {
      return ordinalByChunkId[chunkId];
    }
    const existingIdx = knownOrder.indexOf(chunkId);
    if (existingIdx !== -1) {
      return existingIdx + 1;
    }
    knownOrder.push(chunkId);
    return Object.keys(ordinalByChunkId).length + knownOrder.length;
  };

  return withoutTrailingPartial.replace(
    /\[chunk_id=([A-Za-z0-9_-]+)\]/g,
    (_full, chunkId: string) => {
      const ord = resolveOrdinal(chunkId);
      return `[\\[${ord}\\]](#cite-${chunkId})`;
    }
  );
}
