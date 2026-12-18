import type { UIMessage } from "ai";

export type UserRole = "guest" | "student" | "instructor" | "admin";

export type BlockTypeFilter = "prose" | "table" | "math" | "code" | "list" | "mixed";

export type UserProfile = {
  user_id: string;
  email: string;
  role: UserRole;
  daily_token_limit: number;
  tokens_used_today: number;
};

export type RetrievedBlock = {
  chunk_id: string;
  merged_chunk_ids: string[];
  doc_id: string;
  section_path: string;
  block_type: string;
  content: string;
  page_start: number;
  page_end: number;
  printed_page_start?: string | null;
  printed_page_end?: string | null;
  token_count: number;
  is_expanded: boolean;
  dense_score?: number | null;
  dense_rank?: number | null;
  lexical_score?: number | null;
  lexical_rank?: number | null;
  rrf_score?: number | null;
  rerank_score?: number | null;
};

export type RetrievalTelemetry = {
  normalized_query: string;
  effective_module?: string | null;
  auto_detected_module?: string | null;
  block_type?: BlockTypeFilter | null;
  retrieval_mode: "hybrid" | "lexical_fallback";
  candidate_count: number;
  dense_hits: number;
  strict_lexical_hits: number;
  relaxed_lexical_used: boolean;
  relaxed_lexical_hits: number;
  rerank_applied: boolean;
  rerank_skipped_reason?: string | null;
  low_confidence: boolean;
  degraded: boolean;
  degraded_reason?: string | null;
  expanded_blocks_count: number;
  total_context_tokens: number;
  embed_ms: number;
  db_ms: number;
  rerank_ms: number;
  expand_ms: number;
  total_ms: number;
};

export type CitationData = {
  module: string;
  page_numbers: number[];
  cited_chunk_ids: string[];
  confidence: "high" | "medium" | "low";
  refused: boolean;
  citation_verified: boolean;
};

export type GenerationTelemetry = {
  trace_id: string;
  prompt_version: string;
  provider_used: string;
  model_used: string;
  cache_hit: boolean;
  ttft_ms?: number | null;
  generation_ms: number;
  input_tokens: number;
  output_tokens: number;
  estimated_cost_usd: number;
  citation_verified: boolean;
  stripped_citations_count: number;
  guardrail_flags: string[];
  degraded_mode?: string | null;
};

export type ChatSession = {
  session_id: string;
  title: string;
  module_filter?: string | null;
  created_at: string;
  updated_at: string;
};

export type ChatMessageRecord = {
  message_id: string;
  role: "user" | "assistant";
  content: string;
  trace_id?: string | null;
  citations?: Partial<CitationData> | null;
  created_at: string;
};

export type SessionDetailResponse = {
  session: ChatSession;
  messages: ChatMessageRecord[];
};

export type TutorDataParts = {
  retrieval: {
    trace_id: string;
    prompt_version?: string;
    blocks: RetrievedBlock[];
    telemetry: RetrievalTelemetry | null;
  };
  citations: CitationData;
  telemetry: {
    trace_id: string;
    latency_ms: number;
    generation_telemetry: GenerationTelemetry;
  };
};

export type TutorUIMessage = UIMessage<never, TutorDataParts>;
