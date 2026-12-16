from typing import Literal

from pydantic import BaseModel, Field

from src.schemas import BlockType


class HealthResponse(BaseModel):
    status: Literal["ok"]
    app_name: str
    environment: str
    vector_count: int


class RetrievedBlock(BaseModel):
    chunk_id: str
    merged_chunk_ids: list[str]
    doc_id: str
    section_path: str
    block_type: str
    content: str
    page_start: int
    page_end: int
    printed_page_start: str | None = None
    printed_page_end: str | None = None
    token_count: int
    is_expanded: bool = False
    dense_score: float | None = None
    dense_rank: int | None = None
    lexical_score: float | None = None
    lexical_rank: int | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None


class RetrievalTelemetry(BaseModel):
    normalized_query: str
    effective_module: str | None = None
    auto_detected_module: str | None = None
    block_type: BlockType | None = None
    retrieval_mode: Literal["hybrid", "lexical_fallback"] = "hybrid"
    candidate_count: int = 0
    dense_hits: int = 0
    strict_lexical_hits: int = 0
    relaxed_lexical_used: bool = False
    relaxed_lexical_hits: int = 0
    rerank_applied: bool = False
    rerank_skipped_reason: str | None = None
    low_confidence: bool = False
    degraded: bool = False
    degraded_reason: str | None = None
    expanded_blocks_count: int = 0
    total_context_tokens: int = 0
    embed_ms: float = 0.0
    db_ms: float = 0.0
    rerank_ms: float = 0.0
    expand_ms: float = 0.0
    total_ms: float = 0.0


class RetrieveRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    module: str | None = Field(default=None, max_length=100)
    block_type: BlockType | None = None
    top_k: int = Field(default=4, ge=1, le=8)


class RetrieveResponse(BaseModel):
    blocks: list[RetrievedBlock]
    telemetry: RetrievalTelemetry


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    module: str | None = Field(default=None, max_length=100)
    block_type: BlockType | None = None
    top_k: int = Field(default=4, ge=1, le=8)


class CitedAnswer(BaseModel):
    answer: str = Field(description="Direct answer grounded strictly in textbook context.")
    module: str = Field(description="Textbook module where the answer was found.")
    page_numbers: list[int] = Field(description="Exact page numbers supporting the answer.")
    confidence: Literal["high", "medium", "low"]


class QueryResponse(CitedAnswer):
    latency_ms: float
    retrieval_telemetry: RetrievalTelemetry | None = None
