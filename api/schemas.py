from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from src.auth import UserRole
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
    session_id: str | None = Field(default=None, max_length=128)


class CitedAnswer(BaseModel):
    answer: str = Field(description="Direct answer grounded strictly in textbook context.")
    module: str = Field(description="Textbook module where the answer was found.")
    page_numbers: list[int] = Field(description="Exact page numbers supporting the answer.")
    confidence: Literal["high", "medium", "low"]
    cited_chunk_ids: list[str] = Field(default_factory=list)
    refused: bool = False


class GenerationTelemetry(BaseModel):
    trace_id: str
    prompt_version: str
    provider_used: str
    model_used: str
    cache_hit: bool = False
    ttft_ms: float | None = None
    generation_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0
    citation_verified: bool = True
    stripped_citations_count: int = 0
    guardrail_flags: list[str] = Field(default_factory=list)
    degraded_mode: str | None = None


class QueryResponse(CitedAnswer):
    latency_ms: float
    retrieval_telemetry: RetrievalTelemetry | None = None
    generation_telemetry: GenerationTelemetry | None = None


class FeedbackRequest(BaseModel):
    trace_id: str = Field(min_length=1, max_length=128)
    rating: Literal[-1, 1]
    category: str | None = Field(default=None, max_length=64)
    comment: str | None = Field(default=None, max_length=1000)
    session_id: str | None = Field(default=None, max_length=128)


class FeedbackResponse(BaseModel):
    feedback_id: str
    trace_id: str
    rating: Literal[-1, 1]
    status: Literal["recorded"] = "recorded"


class RegisterRequest(BaseModel):
    email: str = Field(min_length=5, max_length=254)
    password: str = Field(min_length=8, max_length=128)
    role: UserRole = "student"

    @field_validator("email")
    @classmethod
    def _validate_email(cls, value: str) -> str:
        cleaned = value.strip().lower()
        local, sep, domain = cleaned.partition("@")
        if not sep or not local or "." not in domain:
            raise ValueError("Invalid email address.")
        return cleaned


class LoginRequest(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=1, max_length=128)


class UserProfileResponse(BaseModel):
    user_id: str
    email: str
    role: UserRole
    daily_token_limit: int
    tokens_used_today: int = 0


class TokenResponse(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"
    user: UserProfileResponse


class SessionCreateRequest(BaseModel):
    title: str = Field(default="New Chat", min_length=1, max_length=120)
    module_filter: str | None = Field(default=None, max_length=100)


class SessionSummary(BaseModel):
    session_id: str
    title: str
    module_filter: str | None = None
    created_at: datetime
    updated_at: datetime


class ChatMessageItem(BaseModel):
    message_id: str
    role: Literal["user", "assistant"]
    content: str
    trace_id: str | None = None
    citations: dict[str, Any] | None = None
    created_at: datetime


class SessionDetailResponse(BaseModel):
    session: SessionSummary
    messages: list[ChatMessageItem]
