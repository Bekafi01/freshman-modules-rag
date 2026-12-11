from typing import Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: Literal["ok"]
    app_name: str
    environment: str
    vector_count: int


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    module: str | None = Field(default=None, max_length=100)
    top_k: int = Field(default=4, ge=1, le=8)


class CitedAnswer(BaseModel):
    answer: str = Field(description="Direct answer grounded strictly in textbook context.")
    module: str = Field(description="Textbook module where the answer was found.")
    page_numbers: list[int] = Field(description="Exact page numbers supporting the answer.")
    confidence: Literal["high", "medium", "low"]


class QueryResponse(CitedAnswer):
    latency_ms: float