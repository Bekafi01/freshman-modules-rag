from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

import httpx
from pydantic import SecretStr

from api.config import Settings

RerankerProvider = Literal["none", "jina", "cohere"]

JINA_RERANK_URL = "https://api.jina.ai/v1/rerank"
COHERE_RERANK_URL = "https://api.cohere.com/v2/rerank"


@dataclass(frozen=True)
class RerankCandidate:
    """Candidate metadata and fusion scores passed into Stage 4 reranking."""

    index: int
    chunk_id: str
    text: str
    dense_score: float | None = None
    dense_rank: int | None = None
    lexical_score: float | None = None
    lexical_rank: int | None = None
    rrf_score: float = 0.0


@dataclass(frozen=True)
class RerankOutcome:
    """Result of reranking, including input-order fallback and degradation flags."""

    ordered_scores: list[tuple[int, float | None]]
    rerank_applied: bool
    skipped_reason: str | None = None
    degraded: bool = False
    degraded_reason: str | None = None


@runtime_checkable
class RerankerProtocol(Protocol):
    """Async reranking contract preserving lightweight RRF fallback."""

    async def rerank(
        self,
        query: str,
        candidates: Sequence[RerankCandidate],
        *,
        top_k: int,
    ) -> RerankOutcome: ...


def _default_rrf_outcome(
    candidates: Sequence[RerankCandidate],
    *,
    skipped_reason: str | None = None,
    degraded: bool = False,
    degraded_reason: str | None = None,
) -> RerankOutcome:
    return RerankOutcome(
        ordered_scores=[(cand.index, None) for cand in candidates],
        rerank_applied=False,
        skipped_reason=skipped_reason,
        degraded=degraded,
        degraded_reason=degraded_reason,
    )


def should_skip_rerank(
    candidates: Sequence[RerankCandidate],
    *,
    top_k: int,
    skip_confident: bool,
) -> str | None:
    """Return a skip reason when reranking would add latency without changing outcomes."""
    if not candidates:
        return "no_candidates"
    if len(candidates) <= top_k:
        return "candidates_within_top_k"
    if skip_confident and len(candidates) >= 2:
        top1 = candidates[0]
        top2 = candidates[1]
        is_consensus_top = (
            top1.dense_rank == 1
            and top1.lexical_rank == 1
            and top1.dense_score is not None
            and top1.dense_score >= 0.78
        )
        clear_margin = top2.rrf_score <= 0.0 or (top1.rrf_score - top2.rrf_score) >= 0.001
        if is_consensus_top and clear_margin:
            return "confident_consensus_top_hit"
    return None


def is_low_confidence(
    candidates: Sequence[RerankCandidate],
    outcome: RerankOutcome,
    *,
    reranker_min_score: float,
    dense_min_score: float,
    strict_lexical_hits: int | None = None,
) -> bool:
    """Return True when neither rerank score nor dense/lexical evidence clears thresholds."""
    if not candidates or not outcome.ordered_scores:
        return True

    if outcome.rerank_applied:
        valid_scores = [score for _, score in outcome.ordered_scores if score is not None]
        if not valid_scores:
            return True
        return max(valid_scores) < reranker_min_score

    resolved_strict_hits = (
        strict_lexical_hits
        if strict_lexical_hits is not None
        else sum(1 for cand in candidates if cand.lexical_rank is not None)
    )
    if resolved_strict_hits > 0:
        return False

    dense_scores = [cand.dense_score for cand in candidates if cand.dense_score is not None]
    if not dense_scores:
        return True
    return max(dense_scores) < dense_min_score


class NoOpReranker:
    """Zero-latency reranker returning input RRF order cleanly."""

    async def rerank(
        self,
        query: str,
        candidates: Sequence[RerankCandidate],
        *,
        top_k: int,
    ) -> RerankOutcome:
        _ = (query, top_k)
        return _default_rrf_outcome(candidates, skipped_reason="reranker_disabled")


class HostedCrossEncoderReranker:
    """Lightweight hosted HTTP reranker (Jina / Cohere) with strict timeout fallback."""

    def __init__(
        self,
        *,
        provider: Literal["jina", "cohere"],
        model: str,
        api_key: SecretStr,
        http_client: httpx.AsyncClient,
        timeout_seconds: float = 0.5,
        skip_confident: bool = True,
    ) -> None:
        self._provider = provider
        self._model = model
        self._api_key = api_key
        self._http_client = http_client
        self._timeout_seconds = timeout_seconds
        self._skip_confident = skip_confident

    async def rerank(
        self,
        query: str,
        candidates: Sequence[RerankCandidate],
        *,
        top_k: int,
    ) -> RerankOutcome:
        skip_reason = should_skip_rerank(
            candidates,
            top_k=top_k,
            skip_confident=self._skip_confident,
        )
        if skip_reason is not None:
            return _default_rrf_outcome(candidates, skipped_reason=skip_reason)

        url = JINA_RERANK_URL if self._provider == "jina" else COHERE_RERANK_URL
        payload: dict[str, Any] = {
            "model": self._model,
            "query": query,
            "documents": [cand.text for cand in candidates],
            "top_n": len(candidates),
        }
        headers = {
            "Authorization": f"Bearer {self._api_key.get_secret_value()}",
            "Content-Type": "application/json",
        }

        try:
            resp = await self._http_client.post(
                url,
                json=payload,
                headers=headers,
                timeout=self._timeout_seconds,
            )
            resp.raise_for_status()
            body = resp.json()
            raw_results = body["results"]
            if not isinstance(raw_results, list):
                raise TypeError("Expected 'results' list from reranker API.")

            by_pos: dict[int, float] = {}
            for item in raw_results:
                if not isinstance(item, dict):
                    raise TypeError("Expected reranker result entry object.")
                pos = int(item["index"])
                if not 0 <= pos < len(candidates):
                    raise ValueError(f"Reranker index out of bounds: {pos}")
                by_pos[pos] = float(item["relevance_score"])
        except httpx.TimeoutException:
            return _default_rrf_outcome(
                candidates,
                degraded=True,
                degraded_reason="reranker_timeout",
            )
        except httpx.HTTPStatusError as exc:
            return _default_rrf_outcome(
                candidates,
                degraded=True,
                degraded_reason=f"reranker_http_{exc.response.status_code}",
            )
        except httpx.HTTPError:
            return _default_rrf_outcome(
                candidates,
                degraded=True,
                degraded_reason="reranker_transport_error",
            )
        except (KeyError, TypeError, ValueError):
            return _default_rrf_outcome(
                candidates,
                degraded=True,
                degraded_reason="reranker_malformed_response",
            )

        ranked_positions = sorted(by_pos.keys(), key=lambda pos: by_pos[pos], reverse=True)
        ordered_scores: list[tuple[int, float | None]] = [
            (candidates[pos].index, by_pos[pos]) for pos in ranked_positions
        ]
        # Append any candidates omitted by the upstream API in original RRF order
        seen_positions = set(ranked_positions)
        for pos, cand in enumerate(candidates):
            if pos not in seen_positions:
                ordered_scores.append((cand.index, None))

        return RerankOutcome(
            ordered_scores=ordered_scores,
            rerank_applied=True,
            skipped_reason=None,
            degraded=False,
            degraded_reason=None,
        )


def build_reranker(
    settings: Settings,
    *,
    http_client: httpx.AsyncClient,
) -> RerankerProtocol:
    """Instantiate the configured hosted reranker or fallback to NoOpReranker."""
    if (
        not settings.reranker_enabled
        or settings.reranker_provider == "none"
        or settings.reranker_api_key is None
        or not settings.reranker_api_key.get_secret_value().strip()
    ):
        return NoOpReranker()

    return HostedCrossEncoderReranker(
        provider=settings.reranker_provider,
        model=settings.reranker_model,
        api_key=settings.reranker_api_key,
        http_client=http_client,
        timeout_seconds=settings.reranker_timeout_seconds,
        skip_confident=settings.reranker_skip_confident,
    )
