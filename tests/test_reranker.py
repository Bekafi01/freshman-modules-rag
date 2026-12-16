import httpx
import respx
from pydantic import SecretStr

from api.config import Settings
from src.reranker import (
    COHERE_RERANK_URL,
    JINA_RERANK_URL,
    HostedCrossEncoderReranker,
    NoOpReranker,
    RerankCandidate,
    RerankOutcome,
    build_reranker,
    is_low_confidence,
    should_skip_rerank,
)


def _candidates() -> list[RerankCandidate]:
    return [
        RerankCandidate(
            index=0,
            chunk_id="c0",
            text="First candidate",
            dense_score=0.65,
            dense_rank=2,
            lexical_score=0.2,
            lexical_rank=3,
            rrf_score=0.031,
        ),
        RerankCandidate(
            index=1,
            chunk_id="c1",
            text="Second candidate",
            dense_score=0.72,
            dense_rank=1,
            lexical_score=0.1,
            lexical_rank=5,
            rrf_score=0.030,
        ),
        RerankCandidate(
            index=2,
            chunk_id="c2",
            text="Third candidate",
            dense_score=0.50,
            dense_rank=4,
            lexical_score=0.4,
            lexical_rank=1,
            rrf_score=0.029,
        ),
    ]


async def test_noop_and_build_reranker_defaults() -> None:
    async with httpx.AsyncClient() as client:
        settings_off = Settings(_env_file=None, gemini_api_key=SecretStr("k"))
        reranker = build_reranker(settings_off, http_client=client)
        assert isinstance(reranker, NoOpReranker)

        settings_no_key = Settings(
            _env_file=None,
            gemini_api_key=SecretStr("k"),
            reranker_enabled=True,
            reranker_provider="jina",
            reranker_api_key=None,
        )
        assert isinstance(build_reranker(settings_no_key, http_client=client), NoOpReranker)

        cands = _candidates()
        outcome = await reranker.rerank("query", cands, top_k=2)
        assert outcome.rerank_applied is False
        assert outcome.skipped_reason == "reranker_disabled"
        assert outcome.degraded is False
        assert outcome.ordered_scores == [(0, None), (1, None), (2, None)]


@respx.mock
async def test_hosted_jina_and_cohere_rerank_and_timeout_fallback() -> None:
    cands = _candidates()

    jina_route = respx.post(JINA_RERANK_URL).mock(
        return_value=httpx.Response(
            200,
            json={
                "results": [
                    {"index": 2, "relevance_score": 0.91},
                    {"index": 0, "relevance_score": 0.55},
                    {"index": 1, "relevance_score": 0.20},
                ]
            },
        )
    )
    async with httpx.AsyncClient() as client:
        jina = HostedCrossEncoderReranker(
            provider="jina",
            model="jina-reranker-v2-base-multilingual",
            api_key=SecretStr("jina-secret"),
            http_client=client,
            timeout_seconds=0.5,
        )
        outcome = await jina.rerank("force", cands, top_k=2)
        assert jina_route.called
        assert outcome.rerank_applied is True
        assert outcome.degraded is False
        assert outcome.ordered_scores == [(2, 0.91), (0, 0.55), (1, 0.20)]

    cohere_route = respx.post(COHERE_RERANK_URL).mock(
        return_value=httpx.Response(
            200,
            json={
                "results": [
                    {"index": 1, "relevance_score": 0.88},
                    {"index": 0, "relevance_score": 0.40},
                    {"index": 2, "relevance_score": 0.12},
                ]
            },
        )
    )
    async with httpx.AsyncClient() as client:
        cohere = HostedCrossEncoderReranker(
            provider="cohere",
            model="rerank-v3.5",
            api_key=SecretStr("cohere-secret"),
            http_client=client,
            timeout_seconds=0.5,
        )
        outcome_c = await cohere.rerank("force", cands, top_k=2)
        assert cohere_route.called
        assert outcome_c.rerank_applied is True
        assert outcome_c.ordered_scores[0] == (1, 0.88)

    respx.post(JINA_RERANK_URL).mock(side_effect=httpx.ReadTimeout("timed out"))
    async with httpx.AsyncClient() as client:
        jina_timeout = HostedCrossEncoderReranker(
            provider="jina",
            model="jina-reranker-v2-base-multilingual",
            api_key=SecretStr("jina-secret"),
            http_client=client,
            timeout_seconds=0.1,
        )
        degraded = await jina_timeout.rerank("force", cands, top_k=2)
        assert degraded.rerank_applied is False
        assert degraded.degraded is True
        assert degraded.degraded_reason == "reranker_timeout"
        assert degraded.ordered_scores == [(0, None), (1, None), (2, None)]


def test_confidence_skip_gate_and_low_confidence() -> None:
    confident = [
        RerankCandidate(
            index=0,
            chunk_id="c0",
            text="Exact match",
            dense_score=0.86,
            dense_rank=1,
            lexical_score=0.9,
            lexical_rank=1,
            rrf_score=2 / 61,
        ),
        RerankCandidate(
            index=1,
            chunk_id="c1",
            text="Runner up",
            dense_score=0.60,
            dense_rank=4,
            lexical_score=0.2,
            lexical_rank=4,
            rrf_score=2 / 64,
        ),
    ]
    assert should_skip_rerank(confident, top_k=1, skip_confident=True) == "confident_consensus_top_hit"
    assert should_skip_rerank(confident, top_k=4, skip_confident=True) == "candidates_within_top_k"
    assert should_skip_rerank(_candidates(), top_k=2, skip_confident=True) is None

    # Low confidence when reranker ran and max score < reranker_min_score
    low_rerank = RerankOutcome(
        ordered_scores=[(0, 0.12), (1, 0.05)],
        rerank_applied=True,
    )
    assert is_low_confidence(
        _candidates(),
        low_rerank,
        reranker_min_score=0.25,
        dense_min_score=0.45,
        strict_lexical_hits=2,
    ) is True

    # Low confidence when skipped/disabled and max dense < threshold with 0 strict lexical hits
    weak_dense = [
        RerankCandidate(index=0, chunk_id="c0", text="Weak", dense_score=0.31, dense_rank=1, rrf_score=0.01)
    ]
    assert is_low_confidence(
        weak_dense,
        RerankOutcome(ordered_scores=[(0, None)], rerank_applied=False),
        reranker_min_score=0.25,
        dense_min_score=0.45,
        strict_lexical_hits=0,
    ) is True
    assert is_low_confidence(
        weak_dense,
        RerankOutcome(ordered_scores=[(0, None)], rerank_applied=False),
        reranker_min_score=0.25,
        dense_min_score=0.45,
        strict_lexical_hits=1,
    ) is False
