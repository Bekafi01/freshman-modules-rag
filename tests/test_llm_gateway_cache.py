import httpx
import pytest
import respx
from fastapi import HTTPException
from pydantic import SecretStr

from api.config import Settings
from api.schemas import GenerationTelemetry, QueryResponse, RetrievedBlock
from src.llm_gateway import GROQ_CHAT_URL, OPENROUTER_CHAT_URL, LLMGateway
from src.response_cache import InMemoryTTLCache, build_response_cache_key


def _blocks() -> list[RetrievedBlock]:
    return [
        RetrievedBlock(
            chunk_id="c_hist_1",
            merged_chunk_ids=["c_hist_1"],
            doc_id="history",
            section_path="Unit 4 > Solomonic",
            block_type="prose",
            content="Yekuno-Amlak restored the Solomonic dynasty in 1270.",
            page_start=54,
            page_end=55,
            token_count=12,
        )
    ]


@respx.mock
async def test_gateway_400_fails_fast_without_retries_or_failover() -> None:
    settings = Settings(
        _env_file=None,
        gemini_api_key=SecretStr("gem-key"),
        groq_api_key=SecretStr("groq-key"),
        openrouter_api_key=SecretStr("or-key"),
        llm_max_retries=3,
    )
    gemini_url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/{settings.gemini_model}:generateContent"
    )
    gem_route = respx.post(gemini_url).mock(return_value=httpx.Response(400, json={"error": "bad"}))
    groq_route = respx.post(GROQ_CHAT_URL).mock(return_value=httpx.Response(200, json={}))

    sleeps: list[float] = []

    async def _no_sleep(delay: float) -> None:
        sleeps.append(delay)

    async with httpx.AsyncClient() as client:
        gw = LLMGateway(settings=settings, http_client=client, sleep_fn=_no_sleep)
        with pytest.raises(HTTPException) as exc_info:
            await gw.generate_structured(system_prompt="sys", user_prompt="usr", blocks=_blocks())

    assert exc_info.value.status_code == 502
    assert gem_route.call_count == 1
    assert groq_route.call_count == 0
    assert sleeps == []


@respx.mock
async def test_gateway_retries_failover_circuit_breaker_and_total_outage_fallback() -> None:
    now = [100.0]
    sleeps: list[float] = []

    async def _fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    settings = Settings(
        _env_file=None,
        gemini_api_key=SecretStr("gem-key"),
        groq_api_key=SecretStr("groq-key"),
        openrouter_api_key=SecretStr("or-key"),
        llm_max_retries=1,
        circuit_breaker_failure_threshold=2,
        circuit_breaker_cooldown_seconds=30.0,
    )
    gemini_url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/{settings.gemini_model}:generateContent"
    )

    # 1. Gemini 429 + 503 trips breaker OPEN (threshold=2), Groq fails 503, OpenRouter succeeds!
    gem_route = respx.post(gemini_url).mock(
        side_effect=[
            httpx.Response(429, json={"error": "rate limit"}),
            httpx.Response(503, json={"error": "unavailable"}),
        ]
    )
    respx.post(GROQ_CHAT_URL).mock(return_value=httpx.Response(503, json={"error": "down"}))
    or_route = respx.post(OPENROUTER_CHAT_URL).mock(
        return_value=httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": (
                                '{"answer": "1270.", "module": "history", '
                                '"page_numbers": [54], "confidence": "high", '
                                '"cited_chunk_ids": ["c_hist_1"], "refused": false}'
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 30, "completion_tokens": 12},
            },
        )
    )

    async with httpx.AsyncClient() as client:
        gw = LLMGateway(
            settings=settings,
            http_client=client,
            sleep_fn=_fake_sleep,
            rng_fn=lambda lo, hi: hi,
            clock_fn=lambda: now[0],
        )
        res = await gw.generate_structured(system_prompt="sys", user_prompt="usr", blocks=_blocks())
        assert res.provider_used == "openrouter"
        assert res.cited.page_numbers == [54]
        assert gem_route.call_count == 2
        assert or_route.call_count == 1
        assert gw.get_breaker("gemini") is not None
        assert gw.get_breaker("gemini").state == "OPEN"  # type: ignore[union-attr]
        assert len(sleeps) >= 1

        # 2. Next request skips OPEN gemini directly, and OpenRouter also returns 503 -> total outage fallback!
        respx.post(OPENROUTER_CHAT_URL).mock(return_value=httpx.Response(503, json={}))
        fallback = await gw.generate_structured(
            system_prompt="sys", user_prompt="usr", blocks=_blocks()
        )
        assert gem_route.call_count == 2  # skipped while OPEN!
        assert fallback.provider_used == "retrieval_only_fallback"
        assert fallback.degraded_mode == "retrieval_only_fallback"
        assert fallback.cited.page_numbers == [54, 55]
        assert fallback.cited.cited_chunk_ids == ["c_hist_1"]

        # 3. Advance clock past cooldown -> gemini breaker transitions HALF_OPEN -> CLOSED on 200
        now[0] += 35.0
        assert gw.get_breaker("gemini").state == "HALF_OPEN"  # type: ignore[union-attr]
        respx.post(gemini_url).mock(
            return_value=httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {
                                        "text": (
                                            '{"answer": "Recovered.", "module": "history", '
                                            '"page_numbers": [54], "confidence": "high", '
                                            '"cited_chunk_ids": ["c_hist_1"]}'
                                        )
                                    }
                                ]
                            }
                        }
                    ]
                },
            )
        )
        recovered = await gw.generate_structured(
            system_prompt="sys", user_prompt="usr", blocks=_blocks()
        )
        assert recovered.provider_used == "gemini"
        assert gw.get_breaker("gemini").state == "CLOSED"  # type: ignore[union-attr]


def test_in_memory_ttl_cache_invalidation_lru_and_expiry() -> None:
    now = [10.0]
    cache = InMemoryTTLCache(enabled=True, ttl_seconds=60, max_entries=2, clock_fn=lambda: now[0])

    sample = QueryResponse(
        answer="1270",
        module="history",
        page_numbers=[54],
        confidence="high",
        cited_chunk_ids=["c_hist_1"],
        latency_ms=15.0,
        generation_telemetry=GenerationTelemetry(
            trace_id="t1",
            prompt_version="tutor_qa:2.0.0:12345678",
            provider_used="gemini",
            model_used="gemini-3.5-flash-lite",
        ),
    )

    k1 = build_response_cache_key(
        normalized_query="solomonic dynasty",
        effective_module="history",
        block_type=None,
        top_k=4,
        index_version="idx_v1",
        prompt_version="tutor_qa:2.0.0:aaaa1111",
        model_chain_sig="gemini:gemini-3.5-flash-lite",
    )
    k_idx_bumped = build_response_cache_key(
        normalized_query="solomonic dynasty",
        effective_module="history",
        block_type=None,
        top_k=4,
        index_version="idx_v2",
        prompt_version="tutor_qa:2.0.0:aaaa1111",
        model_chain_sig="gemini:gemini-3.5-flash-lite",
    )
    assert k1 != k_idx_bumped

    cache.set(k1, sample)
    assert cache.get(k1) is not None
    assert cache.get(k_idx_bumped) is None

    # LRU eviction with max_entries=2
    cache.set("k2", sample)
    cache.set("k3", sample)
    assert len(cache) == 2
    assert cache.get(k1) is None

    # TTL expiration
    now[0] += 65.0
    assert cache.get("k3") is None
