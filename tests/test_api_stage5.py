import json
from typing import Any

import httpx
import respx
from fastapi.testclient import TestClient
from pydantic import SecretStr

from api import main as api_main
from api.config import Settings, get_settings
from api.main import app
from api.schemas import GenerationTelemetry, RetrievalTelemetry
from src.embeddings import normalize_l2
from src.observability import LangfuseObserver, TokenBucketRateLimiter
from tests.test_api import _chunk_row, _FakeAsyncPool, _FakeQueryEmbedder


def _parse_sse_events(body_text: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for raw_block in body_text.strip().split("\n\n"):
        if not raw_block.strip():
            continue
        event_name = ""
        data_json = "{}"
        for line in raw_block.splitlines():
            if line.startswith("event:"):
                event_name = line[len("event:") :].strip()
            elif line.startswith("data:"):
                data_json = line[len("data:") :].strip()
        events.append((event_name, json.loads(data_json)))
    return events


@respx.mock
def test_streaming_sse_feedback_cache_hit_and_rate_limit(monkeypatch: Any) -> None:
    fake_pool = _FakeAsyncPool(
        state_distinct_rows=[("models/gemini-embedding-001", 128)],
        chunk_rows_by_id={
            "p1": _chunk_row(
                "p1",
                "physics",
                0,
                content="Force equals mass times acceleration (F = ma).",
            )
        },
    )
    settings = Settings(
        _env_file=None,
        gemini_api_key=SecretStr("test-key"),
        database_url=SecretStr("postgresql://user:pass@ep-pooler/db"),
        embedding_dimensionality=128,
        rate_limit_rpm=3,
    )

    monkeypatch.setattr(api_main, "get_settings", lambda: settings)
    monkeypatch.setattr(api_main, "create_async_pool", lambda settings: fake_pool)
    monkeypatch.setattr(
        api_main,
        "GeminiEmbeddingClient",
        lambda settings: _FakeQueryEmbedder(),
    )
    app.dependency_overrides[get_settings] = lambda: settings

    # Mock Gemini SSE stream and Gemini JSON endpoints
    stream_url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/{settings.gemini_model}:streamGenerateContent?alt=sse"
    )
    sse_payload = (
        'data: {"candidates":[{"content":{"parts":[{"text":"Newton\'s second law states "}]}}]}\n\n'
        'data: {"candidates":[{"content":{"parts":[{"text":"F = ma [chunk_id=p1]."}]}}]}\n\n'
    )
    stream_route = respx.post(stream_url).mock(
        return_value=httpx.Response(200, text=sse_payload, headers={"content-type": "text/event-stream"})
    )

    json_url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/{settings.gemini_model}:generateContent"
    )
    json_route = respx.post(json_url).mock(
        return_value=httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": (
                                        '{"answer": "F = ma.", "module": "physics", '
                                        '"page_numbers": [5], "confidence": "high", '
                                        '"cited_chunk_ids": ["p1"], "refused": false}'
                                    )
                                }
                            ]
                        }
                    }
                ]
            },
        )
    )

    try:
        with TestClient(app) as client:
            # 1. Streamed SSE response preserves exact sequence: retrieval -> delta -> citations -> done
            stream_resp = client.post(
                "/query/stream",
                headers={"X-Request-ID": "trace-stream-1"},
                json={"question": "What is F = ma?", "module": "physics", "top_k": 3},
            )
            assert stream_resp.status_code == 200
            assert stream_resp.headers["X-Request-ID"] == "trace-stream-1"
            events = _parse_sse_events(stream_resp.text)
            kinds = [kind for kind, _ in events]
            assert kinds[0] == "retrieval"
            assert "delta" in kinds
            assert kinds[-2] == "citations"
            assert kinds[-1] == "done"
            assert events[-2][1]["cited_chunk_ids"] == ["p1"]
            assert events[-2][1]["citation_verified"] is True
            assert stream_route.call_count == 1

            # 2. First /query populates cache; second identical /query is a cache hit (0 extra LLM calls)
            q1 = client.post(
                "/query",
                json={"question": "What is F = ma?", "module": "physics", "top_k": 3},
            )
            assert q1.status_code == 200
            assert q1.json()["generation_telemetry"]["cache_hit"] is False
            assert json_route.call_count == 1

            q2 = client.post(
                "/query",
                json={"question": "What is F = ma?", "module": "physics", "top_k": 3},
            )
            assert q2.status_code == 200
            assert q2.json()["generation_telemetry"]["cache_hit"] is True
            assert json_route.call_count == 1

            # 3. POST /feedback records rating against trace_id
            fb_resp = client.post(
                "/feedback",
                json={
                    "trace_id": "trace-stream-1",
                    "rating": 1,
                    "category": "accurate",
                    "comment": "Clear explanation!",
                },
            )
            assert fb_resp.status_code == 201
            fb_json = fb_resp.json()
            assert fb_json["trace_id"] == "trace-stream-1"
            assert fb_json["rating"] == 1
            assert fb_json["status"] == "recorded"
            assert any("INSERT INTO query_feedback" in sql for sql, _ in fake_pool.queries)

            # 4. 4th query/stream request exceeds rate_limit_rpm=3 -> 429 + Retry-After header
            q_limited = client.post(
                "/query",
                json={"question": "Rate limit check", "module": "physics", "top_k": 3},
            )
            assert q_limited.status_code == 429
            assert int(q_limited.headers["Retry-After"]) >= 1
    finally:
        app.dependency_overrides.clear()


@respx.mock
async def test_langfuse_observer_and_token_bucket_unit() -> None:
    now = [0.0]
    limiter = TokenBucketRateLimiter(rate_limit_rpm=2, clock_fn=lambda: now[0])
    assert limiter.check("1.2.3.4")[0] is True
    assert limiter.check("1.2.3.4")[0] is True
    allowed, retry_after = limiter.check("1.2.3.4")
    assert allowed is False and retry_after >= 1
    now[0] += 31.0
    assert limiter.check("1.2.3.4")[0] is True

    route = respx.post("https://cloud.langfuse.com/api/public/ingestion").mock(
        return_value=httpx.Response(207, json={"successes": []})
    )
    async with httpx.AsyncClient() as client:
        obs = LangfuseObserver(
            public_key=SecretStr("pk-lf-test"),
            secret_key=SecretStr("sk-lf-test"),
            host="https://cloud.langfuse.com",
            http_client=client,
        )
        ok = await obs.emit_trace(
            trace_id="trace-obs-1",
            query="My email is user@example.com; explain kinematics",
            answer="Velocity is rate of change of displacement.",
            retrieval=RetrievalTelemetry(normalized_query="explain kinematics"),
            generation=GenerationTelemetry(
                trace_id="trace-obs-1",
                prompt_version="tutor_qa:2.0.0:12345678",
                provider_used="gemini",
                model_used="gemini-3.5-flash-lite",
            ),
            latency_ms=42.0,
        )
        assert ok is True
        assert route.called
        sent = json.loads(route.calls[0].request.content)
        names = [item["type"] for item in sent["batch"]]
        assert "trace-create" in names and "generation-create" in names
        assert "[REDACTED_EMAIL]" in sent["batch"][0]["body"]["input"]
        _ = normalize_l2([1.0, 0.0])


@respx.mock
def test_stream_answer_blocks_split_canary_starting_at_index_zero(monkeypatch: Any) -> None:
    fake_pool = _FakeAsyncPool(
        state_distinct_rows=[("models/gemini-embedding-001", 128)],
        chunk_rows_by_id={
            "p1": _chunk_row(
                "p1",
                "physics",
                0,
                content="Force equals mass times acceleration (F = ma).",
            )
        },
    )
    canary = "CANARY-SPLIT-TOKEN-98765"
    settings = Settings(
        _env_file=None,
        gemini_api_key=SecretStr("test-key"),
        database_url=SecretStr("postgresql://user:pass@ep-pooler/db"),
        embedding_dimensionality=128,
        canary_token=SecretStr(canary),
    )

    monkeypatch.setattr(api_main, "get_settings", lambda: settings)
    monkeypatch.setattr(api_main, "create_async_pool", lambda settings: fake_pool)
    monkeypatch.setattr(
        api_main,
        "GeminiEmbeddingClient",
        lambda settings: _FakeQueryEmbedder(),
    )
    app.dependency_overrides[get_settings] = lambda: settings

    stream_url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/{settings.gemini_model}:streamGenerateContent?alt=sse"
    )
    # Chunk 1 contains the canary prefix starting at index 0; chunk 2 completes it + padding > holdback
    sse_payload = (
        'data: {"candidates":[{"content":{"parts":[{"text":"CANARY-SPLIT-"}]}}]}\n\n'
        'data: {"candidates":[{"content":{"parts":[{"text":"TOKEN-98765 and extra trailing words to trigger buffer flush cleanly across chunks."}]}}]}\n\n'
    )
    respx.post(stream_url).mock(
        return_value=httpx.Response(
            200, text=sse_payload, headers={"content-type": "text/event-stream"}
        )
    )

    try:
        with TestClient(app) as client:
            resp = client.post(
                "/query/stream",
                json={"question": "What is F = ma?", "module": "physics", "top_k": 3},
            )
            assert resp.status_code == 200
            events = _parse_sse_events(resp.text)
            deltas = "".join(data["text"] for kind, data in events if kind == "delta")
            assert "CANARY-SPLIT" not in deltas
            assert "98765" not in deltas
            assert "cannot share internal instructions" in deltas.lower()
            citations_ev = next(data for kind, data in events if kind == "citations")
            assert citations_ev["refused"] is True
            done_ev = next(data for kind, data in events if kind == "done")
            assert "canary_leak_blocked" in done_ev["generation_telemetry"]["guardrail_flags"]
    finally:
        app.dependency_overrides.clear()
