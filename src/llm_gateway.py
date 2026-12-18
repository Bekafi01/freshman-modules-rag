import asyncio
import json
import random
import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

import httpx
from fastapi import HTTPException, status
from pydantic import ValidationError

from api.config import Settings
from api.schemas import CitedAnswer, RetrievedBlock
from src.chunk import count_tokens

CircuitState = Literal["CLOSED", "OPEN", "HALF_OPEN"]
TRANSIENT_LLM_STATUS_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"

# Cost in USD per 1M (input, output) tokens
_COST_PER_MILLION_USD: dict[str, tuple[float, float]] = {
    "gemini-3.5-flash-lite": (0.075, 0.30),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-flash": (0.30, 2.50),
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "meta-llama/llama-3.3-70b-instruct:free": (0.0, 0.0),
}

_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


class NonRetryableLLMError(Exception):
    """Raised on 400 invalid payload/request errors that must fail fast without failover."""

    def __init__(self, message: str, *, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


class _ProviderCallError(Exception):
    def __init__(
        self,
        message: str,
        *,
        transient: bool,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.transient = transient
        self.status_code = status_code


def estimate_cost_usd(
    provider: str,
    model: str,
    input_tokens: int,
    output_tokens: int,
) -> float:
    """Estimate USD inference cost using lightweight per-model pricing defaults."""
    _ = provider
    if model.endswith(":free"):
        return 0.0
    in_rate, out_rate = _COST_PER_MILLION_USD.get(model, (0.10, 0.40))
    cost = (max(0, input_tokens) * in_rate + max(0, output_tokens) * out_rate) / 1_000_000.0
    return round(cost, 8)


class CircuitBreaker:
    """Per-provider CLOSED -> OPEN -> HALF_OPEN circuit breaker."""

    def __init__(
        self,
        *,
        failure_threshold: int = 3,
        cooldown_seconds: float = 30.0,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self._failure_threshold = max(1, failure_threshold)
        self._cooldown_seconds = max(0.01, cooldown_seconds)
        self._clock_fn = clock_fn
        self._state: CircuitState = "CLOSED"
        self._failure_count = 0
        self._opened_at: float | None = None

    @property
    def state(self) -> CircuitState:
        if (
            self._state == "OPEN"
            and self._opened_at is not None
            and (self._clock_fn() - self._opened_at) >= self._cooldown_seconds
        ):
            self._state = "HALF_OPEN"
        return self._state

    def allow_request(self) -> bool:
        return self.state != "OPEN"

    def record_success(self) -> None:
        self._failure_count = 0
        self._opened_at = None
        self._state = "CLOSED"

    def record_transient_failure(self) -> None:
        if self.state == "HALF_OPEN":
            self._failure_count = self._failure_threshold
            self._opened_at = self._clock_fn()
            self._state = "OPEN"
            return
        self._failure_count += 1
        if self._failure_count >= self._failure_threshold:
            self._opened_at = self._clock_fn()
            self._state = "OPEN"


@dataclass(frozen=True)
class ProviderEndpoint:
    """Configured upstream LLM provider entry in ordered failover chain."""

    name: Literal["gemini", "groq", "openrouter"]
    model: str
    api_key: str


@dataclass(frozen=True)
class LLMGenerationResult:
    """Completed non-streaming generation output with token, cost, and provider metadata."""

    raw_text: str
    cited: CitedAnswer
    provider_used: str
    model_used: str
    ttft_ms: float | None = None
    generation_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0
    degraded_mode: str | None = None
    guardrail_flags: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class LLMStreamEvent:
    """Incremental or terminal stream output emitted by an LLM provider."""

    kind: Literal["delta", "done"]
    text: str = ""
    provider_used: str = ""
    model_used: str = ""
    ttft_ms: float | None = None
    generation_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0
    degraded_mode: str | None = None


@runtime_checkable
class LLMGatewayProtocol(Protocol):
    """Protocol implemented by LLMGateway and offline fakes."""

    @property
    def model_chain_signature(self) -> str: ...

    async def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        blocks: Sequence[RetrievedBlock],
    ) -> LLMGenerationResult: ...

    def stream_text(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        blocks: Sequence[RetrievedBlock],
    ) -> AsyncIterator[LLMStreamEvent]: ...


@runtime_checkable
class ContextualizerProtocol(Protocol):
    """Optional standalone follow-up query rewriter protocol."""

    async def contextualize_query(
        self,
        question: str,
        chat_history: Sequence[tuple[str, str]],
    ) -> str: ...


def _strip_json_fences(raw_text: str) -> str:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = _JSON_FENCE_RE.sub("", cleaned).strip()
    return cleaned


def _parse_cited_answer(raw_text: str) -> CitedAnswer:
    cleaned = _strip_json_fences(raw_text)
    return CitedAnswer.model_validate_json(cleaned)


def synthesize_retrieval_only_fallback(
    blocks: Sequence[RetrievedBlock],
    *,
    reason: str = "all_llm_providers_unavailable",
) -> LLMGenerationResult:
    """Build deterministic grounded excerpts when all LLM providers fail or trip OPEN."""
    if not blocks:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="All LLM providers unavailable and no fallback evidence retrieved.",
        )

    top_blocks = list(blocks[:2])
    snippets: list[str] = []
    pages: list[int] = []
    seen_pages: set[int] = set()
    chunk_ids: list[str] = []
    for block in top_blocks:
        excerpt = block.content.strip()
        if len(excerpt) > 360:
            excerpt = excerpt[:357].rstrip() + "..."
        page_label = (
            f"Page {block.page_start}"
            if block.page_end == block.page_start
            else f"Pages {block.page_start}-{block.page_end}"
        )
        snippets.append(f"[{block.doc_id} | {page_label}]\n{excerpt}")
        chunk_ids.append(block.chunk_id)
        for page in range(block.page_start, block.page_end + 1):
            if page not in seen_pages:
                pages.append(page)
                seen_pages.add(page)

    answer_text = (
        "Upstream language models are temporarily unavailable. "
        "Relevant textbook excerpts:\n\n" + "\n\n---\n\n".join(snippets)
    )
    cited = CitedAnswer(
        answer=answer_text,
        module=top_blocks[0].doc_id,
        page_numbers=pages,
        confidence="low",
        cited_chunk_ids=chunk_ids,
        refused=False,
    )
    return LLMGenerationResult(
        raw_text=answer_text,
        cited=cited,
        provider_used="retrieval_only_fallback",
        model_used="extractive",
        ttft_ms=0.0,
        generation_ms=0.0,
        input_tokens=0,
        output_tokens=0,
        estimated_cost_usd=0.0,
        degraded_mode="retrieval_only_fallback",
        guardrail_flags=[reason, "retrieval_only_fallback"],
    )


def build_provider_chain(settings: Settings) -> list[ProviderEndpoint]:
    """Build ordered Gemini -> Groq -> OpenRouter provider list, skipping unconfigured keys."""
    chain: list[ProviderEndpoint] = [
        ProviderEndpoint(
            name="gemini",
            model=settings.gemini_model,
            api_key=settings.gemini_api_key.get_secret_value().strip(),
        )
    ]
    if settings.groq_api_key is not None and settings.groq_api_key.get_secret_value().strip():
        chain.append(
            ProviderEndpoint(
                name="groq",
                model=settings.groq_model,
                api_key=settings.groq_api_key.get_secret_value().strip(),
            )
        )
    if (
        settings.openrouter_api_key is not None
        and settings.openrouter_api_key.get_secret_value().strip()
    ):
        chain.append(
            ProviderEndpoint(
                name="openrouter",
                model=settings.openrouter_model,
                api_key=settings.openrouter_api_key.get_secret_value().strip(),
            )
        )
    return chain


class LLMGateway:
    """Pure httpx async LLM gateway with retries, circuit breakers, failover, and SSE."""

    def __init__(
        self,
        *,
        settings: Settings,
        http_client: httpx.AsyncClient,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
        rng_fn: Callable[[float, float], float] = random.uniform,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self._settings = settings
        self._http_client = http_client
        self._sleep_fn = sleep_fn
        self._rng_fn = rng_fn
        self._providers = build_provider_chain(settings)
        self._breakers: dict[str, CircuitBreaker] = {
            ep.name: CircuitBreaker(
                failure_threshold=settings.circuit_breaker_failure_threshold,
                cooldown_seconds=settings.circuit_breaker_cooldown_seconds,
                clock_fn=clock_fn,
            )
            for ep in self._providers
        }
        self._semaphore = asyncio.Semaphore(settings.max_concurrent_llm_calls)

    @property
    def model_chain_signature(self) -> str:
        return ",".join(f"{ep.name}:{ep.model}" for ep in self._providers)

    def get_breaker(self, provider_name: str) -> CircuitBreaker | None:
        return self._breakers.get(provider_name)

    def _compute_jitter_delay(self, attempt: int) -> float:
        base_cap = min(8.0, 0.5 * (2**attempt))
        return max(0.0, float(self._rng_fn(0.0, base_cap)))

    async def _invoke_provider_structured(
        self,
        ep: ProviderEndpoint,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> tuple[str, int, int]:
        timeout = self._settings.llm_timeout_seconds
        try:
            if ep.name == "gemini":
                url = (
                    "https://generativelanguage.googleapis.com/v1beta/models/"
                    f"{ep.model}:generateContent"
                )
                payload: dict[str, Any] = {
                    "systemInstruction": {"parts": [{"text": system_prompt}]},
                    "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                    "generationConfig": {
                        "responseMimeType": "application/json",
                        "responseJsonSchema": CitedAnswer.model_json_schema(),
                    },
                }
                headers = {"x-goog-api-key": ep.api_key}
                resp = await self._http_client.post(
                    url, json=payload, headers=headers, timeout=timeout
                )
                resp.raise_for_status()
                body = resp.json()
                raw_text = str(body["candidates"][0]["content"]["parts"][0]["text"])
                usage = body.get("usageMetadata") or {}
                in_toks = int(usage.get("promptTokenCount") or count_tokens(system_prompt + user_prompt))
                out_toks = int(usage.get("candidatesTokenCount") or count_tokens(raw_text))
                return raw_text, in_toks, out_toks

            url = GROQ_CHAT_URL if ep.name == "groq" else OPENROUTER_CHAT_URL
            schema_json = json.dumps(CitedAnswer.model_json_schema(), ensure_ascii=False)
            compat_system = (
                f"{system_prompt}\nReturn ONLY valid JSON matching schema: {schema_json}"
            )
            payload = {
                "model": ep.model,
                "messages": [
                    {"role": "system", "content": compat_system},
                    {"role": "user", "content": user_prompt},
                ],
                "response_format": {"type": "json_object"},
                "temperature": 0.1,
            }
            headers = {
                "Authorization": f"Bearer {ep.api_key}",
                "Content-Type": "application/json",
            }
            resp = await self._http_client.post(
                url, json=payload, headers=headers, timeout=timeout
            )
            resp.raise_for_status()
            body = resp.json()
            raw_text = str(body["choices"][0]["message"]["content"])
            usage = body.get("usage") or {}
            in_toks = int(usage.get("prompt_tokens") or count_tokens(compat_system + user_prompt))
            out_toks = int(usage.get("completion_tokens") or count_tokens(raw_text))
            return raw_text, in_toks, out_toks

        except httpx.TimeoutException as exc:
            raise _ProviderCallError(
                "Upstream LLM request timed out.",
                transient=True,
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            ) from exc
        except httpx.HTTPStatusError as exc:
            code = exc.response.status_code
            if code in (400, 422):
                raise NonRetryableLLMError(
                    f"Upstream LLM rejected invalid request payload ({code}).",
                    status_code=code,
                ) from exc
            is_transient = code in TRANSIENT_LLM_STATUS_CODES
            raise _ProviderCallError(
                f"Upstream LLM HTTP error: {code}.",
                transient=is_transient,
                status_code=code,
            ) from exc
        except httpx.HTTPError as exc:
            raise _ProviderCallError(
                "Upstream LLM transport failure.",
                transient=True,
                status_code=status.HTTP_502_BAD_GATEWAY,
            ) from exc
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise _ProviderCallError(
                "Malformed structured output from upstream LLM.",
                transient=False,
                status_code=status.HTTP_502_BAD_GATEWAY,
            ) from exc

    async def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        blocks: Sequence[RetrievedBlock],
    ) -> LLMGenerationResult:
        last_status: int | None = None
        last_detail = "Upstream LLM failure."
        any_transient_or_open = False

        async with self._semaphore:
            for ep in self._providers:
                breaker = self._breakers[ep.name]
                if not breaker.allow_request():
                    any_transient_or_open = True
                    continue

                for attempt in range(self._settings.llm_max_retries + 1):
                    t0 = time.perf_counter()
                    try:
                        raw_text, in_toks, out_toks = await self._invoke_provider_structured(
                            ep,
                            system_prompt=system_prompt,
                            user_prompt=user_prompt,
                        )
                        try:
                            cited = _parse_cited_answer(raw_text)
                        except (ValidationError, ValueError) as parse_exc:
                            # Schema validation failure: fail over or surface cleanly
                            last_status = status.HTTP_502_BAD_GATEWAY
                            last_detail = "Malformed structured output from upstream LLM."
                            raise _ProviderCallError(
                                last_detail,
                                transient=False,
                                status_code=status.HTTP_502_BAD_GATEWAY,
                            ) from parse_exc

                        gen_ms = round((time.perf_counter() - t0) * 1000, 2)
                        breaker.record_success()
                        return LLMGenerationResult(
                            raw_text=raw_text,
                            cited=cited,
                            provider_used=ep.name,
                            model_used=ep.model,
                            ttft_ms=gen_ms,
                            generation_ms=gen_ms,
                            input_tokens=in_toks,
                            output_tokens=out_toks,
                            estimated_cost_usd=estimate_cost_usd(
                                ep.name, ep.model, in_toks, out_toks
                            ),
                        )
                    except NonRetryableLLMError as exc:
                        raise HTTPException(
                            status_code=status.HTTP_502_BAD_GATEWAY,
                            detail=str(exc),
                        ) from exc
                    except _ProviderCallError as exc:
                        last_status = exc.status_code
                        last_detail = str(exc)
                        if exc.transient:
                            any_transient_or_open = True
                            breaker.record_transient_failure()
                            if attempt < self._settings.llm_max_retries and breaker.allow_request():
                                await self._sleep_fn(self._compute_jitter_delay(attempt))
                                continue
                        break

        # Total outage across all enabled providers -> fallback gracefully if blocks exist
        if blocks and (any_transient_or_open or len(self._providers) > 1):
            return synthesize_retrieval_only_fallback(blocks)

        if last_status == status.HTTP_504_GATEWAY_TIMEOUT:
            raise HTTPException(status_code=status.HTTP_504_GATEWAY_TIMEOUT, detail=last_detail)
        if last_status == status.HTTP_429_TOO_MANY_REQUESTS:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Upstream LLM rate limit exceeded. Please retry shortly.",
            )
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=last_detail)

    async def _stream_single_provider(
        self,
        ep: ProviderEndpoint,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> AsyncIterator[LLMStreamEvent]:
        timeout = self._settings.llm_timeout_seconds
        t0 = time.perf_counter()
        ttft_ms: float | None = None
        chunks_out: list[str] = []

        if ep.name == "gemini":
            url = (
                "https://generativelanguage.googleapis.com/v1beta/models/"
                f"{ep.model}:streamGenerateContent?alt=sse"
            )
            payload: dict[str, Any] = {
                "systemInstruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            }
            headers = {"x-goog-api-key": ep.api_key}
        else:
            url = GROQ_CHAT_URL if ep.name == "groq" else OPENROUTER_CHAT_URL
            payload = {
                "model": ep.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "stream": True,
                "temperature": 0.2,
            }
            headers = {
                "Authorization": f"Bearer {ep.api_key}",
                "Content-Type": "application/json",
            }

        try:
            async with self._http_client.stream(
                "POST", url, json=payload, headers=headers, timeout=timeout
            ) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    stripped = line.strip()
                    if not stripped or not stripped.startswith("data:"):
                        continue
                    data_str = stripped[5:].strip()
                    if data_str == "[DONE]":
                        break
                    data_obj = json.loads(data_str)
                    delta_text = ""
                    if ep.name == "gemini":
                        cands = data_obj.get("candidates") or []
                        if cands:
                            parts = (cands[0].get("content") or {}).get("parts") or []
                            if parts:
                                delta_text = str(parts[0].get("text") or "")
                    else:
                        choices = data_obj.get("choices") or []
                        if choices:
                            delta_text = str((choices[0].get("delta") or {}).get("content") or "")

                    if delta_text:
                        if ttft_ms is None:
                            ttft_ms = round((time.perf_counter() - t0) * 1000, 2)
                        chunks_out.append(delta_text)
                        yield LLMStreamEvent(
                            kind="delta",
                            text=delta_text,
                            provider_used=ep.name,
                            model_used=ep.model,
                        )
        except httpx.TimeoutException as exc:
            raise _ProviderCallError(
                "Upstream streaming LLM timed out.",
                transient=True,
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            ) from exc
        except httpx.HTTPStatusError as exc:
            code = exc.response.status_code
            if code in (400, 422):
                raise NonRetryableLLMError(
                    f"Upstream LLM rejected invalid streaming request ({code}).",
                    status_code=code,
                ) from exc
            raise _ProviderCallError(
                f"Upstream LLM streaming HTTP error: {code}.",
                transient=code in TRANSIENT_LLM_STATUS_CODES,
                status_code=code,
            ) from exc
        except (httpx.HTTPError, json.JSONDecodeError, TypeError, KeyError, IndexError) as exc:
            raise _ProviderCallError(
                "Upstream LLM streaming error.",
                transient=isinstance(exc, httpx.HTTPError),
                status_code=status.HTTP_502_BAD_GATEWAY,
            ) from exc

        full_text = "".join(chunks_out)
        gen_ms = round((time.perf_counter() - t0) * 1000, 2)
        in_toks = count_tokens(system_prompt + user_prompt)
        out_toks = count_tokens(full_text)
        yield LLMStreamEvent(
            kind="done",
            text=full_text,
            provider_used=ep.name,
            model_used=ep.model,
            ttft_ms=ttft_ms if ttft_ms is not None else gen_ms,
            generation_ms=gen_ms,
            input_tokens=in_toks,
            output_tokens=out_toks,
            estimated_cost_usd=estimate_cost_usd(ep.name, ep.model, in_toks, out_toks),
        )

    async def stream_text(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        blocks: Sequence[RetrievedBlock],
    ) -> AsyncIterator[LLMStreamEvent]:
        async with self._semaphore:
            for ep in self._providers:
                breaker = self._breakers[ep.name]
                if not breaker.allow_request():
                    continue
                emitted_any_delta = False
                try:
                    async for event in self._stream_single_provider(
                        ep,
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                    ):
                        if event.kind == "delta":
                            emitted_any_delta = True
                            yield event
                        else:
                            breaker.record_success()
                            yield event
                            return
                except NonRetryableLLMError as exc:
                    raise HTTPException(
                        status_code=status.HTTP_502_BAD_GATEWAY,
                        detail=str(exc),
                    ) from exc
                except _ProviderCallError as exc:
                    if exc.transient:
                        breaker.record_transient_failure()
                    if emitted_any_delta:
                        # Avoid splicing a second provider response mid-stream
                        raise HTTPException(
                            status_code=status.HTTP_502_BAD_GATEWAY,
                            detail=str(exc),
                        ) from exc

        # Total outage fallback before first token -> emit extractive fallback as stream
        fallback = synthesize_retrieval_only_fallback(blocks)
        yield LLMStreamEvent(kind="delta", text=fallback.raw_text, provider_used=fallback.provider_used, model_used=fallback.model_used)
        yield LLMStreamEvent(
            kind="done",
            text=fallback.raw_text,
            provider_used=fallback.provider_used,
            model_used=fallback.model_used,
            ttft_ms=0.0,
            generation_ms=0.0,
            input_tokens=0,
            output_tokens=0,
            estimated_cost_usd=0.0,
            degraded_mode=fallback.degraded_mode,
        )

    async def contextualize_query(
        self,
        question: str,
        chat_history: Sequence[tuple[str, str]],
    ) -> str:
        """Rewrite a follow-up question into a standalone search query using recent history."""
        clean_question = question.strip()
        if not clean_question or not chat_history or not self._providers:
            return clean_question

        history_text = "\n".join(
            f"{role.upper()}: {msg.strip()}" for role, msg in chat_history if msg.strip()
        )
        if not history_text:
            return clean_question

        sys_inst = (
            "Rewrite the student's follow-up question as a concise standalone textbook search "
            "query using the conversation history. Preserve technical terms, names, and module "
            "clues. Output ONLY the rewritten query text."
        )
        usr_inst = f"Conversation history:\n{history_text}\n\nFollow-up question: {clean_question}"
        timeout = min(self._settings.llm_timeout_seconds, 5.0)

        for ep in self._providers:
            if not self._breakers[ep.name].allow_request():
                continue
            try:
                if ep.name == "gemini":
                    url = (
                        "https://generativelanguage.googleapis.com/v1beta/models/"
                        f"{ep.model}:generateContent"
                    )
                    payload: dict[str, Any] = {
                        "systemInstruction": {"parts": [{"text": sys_inst}]},
                        "contents": [{"role": "user", "parts": [{"text": usr_inst}]}],
                    }
                    headers = {"x-goog-api-key": ep.api_key}
                    resp = await self._http_client.post(
                        url, json=payload, headers=headers, timeout=timeout
                    )
                    resp.raise_for_status()
                    body = resp.json()
                    rewritten = str(body["candidates"][0]["content"]["parts"][0]["text"]).strip()
                else:
                    url = GROQ_CHAT_URL if ep.name == "groq" else OPENROUTER_CHAT_URL
                    payload = {
                        "model": ep.model,
                        "messages": [
                            {"role": "system", "content": sys_inst},
                            {"role": "user", "content": usr_inst},
                        ],
                        "temperature": 0.0,
                    }
                    headers = {
                        "Authorization": f"Bearer {ep.api_key}",
                        "Content-Type": "application/json",
                    }
                    resp = await self._http_client.post(
                        url, json=payload, headers=headers, timeout=timeout
                    )
                    resp.raise_for_status()
                    body = resp.json()
                    rewritten = str(body["choices"][0]["message"]["content"]).strip()

                if rewritten:
                    return rewritten[:500]
            except Exception:
                continue

        return clean_question
