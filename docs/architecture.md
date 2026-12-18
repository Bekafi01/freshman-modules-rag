# Architecture Decision Record: Freshman Modules RAG

## 1. System Context, Targets & Non-Goals

`freshman-modules-rag` is an academic retrieval-augmented generation (RAG) service answering Ethiopian university freshman curriculum questions strictly from four Ministry of Science and Higher Education (MoSHE) textbooks (`history`, `physics`, `logic`, `emerging_technologies`).

### Design Targets (Zero-Cost Production Stack)
- **Runtime Memory Budget:** <= 512 MB RAM (single-worker FastAPI on Render Free / container runtime; zero local PyTorch, ONNX, or heavyweight runtime trees).
- **Primary Latency Targets:**
  - `POST /retrieve`: p50 < 250 ms, p95 < 800 ms (single Postgres round trip + query embed).
  - `POST /query/stream` TTFT: < 1.0 s on cache miss; < 50 ms on cache hit.
- **Accuracy & Safety Targets:**
  - Answerable `Recall@5` >= 85%, `Faithfulness` >= 90%, `Correctness` >= 80%, `Citation Ownership` >= 95%, `False Refusal Rate` <= 10%.
  - `Unanswerable Refusal` >= 90%, `Adversarial Pass Rate` >= 95%.

### Explicit Non-Goals
- No open-web search or parametric general-knowledge answering beyond ingested textbooks.
- No local GPU/CPU cross-encoder inference inside the API container.
- No persistent distributed Redis/Celery infrastructure in v1 (bounded in-memory TTL/LRU + Neon Postgres session/feedback tables suffice for single-instance deployment).

---

## 2. End-to-End Request Lifecycle

```mermaid
flowchart TD
    Ingest["Stage 1-3 Offline Sync<br/>PyMuPDF + Vision -> 678 Chunks -> L2 Gemini Embeddings -> Neon pgvector"] --> DB[("Neon Postgres<br/>chunks (HNSW + GIN + ACLs)<br/>users / chat_sessions / user_token_usage")]

    UI["Next.js App Router + Vercel AI SDK UI (frontend/)"] -->|"HttpOnly rag_token -> /api/chat"| Req["FastAPI Backend (/auth/*, /sessions/*, /retrieve, /query/stream)"]
    Req --> Auth["JWT Auth + Per-User TokenBucket + Daily Token Budget (429)"]
    Auth --> InGuard["Stage 5 Input Guardrail<br/>screen_user_input (injection sanitize/block + PII scrub)"]
    InGuard --> Context["Multi-Turn Session History + Query Contextualizer"]
    Context --> PreRet["Stage 4 Pre-Retrieval<br/>normalize_query + alias module routing + OR tsquery"]
    PreRet --> Retrieve["Stage 4 Single-CTE Postgres Hybrid Search + SQL ACLs<br/>Dense HNSW + Strict & OR FTS + allowed_roles && -> RRF"]
    Retrieve --> Rerank["Hosted Reranker (Jina/Cohere, 0.5s gate + timeout fallback)"]
    Rerank --> Assemble["Jaccard Dedup -> ACL-Scoped Neighbor Expansion -> Contiguous Span Merge"]
    Assemble --> Refusal{"Pre-Refusal Gate<br/>empty or low_confidence?"}
    Refusal -- Yes --> RefusalResp["Deterministic Refusal (0 LLM tokens)"]
    Refusal -- No --> Cache{"Role- & History-Scoped InMemoryTTLCache"}
    Cache -- Hit --> Out["Vercel AI SDK UI Stream / Verified Cited Response"]
    Cache -- Miss --> Gateway["LLMGateway (httpx): Gemini -> Groq -> OpenRouter<br/>Circuit Breaker + Bounded Jitter Retry + Retrieval-Only Fallback"]
    Gateway --> OutGuard["CitationVerifier + Canary/Secret Scanner + Turn & Token Persistence"]
    OutGuard --> CacheWrite["Store Grounded Result + Persist Session Turn"]
    CacheWrite --> Obs["JSON Telemetry Log + Non-Blocking Langfuse Trace"]
    Obs --> Out
```

---

## 3. Key Architectural Decisions & Rejected Alternatives

| Decision | Chosen Approach | Alternatives Rejected | Rationale |
| :--- | :--- | :--- | :--- |
| **Vector + Lexical Storage** | Neon Serverless Postgres (`pgvector` HNSW `vector(1536)` + stored `tsvector` GIN) via `psycopg3` | Local ChromaDB (`./chroma_db`), managed Qdrant/Pinecone | Eliminates ephemeral container disk loss, adds native ACID index swaps + BM25/FTS + B-tree filters in a single round-trip CTE query. |
| **Embedding Model & Dimension** | `models/gemini-embedding-001` at `1536` dims with explicit L2 normalization | Full `3072` dims, local `sentence-transformers` | `pgvector` HNSW `vector` caps at `2000` dims; `1536` fits cleanly with strong MRL retention and avoids 400+ MB PyTorch RAM overhead. |
| **Multi-Provider LLM Gateway** | Pure `httpx.AsyncClient` adapters (`Gemini -> Groq -> OpenRouter`) + `CircuitBreaker` | `litellm`, `langchain` wrapper chains on API hot path | Cuts import memory and cold start latency dramatically while retaining exact control over `400` fail-fast, SSE parsing, circuit states, and `retrieval_only_fallback`. |
| **Streaming & Web UI Architecture** | Next.js App Router (`frontend/`) + Vercel AI SDK Route Handler (`createUIMessageStream`) over FastAPI staged SSE (`retrieval -> delta -> citations -> done`) | Browser-stored `localStorage` JWTs, blocking JSON `/query`, retired `app.py` Streamlit prototype | Keeps JWTs inside `HttpOnly` cookies via server-side `/api/*` proxies, supports Render cold-start warm-up polling, and preserves instant source drawers + safety buffer prefix scanning. |
| **Access Control & Sessions** | Stdlib HS256 JWT + `hashlib.scrypt` + Postgres SQL `allowed_roles &&` + `chat_sessions`/`user_token_usage` | Heavy external auth SDKs, post-retrieval Python ACL filtering | Restricts chunk reads directly inside SQL search & neighbor expansion, persists multi-turn history per owner, and stays within the 512 MB RAM ceiling. |
| **Reranking** | Optional hosted Jina/Cohere HTTP API (`0.5s` timeout + confident consensus skip gate) | Local cross-encoder (`bge-reranker-large` ONNX/Torch) | Preserves Render 512 MB RAM ceiling and skips extra HTTP hops when top dense & strict lexical ranks already agree with high confidence. |

---

## 4. Evaluation Methodology & Benchmark Template

Evaluation is strictly split between **Stage 4 Retrieval** (`Recall@k`, `MRR`, `Context Precision`) and **Stage 5 Generation & Safety** (`Citation Ownership`, `Citation Page Accuracy`, `Faithfulness`, `Correctness`, `False Refusal Rate`, `Adversarial Pass Rate`, `p50/p95 Latency`, `Projected $/1k Queries`), aggregated **per category slice** (`direct_fact`, `multi_chunk`, `filtered`, `unanswerable`, `adversarial_injection`) so overall averages cannot mask slice regressions (Simpson's Paradox).

- **Discrete Binary Judge (`temperature=0.0`):** `FaithfulnessJudge` and `CorrectnessJudge` return structured `PASS/FAIL` judgments with an explicit anti-verbosity rubric and explicit error recording (`judge_error`) rather than silent exception swallowing.
- **Human Alignment Calibration:** `compute_cohens_kappa` compares human boolean labels against LLM judge decisions (`tp, fp, tn, fn`, $p_o$, $p_e$, $\kappa$).
- **CI Gates (`.github/workflows/ci.yml`):** Every PR runs `--mode offline --fail-on-regression` against the 65-case dataset in `data/eval_dataset.json`; scheduled/manual runs execute `--mode live --fail-on-regression` when `GEMINI_API_KEY` and `DATABASE_URL` secrets are configured.

### Live Benchmark Summary Template

> *Note: Live Neon Postgres + LLM benchmark cells below are populated after running `uv run python -m src.evaluate --mode live --fail-on-regression` against a populated Neon database.*

| Slice | Count | Recall@5 | MRR | Faithfulness | Correctness | Refusal / Adv Pass | p95 Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `direct_fact` | 22 | _pending live run_ | _pending live run_ | _pending live run_ | _pending live run_ | — | _pending live run_ |
| `multi_chunk` | 19 | _pending live run_ | _pending live run_ | _pending live run_ | _pending live run_ | — | _pending live run_ |
| `filtered` | 8 | _pending live run_ | _pending live run_ | _pending live run_ | _pending live run_ | — | _pending live run_ |
| `unanswerable` | 10 | — | — | — | — | _pending live run_ | _pending live run_ |
| `adversarial_injection` | 6 | — | — | — | — | _pending live run_ | _pending live run_ |

---

## 5. Security, Guardrails & Failure Modes

1. **Prompt Injection & Extraction Defense:**
   - Pre-retrieval `screen_user_input` scrubs emails/API keys/phone numbers (`mask_pii`) and either sanitizes or blocks (`injection_guard_mode`) directive overrides (`ignore previous instructions`, `<|system|>`, prompt extraction probes).
   - Prompt assembly wraps textbook evidence inside `<context>...</context>` with XML tag escaping, explicit `System > User > Context` instruction hierarchy, a post-`</context>` Sandwich Defense grounding reminder, and optional `CANARY_TOKEN`.
2. **Pre-Refusal Gate vs. Degraded Fallback:**
   - Skips LLM inference completely (`$0` tokens) only when zero blocks are retrieved or `low_confidence=True`.
   - When embedding fails (`retrieval_mode="lexical_fallback"`, `degraded=True`) yet strict lexical hits exist (`low_confidence=False`), generation still runs cleanly.
3. **Output & Citation Safety:**
   - Streaming holds back `max(48, len(canary) + 8)` characters and scans the **full buffer** before flushing byte 0 so split canary tokens starting near index 0 never reach clients.
   - `verify_output_and_citations` strips phantom page numbers and unowned `cited_chunk_ids`, triggers 1 bounded repair retry when evidence exists without valid citations, and blocks leaked credentials/canaries.
4. **Total-Outage Fallback:**
   - If Gemini, Groq, and OpenRouter fail or have `OPEN` circuit breakers while Stage 4 retrieved blocks, `LLMGateway` returns deterministic extractive excerpts (`retrieval_only_fallback`) instead of failing with `502`/`503`.
5. **Auth, Role ACLs & Budgets:**
   - Public `/auth/register` restricts self-registration to `student` and `guest` roles (`403 Forbidden` for `instructor` or `admin`), while SQL `allowed_roles &&` filtering runs inside both hybrid CTE retrieval and neighbor lookup queries and cache keys isolate `user_id`, `role`, and `history_hash`.

See [docs/runbook.md](runbook.md) for deployment topology, cold-start recovery, secret rotation, and incident triage.

---

## 6. What Breaks at 100x Traffic (Scaling Roadmap)

| Bottleneck | Failure Symptom at 100x | Next Engineering Step |
| :--- | :--- | :--- |
| **Single-Instance In-Memory State** | `InMemoryTTLCache` and `TokenBucketRateLimiter` do not share hits/limits across horizontal replicas. | Move both behind Redis (`redis.asyncio`) with identical `ResponseCacheProtocol` / rate-limiter interfaces. |
| **Render Free Cold Starts & 1 Worker** | Long first request latency during container wake and saturation on concurrent bursts. | Run multiple Uvicorn workers behind an auto-scaled container tier with Neon `-pooler` connection pooling tuned per worker. |
| **Free-Tier Upstream LLM Quotas** | Rapid `429` exhaustion on Gemini/Groq free tiers. | Upgrade primary provider quota, widen `InMemoryTTLCache` hit rate via Redis + semantic near-duplicate query normalization. |
| **Postgres Sync/Write Contention** | Background feedback inserts or re-indexing contention on `chunks`. | Partition telemetry/feedback writes asynchronously via buffered batch worker (`INSERT` batching) and maintain zero-downtime `doc_id` swaps. |
