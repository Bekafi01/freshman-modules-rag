# Freshman Modules RAG Tutor

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI%20Async-009688.svg)](https://fastapi.tiangolo.com/)
[![Neon pgvector](https://img.shields.io/badge/Vector%20%2B%20FTS-Neon%20pgvector-00e599.svg)](https://neon.tech/)
[![Google Gemini](https://img.shields.io/badge/Embeddings%20%26%20LLM-Gemini%20%7C%20Groq%20%7C%20OpenRouter-orange.svg)](https://ai.google.dev/)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)

A production-oriented Retrieval-Augmented Generation (RAG) API and curriculum assistant engineered for Ethiopian university freshman students. It delivers grounded answers with **verified chunk-level and page-level citations** across four Ministry of Science and Higher Education (MoSHE) freshman textbooks stored in **Neon Postgres (`pgvector` + `tsvector`)**.

---

## Curricula Indexed (678 Structure-Aware Chunks)

Deterministic Stage 1 (`src/load.py`) + Stage 2 (`src/chunk.py` via `tiktoken` `cl100k_base`) ingestion produces **678 structure-aware, token-bounded chunks** across `data/processed/*.json`:
- **Emerging Technologies** (`emerging_technologies`): 92 chunks
- **History of Ethiopia and the Horn** (`history`): 197 chunks
- **Logic and Critical Thinking** (`logic`): 221 chunks
- **General Physics** (`physics`): 168 chunks

---

## System Architecture

```mermaid
flowchart TD
    subgraph Offline ["1. Ingestion, Chunking & Indexing"]
        PDF["4 Textbook PDFs (data/raw)"] --> Load["Stage 1: src/load.py<br/>PyMuPDF + Quality Flags + Optional Gemini Vision"]
        Load --> Chunk["Stage 2: src/chunk.py<br/>Structure-Aware tiktoken Chunker (678 Chunks)<br/>Prev/Next Links & Table Protection"]
        Chunk --> Embed["Stage 3: src/embeddings.py & src/index.py<br/>L2-Normalized Gemini Embedding (1536 dims)<br/>Embed-Before-Delete ACID Sync"]
        Embed --> Neon[("Neon Postgres<br/>chunks (HNSW + GIN + ACLs)<br/>users / chat_sessions / user_token_usage")]
    end

    subgraph Runtime ["2. Next.js UI, Auth, Hybrid Retrieval & Multi-Provider Gateway"]
        FE["Next.js App Router + Vercel AI SDK (frontend/)<br/>HttpOnly rag_token -> /api/chat Route Handler"] --> Req["FastAPI (/auth/*, /sessions/*, /retrieve, /query/stream)"]
        Req --> InGuard["JWT Auth + SQL Role ACLs + Per-User Budgets + Input Guardrails"]
        InGuard --> CTE["Stage 4: Single-CTE Postgres Hybrid Search<br/>Dense HNSW (<=>) + Strict & OR FTS + allowed_roles -> RRF"]
        CTE --> Assemble["Optional Hosted Rerank -> Jaccard Dedup -> ACL Neighbor Merge"]
        Assemble --> Gate{"Pre-Refusal Gate<br/>(0 LLM tokens if empty / low_confidence)"}
        Gate -- Pass --> Cache["Role- & Session-Scoped InMemoryTTLCache"]
        Cache -- Miss --> GW["Stage 5: Pure httpx LLMGateway<br/>Gemini -> Groq -> OpenRouter + Circuit Breaker + Fallback"]
        GW --> Verifier["CitationVerifier + Canary Scan + Turn/Token Persistence"]
        Verifier --> Obs["JSON Logs + Non-Blocking Langfuse Traces"]
    end
```

See [docs/architecture.md](docs/architecture.md) for the full Architecture Decision Record (ADR) and [docs/runbook.md](docs/runbook.md) for the operational runbook.

---

## Key Engineering Highlights

- **Production Web Frontend, Auth & Multi-Turn Sessions:** Next.js App Router + TypeScript workspace (`frontend/`) translating FastAPI SSE streams via Vercel AI SDK `createUIMessageStream` (`useChat`), paired with `HttpOnly` JWT cookies, role-based SQL `allowed_roles &&` document ACLs, persistent Postgres `chat_sessions`/`chat_messages`, and per-user RPM + daily token budget enforcement.
- **Single-Round-Trip Hybrid Search + RRF:** Combines pgvector HNSW cosine distance (`<=>`), strict `websearch_to_tsquery` FTS, and short-circuited `OR` `to_tsquery` fallback inside one CTE (`src/hybrid_sql.py`), plus `SET LOCAL hnsw.iterative_scan = 'relaxed_order'` on B-tree filtered queries and lexical-only outage fallback.
- **Bidirectional Neighbor Expansion & Span Merging:** Preserves chapter boundaries via `prev_chunk_id`/`next_chunk_id` links (`src/rag_context.py`), prunes non-adjacent near-duplicates with 3-gram Jaccard filtering, and merges contiguous chunks into cohesive citation spans.
- **Zero-Weight Multi-Provider Gateway:** Shared `httpx.AsyncClient` failover (`Gemini -> Groq -> OpenRouter`) with `CircuitBreaker`, `400` fail-fast, jittered retries, extractive `retrieval_only_fallback` on total provider outage, and staged SSE streaming (`retrieval -> delta -> citations -> done`).
- **Defense-in-Depth Guardrails:** XML `<context>` sandboxing, Sandwich Defense reminder, PII redaction, injection screening (`sanitize`/`block`), canary leak detection with full-buffer prefix scanning during streaming, and deterministic `CitationVerifier` stripping phantom chunks/pages.
- **Split CI Evaluation & Regression Gates:** 65-case stratified dataset (`data/eval_dataset.json`) across `direct_fact`, `multi_chunk`, `filtered`, `unanswerable`, and `adversarial_injection`, evaluated via `src/evaluate.py` and `src/eval_metrics.py` with per-slice thresholds and Cohen's Kappa judge-human calibration.

---

## Evaluation Status

Live evaluation against Neon Postgres and live LLM endpoints is configured via `uv run python -m src.evaluate --mode live --fail-on-regression` (weekly + manual dispatch in [.github/workflows/ci.yml](.github/workflows/ci.yml)).

> *Pending live run against Neon DB:* Aggregate and slice numbers in [docs/architecture.md](docs/architecture.md) will be updated with measured metrics once executed with production `DATABASE_URL` and `GEMINI_API_KEY` secrets. Offline CI continuously validates dataset integrity, slice balance, and regression gate math across all **65** test cases (`--mode offline --fail-on-regression`).

---

## Project Structure

```text
freshman-modules-rag/
├── api/
│   ├── config.py            # Pydantic v2 Settings (Neon, Stage 4 retrieval, Stage 5-6 auth/gateway/CORS)
│   ├── main.py              # FastAPI app (/health, /auth/*, /sessions/*, /retrieve, /query, /query/stream, /feedback)
│   ├── rag_service.py       # PostgresRetriever, RAGService orchestration, ACLs, sessions & staged SSE
│   └── schemas.py           # Request/response/auth/session/telemetry contracts
├── frontend/
│   ├── app/                 # Next.js App Router pages (/login, /register, /) & /api/* Route Handlers
│   ├── components/          # ChatWorkspace, MessageBubble, CitationDrawer, AuthForm, BackendWarmupBanner
│   ├── lib/                 # Backend URL/cookie helpers & strict TypeScript stream contracts
│   └── vercel.json          # Security headers & Vercel Hobby deployment config
├── src/
│   ├── load.py              # Stage 1 PyMuPDF parser, quality flags & optional Vision remediation
│   ├── chunk.py             # Stage 2 structure-aware tiktoken chunker (678 chunks)
│   ├── embeddings.py        # Direct google-genai embedding client with L2 normalization & batching
│   ├── pg_store.py          # Sync ACID PgChunkStore, async pgvector pool & Windows Selector loop compat
│   ├── index.py             # Embed-before-delete Postgres indexing CLI
│   ├── auth.py              # Stdlib HS256 JWT, salted scrypt hashing, role ACL hierarchy & UserAuthStore
│   ├── session_store.py     # Ownership-enforced persistent chat sessions & daily user token budgets
│   ├── retrieval_pre.py     # Query normalization, canonical module aliases & OR tsquery builder
│   ├── hybrid_sql.py        # Shared single-CTE hybrid + RRF + ACL SQL builder & row mapper
│   ├── reranker.py          # Lightweight hosted Jina/Cohere reranker + confidence skip gate
│   ├── rag_context.py       # Bidirectional neighbor expansion, Jaccard pruning & span merging
│   ├── prompts.py           # PromptRegistry with XML boundary, Sandwich Defense, history & canary support
│   ├── guardrails.py        # PII scrubbing, injection screening, pre-refusal & CitationVerifier
│   ├── llm_gateway.py       # Pure httpx Gemini/Groq/OpenRouter gateway, contextualizer & fallback
│   ├── response_cache.py    # Versioned & role/session-scoped InMemoryTTLCache
│   ├── observability.py     # JSON logging, TokenBucketRateLimiter, Langfuse & feedback store
│   ├── eval_metrics.py      # Split retrieval/generation/safety metrics, ablation deltas, Kappa & gates
│   ├── evaluate.py          # Stage 5 offline/live/ablation evaluator CLI
│   ├── rag.py               # Lazy sync Postgres RAG module compatible with legacy Streamlit UI
│   └── retrieve.py          # Stage 4 hybrid retrieval CLI inspector
├── migrations/
│   ├── 001_stage3_pgvector.sql
│   ├── 002_stage5_feedback.sql
│   └── 003_stage6_auth_sessions_acls.sql
├── data/
│   ├── processed/           # Cleaned Stage 1 JSON textbook snapshots
│   └── eval_dataset.json    # 65 stratified golden test cases across 5 categories
├── docs/
│   ├── architecture.md      # Full Architecture Decision Record (ADR)
│   └── runbook.md           # Production operational runbook (Render, Neon, Gemini quotas, JWT rotation)
├── tests/                   # Fully offline unit & FastAPI integration suite
├── app.py                   # Retired/legacy Streamlit prototype (superseded by frontend/)
├── Dockerfile               # Multi-stage non-root container (<= 512 MB RAM target)
├── render.yaml              # Render Free Web Service deployment blueprint
├── docker-compose.yml       # Local container parity (+ optional local pgvector profile)
├── requirements.txt         # Locked runtime dependencies exported via uv
└── pyproject.toml
```

---

## Quickstart Guide

### 1. Install Dependencies
```powershell
uv sync --dev
```

### 2. Configure Environment
Copy `.env.example` to `.env` and set at least `GEMINI_API_KEY` and `DATABASE_URL` (Neon Postgres `-pooler` connection string with `sslmode=require`).

### 3. Initialize Schema & Sync Textbooks to Neon Postgres
```powershell
uv run python -m src.index --init-schema --verify-canary
```

### 4. Run the FastAPI Backend & Next.js Frontend
```powershell
# Terminal 1: FastAPI backend (port 8000; Windows uses SelectorEventLoop for psycopg3 async)
uv run python -m api.main
# Or with Uvicorn directly on Windows:
# uv run uvicorn api.main:app --host 127.0.0.1 --port 8000 --loop src.pg_store:create_selector_event_loop

# Terminal 2: Next.js production tutor UI (port 3000)
cd frontend
npm install
npm run dev
```

*(Note: `app.py` is retained only as a retired/legacy Streamlit prototype and is excluded from production Docker builds.)*

### 5. Run Verification & Evaluation
```powershell
uv run ruff check api app.py src tests
uv run mypy .
uv run pytest -q
uv run python -m src.evaluate --mode offline --fail-on-regression
cd frontend; npm run lint; npx tsc --noEmit; npm run build
```
