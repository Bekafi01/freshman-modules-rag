# Freshman Modules RAG Workbench

> **Live Web App:** **[freshman-modules-rag.vercel.app](https://freshman-modules-rag.vercel.app)**  
> *(Hosted on Vercel Hobby + Render Free Docker + Neon Serverless Postgres; the first request after idle wakes the API container automatically via `/api/health` warm-up polling.)*

[![Next.js 16](https://img.shields.io/badge/Frontend-Next.js%2016%20%2B%20Vercel%20AI%20SDK-000000.svg)](https://nextjs.org/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI%20Async-009688.svg)](https://fastapi.tiangolo.com/)
[![Neon pgvector](https://img.shields.io/badge/Vector%20%2B%20FTS-Neon%20pgvector-00e599.svg)](https://neon.tech/)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-3776AB.svg)](https://www.python.org/downloads/)
[![Google Gemini](https://img.shields.io/badge/LLM%20Gateway-Gemini%20%7C%20Groq%20%7C%20OpenRouter-E06D58.svg)](https://ai.google.dev/)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)

A full-stack, production-hardened **Retrieval-Augmented Generation (RAG) Research Workbench** built for Ethiopian university freshman students. It streams answers strictly grounded in **four official Ministry of Science and Higher Education (MoSHE) textbooks** (`678` structure-aware chunks in **Neon Postgres `pgvector` + `tsvector`**), enforces **deterministic chunk and printed-page citation verification**, and fits within a **<= 512 MB RAM zero-cost container budget**.

---

## Why This Project Stands Out

- **Single-Round-Trip Hybrid Search + SQL ACLs:** Combines `pgvector` HNSW cosine similarity (`<=>`), strict `websearch_to_tsquery` FTS, short-circuited `OR` `to_tsquery` fallback, `SET LOCAL hnsw.iterative_scan = 'relaxed_order'`, and role-based document ACLs (`allowed_roles &&`) inside one Postgres CTE (`src/hybrid_sql.py`), with automatic lexical-only fallback during embedding outages.
- **3-Pane Editorial Research Workbench:** Next.js 16 App Router + React 19 + Vercel AI SDK (`createUIMessageStream` / `useChat`) translates FastAPI SSE streams into clickable inline `[1]` superscript citations synced to a collapsible Evidence Inspector & retrieval telemetry drawer (`frontend/`), supporting **Archival Paper** (light) and **Night Library** (dark) themes.
- **Zero-Bloat Multi-Provider Gateway (`<= 512 MB RAM`):** Pure `httpx.AsyncClient` failover (`Gemini -> Groq -> OpenRouter`) with per-provider `CircuitBreaker`, `400` fail-fast, jittered retries, and extractive `retrieval_only_fallback` on total provider outage—avoiding PyTorch/ONNX or heavy orchestration bloat.
- **Defense-in-Depth Security & Budget Controls:** Stdlib HS256 JWT in `HttpOnly` cookies, salted `scrypt` password hashing, `403` self-escalation guards on `/auth/register`, XML `<context>` sandboxing, PII scrubbing, full-buffer streaming canary leak detection, `CitationVerifier` repair retries, per-user RPM limits, UTC daily token quotas (`429`), and role/session-scoped caching.
- **Rigorous Verification & Measured Retrieval Ablation:** Protected by `77` offline `pytest` tests, strict `mypy` (`43` files), `ruff`, Next.js `eslint`/`tsc`/`build` CI gates, a `65`-case stratified evaluation harness, and live Neon retrieval ablation measurements.

---

## System Architecture

```mermaid
flowchart TD
    subgraph Offline ["1. Offline Ingestion, Chunking & Indexing (Stages 1–3)"]
        PDF["4 MoSHE Textbook PDFs (data/raw)"] --> Load["Stage 1: src/load.py<br/>PyMuPDF + Quality Flags + Optional Vision Remediation"]
        Load --> Chunk["Stage 2: src/chunk.py<br/>Structure-Aware tiktoken Chunker (678 Chunks)<br/>Prev/Next Chapter Links & Table Protection"]
        Chunk --> Embed["Stage 3: src/embeddings.py & src/index.py<br/>1536-dim L2-Normalized Gemini Embeddings<br/>Embed-Before-Delete ACID Sync"]
        Embed --> Neon[("Neon Serverless Postgres<br/>chunks (HNSW + GIN + ACLs)<br/>users / chat_sessions / user_token_usage")]
    end

    subgraph Runtime ["2. Web Client, Auth & Streaming RAG Pipeline (Stages 4–6)"]
        UI["Next.js 16 + Vercel AI SDK (frontend/)<br/>Archival Paper & Night Library UI"] -->|"HttpOnly rag_token -> /api/chat"| API["FastAPI (/auth/*, /sessions/*, /retrieve, /query/stream)"]
        API --> Auth["JWT Auth + Per-User TokenBucket + Daily Token Budget (429)"]
        Auth --> InGuard["Input Guardrails + PII Scrub + Query Contextualizer"]
        InGuard --> CTE["Stage 4: Single-CTE Postgres Hybrid Search + SQL ACLs<br/>Dense HNSW + Strict & OR FTS + allowed_roles && -> RRF"]
        CTE --> Assemble["Optional Hosted Rerank -> Jaccard Dedup -> ACL Neighbor Merge"]
        Assemble --> Gate{"Pre-Refusal Gate<br/>(0 LLM tokens if empty / low_confidence)"}
        Gate -- Pass --> Cache["Role- & Session-Scoped InMemoryTTLCache"]
        Cache -- Miss --> GW["Stage 5: Pure httpx LLMGateway<br/>Gemini -> Groq -> OpenRouter + Circuit Breaker"]
        GW --> Verifier["CitationVerifier + Streaming Canary Scan + Turn Persistence"]
        Verifier --> Obs["JSON Telemetry Logs + Non-Blocking Langfuse Traces"]
    end
```

Deep dives: [Architecture Decision Record (ADR)](docs/architecture.md) · [Operational Runbook](docs/runbook.md)

---

## Indexed Corpus & Empirical Benchmarks

### 1. Indexed Textbooks (`CHUNKER_VERSION=2.0.0`, `678` Chunks)

| Module ID | Course Title | Indexed Chunks | Domain Coverage |
| :--- | :--- | :---: | :--- |
| `history` | History of Ethiopia & the Horn | 197 | Early state formation, Solomonic era, Gadaa system, modern treaty history |
| `physics` | General Physics | 168 | Mechanics, fluid statics, thermodynamics, circuits, semiconductor junctions |
| `logic` | Logic & Critical Thinking | 221 | Deductive/inductive validity, informal fallacies, definitions, burden of proof |
| `emerging_technologies` | Emerging Technologies | 92 | IR 4.0 cyber-physical systems, Big Data value chain, AI, IoT, AR/VR, blockchain |

### 2. Measured Live Retrieval Ablation (Neon Postgres, `k=5`, `49` Answerable Cases, `$0` LLM Cost)

Executed against live Neon Postgres (`models/gemini-embedding-001`, `1536` dims) via `uv run python -m src.evaluate --mode ablation`:

| Pipeline Variant | Recall@5 | MRR | Context Precision | Postgres DB p50 / p95 | Outcomes (`n=49`) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Dense-Only Baseline** | **100.0%** | **0.840** | **0.685** | 1010.6 / 1257.7 ms | 9 dense wins, 37 ties |
| **Hybrid RRF (default `w_lex=1.0`, no reranker)** | **100.0%** | 0.769 | 0.570 | 998.4 / 1264.7 ms | 3 hybrid wins (`hist-05`, `hist-13`, `logic-09`) |

> **Empirical Finding:** Dense retrieval achieves `100%` Recall@5 across the curriculum, while equal-weight lexical `OR` RRF boosts exact historical names and figures (`hist-05`, `hist-13`, `logic-09`) at the expense of rank-1 precision on `9` conversational queries—identifying tuned `rrf_lexical_weight` or enabling the hosted cross-encoder reranker as the clear next retrieval improvement.

### 3. Automated CI & Regression Gates

Configured in [.github/workflows/ci.yml](.github/workflows/ci.yml):
- **Backend & Hygiene (`pr-checks`):** Gitleaks secret scan, `.env` tracking guard, `ruff`, strict `mypy` (`43` files), **`77` offline `pytest` tests** (mocked HTTP/DB boundaries, zero live API calls), and `evaluate --mode offline --fail-on-regression` validating all **`65` stratified test cases** ([data/eval_dataset.json](data/eval_dataset.json): `direct_fact`, `multi_chunk`, `filtered`, `unanswerable`, `adversarial_injection`).
- **Frontend (`frontend-checks`):** `npm ci`, ESLint (`react-hooks` strict React 19 checks), `tsc --noEmit`, and `next build` across all App Router pages and API route handlers.
- **Live E2E Eval Gate (`eval-gate`):** `uv run python -m src.evaluate --mode live --fail-on-regression` using discrete `PASS/FAIL` judges (`FaithfulnessJudge`, `CorrectnessJudge`) and Cohen's Kappa ($\kappa$) alignment calibration (scheduled weekly / manual dispatch when CI secrets are configured).

---

## Project Structure

```text
freshman-modules-rag/
├── api/
│   ├── config.py                # Pydantic v2 Settings (Neon, retrieval, gateway, JWT/CORS bounds)
│   ├── main.py                  # FastAPI app (/health, /auth/*, /sessions/*, /retrieve, /query, /query/stream, /feedback)
│   ├── rag_service.py           # PostgresRetriever, RAGService orchestrator, SQL ACLs & staged SSE
│   └── schemas.py               # Request/response/auth/session/telemetry contracts
├── frontend/
│   ├── app/                     # Next.js 16 App Router UI (/, /login, /register) & server /api/* BFF proxies
│   ├── components/              # ChatWorkspace (3-pane workbench), EvidenceInspector, MessageBubble, AuthForm, ThemeToggle
│   ├── lib/                     # Curriculum metadata, citation index parser, backend cookie/stream helpers
│   └── vercel.json              # Vercel Hobby security headers & framework config
├── src/
│   ├── load.py                  # Stage 1 PyMuPDF extractor, quality flags & Vision remediation
│   ├── chunk.py                 # Stage 2 structure-aware tiktoken chunker (678 chunks)
│   ├── embeddings.py            # Direct google-genai client (L2 norm, dual batching, retryDelay pacing)
│   ├── pg_store.py              # Sync ACID PgChunkStore, async pool & Windows Selector loop compat
│   ├── index.py                 # Embed-before-delete Postgres indexing CLI
│   ├── auth.py                  # Stdlib HS256 JWT, salted scrypt hashing, role ACL hierarchy & UserAuthStore
│   ├── session_store.py         # Ownership-enforced persistent chat sessions & daily user token budgets
│   ├── retrieval_pre.py         # Query normalization, canonical module aliases & OR tsquery builder
│   ├── hybrid_sql.py            # Shared single-CTE hybrid + RRF + ACL SQL builder & row mapper
│   ├── reranker.py              # Lightweight hosted Jina/Cohere HTTP reranker + confidence skip gate
│   ├── rag_context.py           # Bidirectional neighbor expansion, Jaccard pruning & span merging
│   ├── prompts.py               # PromptRegistry with XML boundary, Sandwich Defense, history & canary
│   ├── guardrails.py            # PII scrubber, injection screening, pre-refusal & CitationVerifier
│   ├── llm_gateway.py           # Pure httpx Gemini/Groq/OpenRouter gateway, CircuitBreaker & contextualizer
│   ├── response_cache.py        # Bounded LRU+TTL InMemoryTTLCache keyed by version, role & history
│   ├── observability.py         # JSON structured logs, TokenBucketRateLimiter, Langfuse & feedback store
│   ├── eval_metrics.py          # Split retrieval/generation metrics, category slices, ablation & Cohen's Kappa
│   ├── evaluate.py              # Offline / live / ablation evaluation CLI
│   ├── rag.py                   # Lazy sync Postgres helper (legacy compatibility)
│   └── retrieve.py              # Stage 4 hybrid retrieval CLI inspector
├── migrations/
│   ├── 001_stage3_pgvector.sql  # chunks (vector(1536) HNSW + GIN search_tsv), index_state
│   ├── 002_stage5_feedback.sql  # query_feedback
│   └── 003_stage6_auth_sessions_acls.sql  # users, chat_sessions, chat_messages, user_token_usage, chunks.allowed_roles
├── data/
│   ├── processed/               # Cleaned Stage 1 JSON textbook snapshots
│   └── eval_dataset.json        # 65 stratified golden test cases across 5 categories
├── docs/
│   ├── architecture.md          # Architecture Decision Record (ADR) & 100x scaling roadmap
│   └── runbook.md               # Production operational runbook (Render, Neon, quotas, JWT rotation)
├── tests/                       # 77 offline unit & FastAPI integration tests
├── Dockerfile                   # Multi-stage non-root container (<= 512 MB RAM target)
├── render.yaml                  # Render Free Web Service deployment blueprint
├── docker-compose.yml           # Local API + optional local pgvector parity profile
└── pyproject.toml
```

---

## Local Quickstart

### 1. Backend Setup (Python 3.12 + `uv`)
```powershell
uv sync --dev
Copy-Item .env.example .env
# Populate GEMINI_API_KEY, DATABASE_URL (Neon -pooler), and JWT_SECRET_KEY in .env
```

### 2. Initialize Neon Schema & Index Textbooks
```powershell
uv run python -m src.index --init-schema --verify-canary
```

### 3. Run the FastAPI Backend & Next.js Frontend
```powershell
# Terminal 1: FastAPI backend (port 8000; handles Windows SelectorEventLoop automatically)
uv run python -m api.main

# Terminal 2: Next.js 16 Research Workbench (port 3000)
cd frontend
Copy-Item .env.local.example .env.local
npm install
npm run dev
```

*(Note: `app.py` is retained only as a retired legacy Streamlit prototype and is excluded from production Docker builds.)*

### 4. Verification Suite
```powershell
# Backend lint, strict typing, tests & offline eval gate
uv run ruff check api app.py src tests
uv run mypy .
uv run pytest -q
uv run python -m src.evaluate --mode offline --fail-on-regression

# Frontend lint, TypeScript & production build
cd frontend
npm run lint
npx tsc --noEmit
npm run build
```
