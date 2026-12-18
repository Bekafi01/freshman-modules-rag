# Operational Runbook: Freshman Modules RAG

## 1. Render Free-Tier Cold Starts & Health Warm-Up
- **Symptom:** Initial request from the Vercel frontend returns HTTP `502`/`503` or stalls for 20–50s after 15 minutes of inactivity on Render Free Tier (`<= 512 MB RAM`, 1 Uvicorn worker).
- **Automated Mitigation:** The Next.js UI mounts `BackendWarmupBanner` (`frontend/components/BackendWarmupBanner.tsx`), which probes `/api/health` (`GET ${BACKEND_API_URL}/health`) on load and polls every 3s displaying *"Waking retrieval engine & Neon Postgres..."* until `vector_count` is returned.
- **Triage:** Verify `/health` directly (`curl https://<render-host>/health`). If `/health` fails past 60s, check Render logs for startup failures (`verify_startup()` failing due to missing DB migrations or incompatible `embedding_model`/`embedding_dim`).

## 2. Neon Serverless Postgres: `-pooler` vs `DIRECT_DATABASE_URL`
- **Windows `psycopg3` Async Loop Note:** Running Uvicorn directly on Windows with default `--loop auto` creates a `ProactorEventLoop`, which `psycopg` async rejects. Start locally with `uv run python -m api.main` or pass `--loop src.pg_store:create_selector_event_loop` (`asyncio:SelectorEventLoop`). Linux/Docker containers already default to `SelectorEventLoop` / `uvloop`.
- **Rule of Thumb:**
  - Runtime FastAPI (`api/main.py`, `AsyncConnectionPool` with `prepare_threshold=None`) MUST use the **pooled** `-pooler` endpoint in `DATABASE_URL` (`?sslmode=require`) to survive PgBouncer transaction-mode limits and scale-to-zero wakes cleanly.
  - Offline sync indexing & schema migrations (`python -m src.index --init-schema`) prefer **`DIRECT_DATABASE_URL`** (non-pooled compute endpoint) when executing long transactions or DDL (`migrations/001`–`003`), falling back to `DATABASE_URL` if unset.
- **Applying Migrations:**
  ```powershell
  uv run python -m src.index --init-schema --verify-canary
  ```
  `PgChunkStore.ensure_schema()` applies `001_stage3_pgvector.sql`, `002_stage5_feedback.sql`, and `003_stage6_auth_sessions_acls.sql` in ascending filename order.

## 3. Gemini API Quotas (`100 RPM` / `1,000 RPD`) & Automatic Fallbacks
- **Offline Indexing (`src/embeddings.py`):**
  - Gemini Free Tier caps `embed_content` at **100 items/min** and **1,000 items/day** (`678` chunks fit inside 1 daily allowance).
  - `GeminiEmbeddingClient` disables redundant inner SDK retries, fails fast on `PerDay` exhaustion, and honors server `RetryInfo` / `retryDelay` hints on `PerMinute` `429` responses.
- **Runtime Query Embeddings Failure:**
  - If `aembed_query` fails at runtime, `PostgresRetriever` automatically falls back to **`lexical_fallback`** (`retrieval_mode="lexical_fallback"`, `degraded=True`) using stored `search_tsv` GIN indexes. As long as strict lexical matches exist (`low_confidence=False`), generation continues without failing the user request.
- **Upstream LLM Generation Outage:**
  - `LLMGateway` cascades **`Gemini -> Groq -> OpenRouter`** using per-provider `CircuitBreaker` instances (`CLOSED -> OPEN -> HALF_OPEN`). Non-retryable `400`/`422` errors fail fast immediately; only transient `429`/`5xx`/timeouts fail over.
  - If all enabled providers fail or open their breakers while Stage 4 retrieved chunks exist, `synthesize_retrieval_only_fallback` returns extractive cited passages (`degraded_mode="retrieval_only_fallback"`).

## 4. Cache Busting on Re-Indexing or Prompt Changes
- `InMemoryTTLCache` keys include `normalized_query`, `effective_module`, `block_type`, `top_k`, **`index_version`**, **`prompt_version`**, **`model_chain_sig`**, and **`scope_key`** (`user:<id>:role:<role>:hist:<hash>`).
- **Zero manual cache flush needed after re-indexing or prompt updates:**
  - Re-indexing updates `index_state` rows, changing `PostgresRetriever._index_version` on startup/restart (`verify_startup()`).
  - Updating `PROMPT_ID`, `PROMPT_VERSION`, or prompt text changes `PromptTemplate.prompt_version`.
  - To clear cache immediately without changing versions on a running single instance, restart the Render service.

## 5. JWT Secret Rotation & Auth Hardening
- `APP_ENV=production` / `staging` enforces `AUTH_REQUIRED=true` and rejects startup if `JWT_SECRET_KEY` is blank.
- Public `POST /auth/register` strictly restricts self-registration to `"student"` and `"guest"` (`403 Forbidden` for `"instructor"` or `"admin"`). Privileged accounts must be seeded server-side or via direct SQL/CLI.
- **Secret Rotation Procedure:**
  1. Generate a strong >= 32-byte secret (`openssl rand -hex 32`) and update `JWT_SECRET_KEY` in Render environment variables.
  2. Redeploy/restart the Render API. All existing user `rag_token` cookies signed by the old key immediately fail verification (`401`) cleanly, prompting users to re-authenticate via `/login`.
- **Daily User Token Budgets:** Tracked per UTC day in `user_token_usage (user_id, usage_date, tokens_used)`. Requests exceeding `DAILY_USER_TOKEN_LIMIT` fail before LLM inference with `HTTP 429`.

## 6. Incident Triage Checklist
1. **Users report `401 Unauthorized` unexpectedly:** Verify `JWT_SECRET_KEY` consistency across deploys and check browser `rag_token` cookie presence (`HttpOnly`, `SameSite=Lax`, `Secure` on HTTPS). Ensure frontend Vercel env has valid `BACKEND_API_URL` (no trailing slash mismatch; Next.js proxies `/api/*` server-side).
2. **Users report `429 Rate Limit` or `Daily token budget exceeded`:** Check `Retry-After` header for per-user RPM (`USER_RATE_LIMIT_RPM`) vs UTC midnight reset or manual `user_token_usage` adjustment for daily budget (`DAILY_USER_TOKEN_LIMIT`).
3. **CORS errors on direct browser API calls:** Confirm `CORS_ALLOW_ORIGINS` JSON array includes the exact Vercel production/preview origin (`https://<app>.vercel.app`), noting standard browser traffic flows through Next.js Route Handlers (`/api/*`) same-origin.
4. **Unexpected empty/refused answers (`low_confidence=True`):** Inspect `/retrieve` telemetry (`dense_hits`, `strict_lexical_hits`, `allowed_roles`) or query `index_state` in Neon (`SELECT doc_id, chunk_count FROM index_state`).
