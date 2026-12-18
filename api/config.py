import os
from functools import lru_cache
from typing import Any, Literal

from dotenv import load_dotenv
from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """ Application settings validated at startup from environment or .env """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "freshman-modules-rag-api"
    app_env: Literal["development", "staging", "production"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    gemini_api_key: SecretStr
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_embedding_model: str = "models/gemini-embedding-001"

    database_url: SecretStr | None = None
    direct_database_url: SecretStr | None = None
    embedding_dimensionality: int = Field(default=1536, ge=128, le=2000)
    embedding_batch_size: int = Field(default=64, ge=1, le=100)
    embedding_max_batch_tokens: int = Field(default=20000, ge=1000)
    pg_pool_min_size: int = Field(default=0, ge=0)
    pg_pool_max_size: int = Field(default=10, ge=1)
    pg_connect_timeout: float = Field(default=10.0, gt=0.0)

    # Stage 4: Retrieval, RRF, Reranking & Context Assembly
    retrieval_candidate_k: int = Field(default=20, ge=5, le=100)
    rrf_k: int = Field(default=60, ge=1, le=500)
    rrf_dense_weight: float = Field(default=1.0, ge=0.0, le=5.0)
    rrf_lexical_weight: float = Field(default=1.0, ge=0.0, le=5.0)
    rrf_relaxed_lexical_weight: float = Field(default=0.65, ge=0.0, le=5.0)
    min_strict_lexical_hits: int = Field(default=3, ge=1, le=20)
    reranker_enabled: bool = False
    reranker_provider: Literal["none", "jina", "cohere"] = "none"
    reranker_model: str = "jina-reranker-v2-base-multilingual"
    reranker_api_key: SecretStr | None = None
    reranker_timeout_seconds: float = Field(default=0.5, gt=0.0, le=10.0)
    reranker_min_score: float = Field(default=0.25, ge=0.0, le=1.0)
    reranker_skip_confident: bool = True
    dense_min_score: float = Field(default=0.45, ge=0.0, le=1.0)
    max_context_tokens: int = Field(default=6000, ge=256)
    neighbor_backward_steps: int = Field(default=1, ge=0, le=5)
    neighbor_forward_steps: int = Field(default=1, ge=0, le=5)
    near_dup_jaccard_threshold: float = Field(default=0.85, ge=0.5, le=1.0)
    max_chunks_per_doc_unfiltered: int = Field(default=4, ge=1, le=20)
    query_enhancement_mode: Literal["none", "gated_multi_query"] = "none"

    llm_timeout_seconds: float = Field(default=15.0, gt=0.0)
    max_concurrent_llm_calls: int = Field(default=10, ge=1)

    # Stage 5: Runtime Generation, Multi-Provider Gateway, Guardrails, Cache & Observability
    prompt_id: str = "tutor_qa"
    prompt_version: str = "2.0.0"
    canary_token: SecretStr | None = None
    groq_api_key: SecretStr | None = None
    groq_model: str = "llama-3.3-70b-versatile"
    openrouter_api_key: SecretStr | None = None
    openrouter_model: str = "meta-llama/llama-3.3-70b-instruct:free"
    llm_max_retries: int = Field(default=2, ge=0, le=5)
    circuit_breaker_failure_threshold: int = Field(default=3, ge=1, le=20)
    circuit_breaker_cooldown_seconds: float = Field(default=30.0, gt=0.0, le=600.0)
    response_cache_enabled: bool = True
    response_cache_ttl_seconds: int = Field(default=3600, ge=0)
    response_cache_max_entries: int = Field(default=512, ge=16)
    rate_limit_rpm: int = Field(default=60, ge=1)
    pii_redaction_enabled: bool = True
    injection_guard_mode: Literal["block", "sanitize"] = "sanitize"
    langfuse_public_key: SecretStr | None = None
    langfuse_secret_key: SecretStr | None = None
    langfuse_host: str = "https://cloud.langfuse.com"

    # Stage 6: Auth, Persistent Sessions, Per-User Budgets & CORS Hardening
    auth_required: bool = False
    jwt_secret_key: SecretStr | None = None
    jwt_expire_minutes: int = Field(default=1440, ge=5, le=43200)
    user_rate_limit_rpm: int = Field(default=30, ge=1)
    daily_user_token_limit: int = Field(default=50000, ge=100)
    cors_allow_origins: list[str] = Field(default_factory=lambda: ["http://localhost:3000"])

    @model_validator(mode="before")
    @classmethod
    def _fallback_google_api_key(cls, data: Any) -> Any:
        if isinstance(data, dict) and not str(data.get("gemini_api_key") or "").strip():
            google_key = data.get("google_api_key") or os.getenv("GOOGLE_API_KEY")
            if google_key and str(google_key).strip():
                return {**data, "gemini_api_key": google_key}
        return data

    @field_validator("gemini_api_key")
    @classmethod
    def check_api_key_not_blank(cls, value: SecretStr) -> SecretStr:
        if not value.get_secret_value().strip():
            raise ValueError("GEMINI_API_KEY must not be blank.")
        return value

    @model_validator(mode="after")
    def _validate_pool_and_auth_bounds(self) -> "Settings":
        if self.pg_pool_max_size < self.pg_pool_min_size:
            raise ValueError("pg_pool_max_size must be >= pg_pool_min_size.")
        if self.app_env in ("staging", "production") and "auth_required" not in self.model_fields_set:
            self.auth_required = True
        if self.auth_required or self.app_env in ("staging", "production"):
            secret_val = (
                self.jwt_secret_key.get_secret_value().strip()
                if self.jwt_secret_key is not None
                else ""
            )
            if not secret_val:
                raise ValueError(
                    "JWT_SECRET_KEY must be configured and non-blank when auth_required=True "
                    "or app_env is staging/production."
                )
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()


def resolve_gemini_api_key(
    api_key: str | None = None,
    settings: Settings | None = None,
) -> str:
    """Resolve Gemini API key from explicit override, Settings, or GEMINI/GOOGLE_API_KEY."""
    if api_key is not None and api_key.strip():
        return api_key.strip()
    if settings is not None:
        return settings.gemini_api_key.get_secret_value()
    load_dotenv()
    for env_var in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        env_key = os.getenv(env_var, "").strip()
        if env_key:
            return env_key
    return get_settings().gemini_api_key.get_secret_value()


def resolve_database_url(
    database_url: str | None = None,
    settings: Settings | None = None,
    *,
    direct: bool = False,
) -> str:
    """Resolve Postgres connection URL from explicit arg, Settings, or environment."""
    if database_url is not None and database_url.strip():
        return database_url.strip()

    if settings is not None:
        secret = (
            (settings.direct_database_url or settings.database_url)
            if direct
            else settings.database_url
        )
        if secret is not None and secret.get_secret_value().strip():
            return secret.get_secret_value().strip()
        target_name = "DIRECT_DATABASE_URL or DATABASE_URL" if direct else "DATABASE_URL"
        raise ValueError(f"{target_name} is required in Settings when connecting to Postgres.")

    load_dotenv()
    env_vars = ("DIRECT_DATABASE_URL", "DATABASE_URL") if direct else ("DATABASE_URL",)
    for env_var in env_vars:
        env_val = os.getenv(env_var, "").strip()
        if env_val:
            return env_val

    loaded = get_settings()
    secret = (loaded.direct_database_url or loaded.database_url) if direct else loaded.database_url
    if secret is not None and secret.get_secret_value().strip():
        return secret.get_secret_value().strip()
    target_name = "DIRECT_DATABASE_URL or DATABASE_URL" if direct else "DATABASE_URL"
    raise ValueError(f"{target_name} must be configured to connect to Postgres.")


_DEV_JWT_FALLBACK_SECRET = "dev-insecure-jwt-secret-change-in-production"


def resolve_jwt_secret(settings: Settings) -> str:
    """Resolve JWT HS256 signing secret, allowing deterministic dev fallback only when safe."""
    if settings.jwt_secret_key is not None:
        secret_val = settings.jwt_secret_key.get_secret_value().strip()
        if secret_val:
            return secret_val
    if settings.auth_required or settings.app_env in ("staging", "production"):
        raise ValueError(
            "JWT_SECRET_KEY must be configured and non-blank when auth_required=True "
            "or app_env is staging/production."
        )
    return _DEV_JWT_FALLBACK_SECRET
