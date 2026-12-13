import os
from functools import lru_cache
from pathlib import Path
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

    chroma_persist_dir: Path = Path("./chroma_db")
    chroma_collection_name: str = "freshman_modules"

    llm_timeout_seconds: float = Field(default=15.0, gt=0.0)
    max_concurrent_llm_calls: int = Field(default=10, ge=1)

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