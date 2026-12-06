"""Application settings, read from environment variables (and an optional .env file)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent
REPO_DIR = BACKEND_DIR.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(REPO_DIR / ".env", BACKEND_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM provider
    llm_provider: str = "anthropic"
    llm_model: str = ""
    llm_max_tokens: int = 16000
    # Use the offline fake provider (with a visible notice) when the key is missing.
    llm_fallback_to_fake: bool = True
    # SDK retries (with backoff) on dropped connections, 429 and 5xx. Raise on flaky networks.
    llm_max_retries: int = Field(default=4, ge=0, le=10)
    anthropic_api_key: str = ""
    anthropic_effort: str = "medium"
    anthropic_refusal_fallback: str = "default"
    openai_api_key: str = ""
    gemini_api_key: str = ""
    ollama_base_url: str = "http://localhost:11434"

    # Agent
    agent_max_steps: int = Field(default=8, ge=1, le=30)

    # Safety limits
    sql_row_limit: int = Field(default=1000, ge=1, le=100_000)
    sql_timeout_seconds: float = Field(default=20, gt=0)
    python_timeout_seconds: float = Field(default=20, gt=0)
    python_startup_timeout_seconds: float = Field(default=60, gt=0)
    python_memory_mb: int = Field(default=2048, ge=128)
    python_max_output_bytes: int = Field(default=20_000, ge=1000)
    python_input_row_limit: int = Field(default=200_000, ge=1)
    max_upload_mb: int = Field(default=50, ge=1)
    allow_database_urls: bool = True

    # Server
    data_dir: Path = BACKEND_DIR / "var"
    sample_data_dir: Path = REPO_DIR / "sample_data"
    cors_origins: str = "http://localhost:3000"

    @field_validator("llm_provider")
    @classmethod
    def _lower(cls, value: str) -> str:
        return value.strip().lower()

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
