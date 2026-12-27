from functools import lru_cache
from pathlib import Path

from pydantic import Field, HttpUrl, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = "NexusAI"
    app_env: str = "development"
    debug: bool = False
    log_level: str = "INFO"

    gemini_api_key: str | None = None
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    gemini_timeout_seconds: float = Field(default=60.0, gt=0)
    gemini_max_retries: int = Field(default=2, ge=0, le=10)

    search_provider: str = "duckduckgo"
    tavily_api_key: str | None = None
    brave_search_api_key: str | None = None
    search_max_results: int = Field(default=10, ge=1, le=50)
    search_timeout_seconds: float = Field(default=20.0, gt=0)
    max_research_iterations: int = Field(default=2, ge=1, le=5)
    api_base_url: HttpUrl = "http://127.0.0.1:8000"
    database_path: str = "./data/nexusai.sqlite3"

    @field_validator("search_provider")
    @classmethod
    def validate_search_provider(cls, value: str) -> str:
        provider = value.lower().strip()
        if provider not in {"tavily", "brave", "duckduckgo"}:
            raise ValueError("search_provider must be tavily, brave, or duckduckgo")
        return provider

    @property
    def llm_configured(self) -> bool:
        return bool(self.gemini_api_key)

    @property
    def database_file(self) -> Path:
        return Path(self.database_path).expanduser().resolve()


@lru_cache
def get_settings() -> Settings:
    return Settings()
