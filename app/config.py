from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "Ollama Router API"
    app_version: str = "0.1.0"
    ollama_base_url: str = Field(default="http://127.0.0.1:11434")
    ollama_timeout_seconds: float = Field(default=180.0, gt=0)
    fast_model: str = "qwen2.5-coder:1.5b"
    heavy_model: str = "deepseek-r1:7b"
    fast_keep_alive: str | int = "10m"
    heavy_keep_alive_when_enabled: str | int = "5m"
    default_heavy_keep_alive: bool = False
    token_limit: int = Field(default=4000, ge=1)
    token_encoding: str = "cl100k_base"
    token_recent_messages_to_keep: int = Field(default=4, ge=0)
    summary_model: str = "qwen2.5-coder:1.5b"
    summary_keep_alive: str | int = "3m"
    token_usage_db_path: str = "token_usage.db"
    workspace_root: str = "."
    atomic_context_max_lines: int = Field(default=160, ge=20)
    chroma_host: str | None = None
    chroma_port: int = 8001

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
