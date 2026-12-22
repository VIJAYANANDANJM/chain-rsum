"""Application settings, read from environment variables and the repo-root .env file.

API keys live only here (server side). They are never logged, returned by the API,
or written to the database.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND_DIR.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(REPO_ROOT / ".env", BACKEND_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Chat / decision model --------------------------------------------
    # provider: groq | gemini | ollama | openai_compat
    llm_provider: str = "groq"
    # Empty = pick automatically from the provider's live model list.
    llm_model: str = ""
    # Optional "reasoning_effort" for reasoning models on OpenAI-style APIs
    # (gpt-oss on Groq: low|medium|high). Empty = provider default.
    llm_reasoning_effort: str = ""

    # --- Judge model (used only by eval.judge; should differ from llm_provider)
    judge_provider: str = "gemini"
    judge_model: str = "gemini-3.5-flash-lite"

    # --- Embeddings ---------------------------------------------------------
    # provider: gemini | local | ollama | openai_compat
    embed_provider: str = "gemini"
    embed_model: str = ""  # empty = pick from live list (gemini) or default local model

    # --- Provider credentials / endpoints ---------------------------------
    groq_api_key: SecretStr = SecretStr("")
    google_api_key: SecretStr = SecretStr("")
    openai_compat_base_url: str = ""
    openai_compat_api_key: SecretStr = SecretStr("")
    ollama_base_url: str = "http://localhost:11434/v1"

    # --- Rate limits per provider+model (0 = unlimited) --------------------
    # Groq free tier (2026-12): 30 RPM, 8000 tokens/min, 1000 requests/day per model.
    groq_rpm: int = 30
    groq_tpm: int = 8000
    gemini_rpm: int = 10
    gemini_tpm: int = 0
    ollama_rpm: int = 0
    openai_compat_rpm: int = 60
    openai_compat_tpm: int = 0
    max_retries: int = 4
    request_timeout_s: float = 60.0

    ollama_enabled: bool = False  # list Ollama in the model picker (needs a local server)

    # --- Web app ----------------------------------------------------------
    allow_registration: bool = True
    cookie_secure: bool = False        # set true when served over HTTPS
    session_days: int = 30             # login cookie lifetime
    live_idle_minutes: int = 30        # Live: write a chat to memory after this much idle time
    context_max_tokens: int = 3000     # current-chat context sent with each reply (approx.)
    write_chunk_tokens: int = 3500     # max session tokens per write-path request (approx.)
    model_list_ttl_s: int = 600        # cache provider model lists for the picker

    # --- Storage ----------------------------------------------------------
    data_dir: Path = Field(default=REPO_ROOT / "data")
    db_path: Path | None = None  # default: <data_dir>/chainrsum.db
    local_judge_path: Path | None = None  # default: <data_dir>/distilled_judge.json
    llm_cache: bool = True

    @property
    def database_path(self) -> Path:
        return self.db_path or (self.data_dir / "chainrsum.db")

    @property
    def distilled_judge_path(self) -> Path:
        return self.local_judge_path or (self.data_dir / "distilled_judge.json")


@lru_cache
def get_settings() -> Settings:
    return Settings()
