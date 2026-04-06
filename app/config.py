from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv


load_dotenv()


@dataclass(frozen=True)
class Settings:
    api_key: str | None = os.getenv("API_KEY") or None
    cors_origins: str = os.getenv("CORS_ORIGINS", "*")
    host: str = os.getenv("HOST", "0.0.0.0")
    port: int = int(os.getenv("PORT", "8000"))
    llm_provider: str = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
    llm_base_url: str = os.getenv("LLM_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
    llm_model: str = os.getenv("LLM_MODEL", "llama3.1")
    llm_api_key: str | None = os.getenv("LLM_API_KEY") or None
    llm_timeout_seconds: float = float(os.getenv("LLM_TIMEOUT_SECONDS", "120"))


settings = Settings()
