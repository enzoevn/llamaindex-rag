from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        # Prioridad: .env.local > .env
        # Si .env.local existe, se usa para desarrollo local
        # Si no, se usa .env para Docker
        env_file=(".env.local", ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- vLLM Configuration ---
    # Main LLM for generation
    vllm_main_url: str = "http://localhost:8080/v1"
    vllm_main_model: str = "Qwen/Qwen3.5-397B-A17B-FP8"

    # Reranker service
    reranker_url: str = "http://localhost:8081/v1"
    reranker_model: str = "Qwen/Qwen3-Reranker-8B"

    # Embedding service
    embed_url: str = "http://localhost:8082/v1"
    embed_model: str = "Qwen/Qwen3-Embedding-8B"

    # --- Qdrant Configuration ---
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    qdrant_api_key: str | None = None
    qdrant_collection: str = "rag-llamaindex"

    # --- LLM API Key (for external endpoints) ---
    llm_api_key: str | None = None

    # --- LLM Extra Parameters ---
    # Extra params to include in every LLM chat/completions request body
    # e.g., {"think": false} for Ollama/LiteLLM or {"chat_template_kwargs": {"enable_thinking": false}} for vLLM
    llm_extra_params: dict | None = None

    # --- RAG Configuration ---
    chunk_size: int = 500
    chunk_overlap: int = 50


@lru_cache
def get_settings() -> Settings:
    return Settings()
