from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    ollama_base_url: str = "http://localhost:11435"
    ollama_embed_model: str = "qwen3-embedding:8b"
    ollama_llm_model: str = "qwen3-vl:8b"

    qdrant_host: str = "vdb-dda049cf.lucantel.es"
    qdrant_port: int = 443
    qdrant_api_key: str | None = None
    qdrant_collection: str = "rag-llamaindex"

    chunk_size: int = 500
    chunk_overlap: int = 50


@lru_cache
def get_settings() -> Settings:
    return Settings()
