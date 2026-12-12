"""Application settings loaded from environment variables."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for parsing, pgvector indexing, and multimodal RAG."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    vision_model: str = "gpt-4o-mini"
    synthesis_model: str = "gpt-4o-mini"

    database_url: str = "postgresql://postgres:postgres@localhost:5432/doc_intel"
    embedding_model: str = "BAAI/bge-base-en-v1.5"
    embedding_dim: int = 768

    figures_dir: str = "data/extracted_figures"
    samples_dir: str = "data/samples"

    child_top_k: int = 15
    parent_top_k: int = 4


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached runtime settings."""
    return Settings()
