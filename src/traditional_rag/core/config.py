"""Application configuration loaded from environment variables and .env."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

LLMProvider = Literal["ollama", "openai", "gemini", "extractive"]


class Settings(BaseSettings):
    """Configuration for ingestion, vector store, retrieval, and generation."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Application
    app_name: str = Field(default="Traditional RAG")
    log_level: str = Field(default="INFO")

    # Paths & ChromaDB
    rag_pdf_dir: Path = Field(default=Path("data/pdf"))
    rag_chroma_dir: Path = Field(default=Path("data/chroma_db"))
    rag_collection_name: str = Field(default="traditional_rag")

    # Embeddings & Chunking
    rag_embedding_model: str = Field(default="sentence-transformers/all-MiniLM-L6-v2")
    rag_chunk_size: int = Field(default=1000, ge=100)
    rag_chunk_overlap: int = Field(default=200, ge=0)
    rag_top_k: int = Field(default=4, ge=1, le=50)

    # LLM
    rag_llm_provider: LLMProvider = Field(default="ollama")
    rag_llm_model: str = Field(default="llama3.2")
    rag_llm_temperature: float = Field(default=0.1, ge=0.0, le=2.0)

    # Provider credentials / endpoints
    ollama_base_url: str = Field(default="http://localhost:11434")
    openai_api_key: str | None = Field(default=None)
    google_api_key: str | None = Field(default=None)


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()

