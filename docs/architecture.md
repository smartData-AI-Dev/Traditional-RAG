# System Architecture

## Layered Design

The codebase follows a clean, layered architecture under `src/traditional_rag/`:

1. **Core (`core/`)**: Centralized `pydantic-settings` configuration (`Settings`) and structured logging (`get_logger`).
2. **Schemas (`schemas/`)**: Typed Pydantic models for domain results (`IngestStats`, `RetrievedChunk`, `RAGResponse`) and REST API contracts.
3. **Ingestion (`ingestion/`)**: PDF extraction (`PyMuPDFLoader` / `PyPDFLoader`) and recursive text chunking with deterministic SHA-256 `chunk_id`s for idempotent upserts.
4. **Retrieval (`retrieval/`)**: Normalized local embeddings via `SentenceTransformerEmbeddings` and persistent cosine-similarity search in `ChromaVectorStore`.
5. **Generation (`generation/`)**: Provider-agnostic LLM factory (`ollama`, `openai`, `gemini`, `extractive`) and grounded citation prompts.
6. **Services (`services/`)**: `RAGService` orchestrating ingestion, retrieval, and generation without coupling to any delivery mechanism.
7. **Interfaces (`interfaces/`)**: Thin delivery layers for CLI (`cli.py`), REST API (`api.py`), and Streamlit Web UI (`ui.py`).

