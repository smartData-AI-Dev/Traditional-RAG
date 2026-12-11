# Traditional RAG

Production-ready, end-to-end Retrieval-Augmented Generation (RAG) system for PDF documents built with LangChain, SentenceTransformers, ChromaDB, FastAPI, and Streamlit.

## Project Structure

```text
Traditional_RAG/
├── .github/workflows/ci.yml       # CI pipeline (uv sync + pytest)
├── data/
│   ├── pdf/                       # Source PDF documents
│   └── chroma_db/                 # Persisted ChromaDB vector store (gitignored)
├── docker/
│   ├── Dockerfile                 # Container image
│   └── docker-compose.yml         # API + Streamlit UI stack
├── docs/
│   └── architecture.md            # Layered architecture overview
├── notebooks/                     # Exploratory Jupyter notebooks
├── src/traditional_rag/
│   ├── core/                      # Config & structured logging
│   ├── ingestion/                 # PDF loaders & deterministic chunking
│   ├── retrieval/                 # Embeddings & ChromaDB vector store
│   ├── generation/                # LLM factory & grounded prompts
│   ├── services/                  # RAGService orchestration
│   ├── schemas/                   # Pydantic domain & API schemas
│   └── interfaces/                # CLI, FastAPI REST API, Streamlit UI
├── tests/
│   ├── conftest.py                # Shared fixtures & test doubles
│   ├── unit/                      # Unit tests (ingestion, vectorstore)
│   └── integration/               # Integration tests (RAGService, FastAPI)
├── .env.example
├── Makefile
└── pyproject.toml
```

## Setup

```bash
cp .env.example .env
uv sync
```

Configure `RAG_LLM_PROVIDER` in `.env`:
- `ollama` (default): local Ollama (`RAG_LLM_MODEL=llama3.2`)
- `openai`: OpenAI (`OPENAI_API_KEY=...`)
- `gemini`: Google Gemini (`GOOGLE_API_KEY=...`)
- `extractive`: offline retrieval-only mode (no LLM required)

## Usage

### CLI (`traditional-rag`)

```bash
uv run traditional-rag ingest
uv run traditional-rag query "What ungulate species are covered in this report?" --provider extractive
uv run traditional-rag chat
uv run traditional-rag stats
```

### FastAPI REST API

```bash
uv run traditional-rag serve-api --port 8000
# Endpoints: GET /health, GET /stats, POST /ingest, POST /upload, POST /query
```

### Streamlit Web UI

```bash
uv run traditional-rag serve-ui --port 8501
```

### Docker

```bash
docker compose -f docker/docker-compose.yml up --build
```

## Testing

```bash
uv run pytest -v
```
