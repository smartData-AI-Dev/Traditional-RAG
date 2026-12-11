"""Domain and API schemas for Traditional RAG."""

from pydantic import BaseModel, Field


class IngestStats(BaseModel):
    """Summary of an ingestion run."""

    files_processed: int
    pages_loaded: int
    chunks_indexed: int
    total_chunks_in_store: int


class RetrievedChunk(BaseModel):
    """A retrieved document chunk with its similarity score."""

    content: str
    source_file: str
    page: int
    score: float


class RAGResponse(BaseModel):
    """Complete RAG response including answer and cited chunks."""

    question: str
    answer: str
    chunks: list[RetrievedChunk]
    provider: str
    model: str


class IngestRequest(BaseModel):
    pdf_dir: str | None = Field(default=None, description="Optional directory of PDFs.")
    reset: bool = Field(default=False, description="Reset vector store before ingesting.")


class IngestResponse(BaseModel):
    files_processed: int
    pages_loaded: int
    chunks_indexed: int
    total_chunks_in_store: int


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: int | None = Field(default=None, ge=1, le=50)


class ChunkOut(BaseModel):
    content: str
    source_file: str
    page: int
    score: float


class QueryResponse(BaseModel):
    question: str
    answer: str
    provider: str
    model: str
    chunks: list[ChunkOut]

