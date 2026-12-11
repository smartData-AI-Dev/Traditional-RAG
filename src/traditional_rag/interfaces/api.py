"""FastAPI REST API for Traditional RAG."""

from functools import lru_cache
from pathlib import Path
import shutil

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile

from traditional_rag.core.config import get_settings
from traditional_rag.schemas import (
    ChunkOut,
    IngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
)
from traditional_rag.services import RAGService

app = FastAPI(
    title="Traditional RAG API",
    version="0.1.0",
    description="End-to-end PDF Retrieval-Augmented Generation API.",
)


@lru_cache
def get_rag_service() -> RAGService:
    """Return a cached RAGService instance."""
    return RAGService(settings=get_settings())


@app.get("/health")
def health() -> dict[str, str]:
    """Health check endpoint."""
    return {"status": "ok"}


@app.get("/stats")
def stats(service: RAGService = Depends(get_rag_service)) -> dict[str, object]:
    """Return vector store and model configuration stats."""
    return service.stats()


@app.post("/ingest", response_model=IngestResponse)
def ingest(
    req: IngestRequest,
    service: RAGService = Depends(get_rag_service),
) -> IngestResponse:
    """Ingest PDFs from the configured or specified directory."""
    try:
        pdf_dir = Path(req.pdf_dir) if req.pdf_dir else None
        result = service.ingest(pdf_dir=pdf_dir, reset=req.reset)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return IngestResponse(**result.model_dump())


@app.post("/upload", response_model=IngestResponse)
def upload_pdf(
    file: UploadFile = File(...),
    service: RAGService = Depends(get_rag_service),
) -> IngestResponse:
    """Upload a single PDF file, save it to the PDF directory, and index it."""
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    target_dir = service.settings.rag_pdf_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    dest = target_dir / Path(file.filename).name

    with dest.open("wb") as out:
        shutil.copyfileobj(file.file, out)

    result = service.ingest_file(dest)
    return IngestResponse(**result.model_dump())


@app.post("/query", response_model=QueryResponse)
def query(
    req: QueryRequest,
    service: RAGService = Depends(get_rag_service),
) -> QueryResponse:
    """Retrieve relevant chunks and generate an answer."""
    try:
        res = service.query(req.question, top_k=req.top_k)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"LLM invocation failed: {exc}") from exc

    return QueryResponse(
        question=res.question,
        answer=res.answer,
        provider=res.provider,
        model=res.model,
        chunks=[ChunkOut(**c.model_dump()) for c in res.chunks],
    )

