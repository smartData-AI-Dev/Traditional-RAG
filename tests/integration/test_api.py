"""Integration tests for FastAPI endpoints."""

from pathlib import Path

from fastapi.testclient import TestClient

from traditional_rag.core.config import Settings
from traditional_rag.interfaces.api import app, get_rag_service
from traditional_rag.services import RAGService


def test_api_health_stats_and_query(
    tmp_path: Path,
    sample_pdf_dir: Path,
    deterministic_embeddings,
    stub_chat_model,
) -> None:
    settings = Settings(
        rag_pdf_dir=sample_pdf_dir,
        rag_chroma_dir=tmp_path / "chroma",
        rag_collection_name="test_api_rag",
        rag_llm_provider="ollama",
        rag_llm_model="stub",
        rag_chunk_size=300,
        rag_chunk_overlap=50,
    )
    service = RAGService(
        settings=settings,
        embeddings=deterministic_embeddings,
        chat_model=stub_chat_model,
    )
    stats = service.ingest()

    app.dependency_overrides[get_rag_service] = lambda: service
    try:
        client = TestClient(app)
        assert client.get("/health").status_code == 200
        assert client.get("/stats").json()["total_chunks"] == stats.total_chunks_in_store

        q_resp = client.post("/query", json={"question": "What is Chital?", "top_k": 2})
        assert q_resp.status_code == 200
        assert "Grounded answer" in q_resp.json()["answer"]
    finally:
        app.dependency_overrides.clear()

