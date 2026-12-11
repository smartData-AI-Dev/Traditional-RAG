"""Integration tests for RAGService."""

from pathlib import Path

from traditional_rag.core.config import Settings
from traditional_rag.services import RAGService


def test_rag_service_extractive_and_llm(
    tmp_path: Path,
    sample_pdf_dir: Path,
    deterministic_embeddings,
    stub_chat_model,
) -> None:
    settings = Settings(
        rag_pdf_dir=sample_pdf_dir,
        rag_chroma_dir=tmp_path / "chroma",
        rag_collection_name="test_rag",
        rag_llm_provider="extractive",
        rag_llm_model="retrieval-only",
        rag_chunk_size=300,
        rag_chunk_overlap=50,
    )

    ext_service = RAGService(settings=settings, embeddings=deterministic_embeddings)
    stats = ext_service.ingest()
    assert stats.files_processed == 1
    assert stats.pages_loaded == 2
    assert stats.chunks_indexed >= 2

    ext_res = ext_service.query("Tell me about Chital")
    assert "Top relevant excerpts" in ext_res.answer
    assert len(ext_res.chunks) >= 1

    llm_service = RAGService(
        settings=settings.model_copy(update={"rag_llm_provider": "ollama"}),
        embeddings=deterministic_embeddings,
        chat_model=stub_chat_model,
    )
    llm_res = llm_service.query("What is Sambar?")
    assert "Grounded answer" in llm_res.answer

