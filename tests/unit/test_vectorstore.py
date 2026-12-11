"""Unit tests for ChromaVectorStore."""

from pathlib import Path

from langchain_core.documents import Document

from traditional_rag.retrieval import ChromaVectorStore


def test_vectorstore_upsert_search_and_reset(tmp_path: Path, deterministic_embeddings) -> None:
    store = ChromaVectorStore(
        persist_dir=tmp_path / "chroma",
        collection_name="test_col",
        embeddings=deterministic_embeddings,
    )
    docs = [
        Document(
            page_content="Chital deer inhabit open grasslands.",
            metadata={"source_file": "a.pdf", "file_path": "/a.pdf", "page": 1, "chunk_index": 0, "chunk_id": "id1"},
        ),
        Document(
            page_content="Sambar is a forest-dwelling ungulate.",
            metadata={"source_file": "a.pdf", "file_path": "/a.pdf", "page": 2, "chunk_index": 1, "chunk_id": "id2"},
        ),
    ]
    assert store.add_documents(docs) == 2
    assert store.count() == 2

    # Idempotent upsert
    assert store.add_documents(docs) == 2
    assert store.count() == 2

    results = store.similarity_search("chital deer", k=1)
    assert len(results) == 1
    assert "a.pdf" in store.list_sources()

    store.reset()
    assert store.count() == 0

