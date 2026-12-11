"""Unit tests for PDF loading and text splitting."""

from pathlib import Path

import pytest

from traditional_rag.ingestion import load_pdfs, load_single_pdf, split_documents


def test_load_and_split_pdfs(sample_pdf_dir: Path) -> None:
    docs, files = load_pdfs(sample_pdf_dir)
    assert len(files) == 1
    assert len(docs) == 2
    assert docs[0].metadata["source_file"] == "ungulates.pdf"
    assert docs[0].metadata["page"] == 1

    chunks = split_documents(docs, chunk_size=200, chunk_overlap=20)
    assert len(chunks) >= 2
    assert all("chunk_id" in c.metadata for c in chunks)


def test_load_single_pdf_missing_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_single_pdf(tmp_path / "missing.pdf")

