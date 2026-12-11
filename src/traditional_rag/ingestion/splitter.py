"""Text chunking and deterministic chunk ID generation."""

import hashlib

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def _make_chunk_id(doc: Document, chunk_index: int) -> str:
    """Create a deterministic ID for idempotent vector store upserts."""
    source = doc.metadata.get("source_file", "unknown")
    page = doc.metadata.get("page", 0)
    digest = hashlib.sha256(
        f"{source}:{page}:{chunk_index}:{doc.page_content}".encode("utf-8")
    ).hexdigest()[:16]
    return f"{source}-p{page}-c{chunk_index}-{digest}"


def split_documents(
    documents: list[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[Document]:
    """Split documents into overlapping chunks with deterministic chunk IDs."""
    if not documents:
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)

    for idx, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = idx
        chunk.metadata["chunk_id"] = _make_chunk_id(chunk, idx)

    return chunks

