"""Persistent ChromaDB vector store wrapper."""

from pathlib import Path

import chromadb
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings


class ChromaVectorStore:
    """Manages document embeddings and similarity search in ChromaDB."""

    def __init__(
        self,
        persist_dir: Path,
        collection_name: str,
        embeddings: Embeddings,
    ) -> None:
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self.embeddings = embeddings
        self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_documents(self, documents: list[Document], batch_size: int = 128) -> int:
        """Upsert chunked documents into ChromaDB in batches."""
        if not documents:
            return 0

        total_added = 0
        for start in range(0, len(documents), batch_size):
            batch = documents[start : start + batch_size]
            texts = [doc.page_content for doc in batch]
            metadatas = [
                {
                    "source_file": str(doc.metadata.get("source_file", "unknown")),
                    "file_path": str(doc.metadata.get("file_path", "")),
                    "page": int(doc.metadata.get("page", 0)),
                    "chunk_index": int(doc.metadata.get("chunk_index", 0)),
                }
                for doc in batch
            ]
            ids = [str(doc.metadata["chunk_id"]) for doc in batch]
            vectors = self.embeddings.embed_documents(texts)

            self._collection.upsert(
                ids=ids,
                documents=texts,
                metadatas=metadatas,
                embeddings=vectors,
            )
            total_added += len(batch)

        return total_added

    def similarity_search(self, query: str, k: int = 4) -> list[tuple[Document, float]]:
        """Return top-k documents with cosine similarity scores (0..1)."""
        total = self.count()
        if total == 0:
            return []

        query_vector = self.embeddings.embed_query(query)
        results = self._collection.query(
            query_embeddings=[query_vector],
            n_results=min(k, total),
            include=["documents", "metadatas", "distances"],
        )

        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        scored_docs: list[tuple[Document, float]] = []
        for text, meta, dist in zip(docs, metas, distances):
            similarity = max(0.0, min(1.0, 1.0 - float(dist)))
            scored_docs.append((Document(page_content=text, metadata=meta or {}), similarity))

        return scored_docs

    def count(self) -> int:
        """Return total number of stored chunks."""
        return self._collection.count()

    def list_sources(self) -> list[str]:
        """Return sorted list of unique source_file names in the collection."""
        if self.count() == 0:
            return []
        data = self._collection.get(include=["metadatas"])
        metadatas = data.get("metadatas") or []
        sources = {str(m.get("source_file", "unknown")) for m in metadatas if m}
        return sorted(sources)

    def reset(self) -> None:
        """Delete and recreate the ChromaDB collection."""
        self._client.delete_collection(name=self.collection_name)
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

