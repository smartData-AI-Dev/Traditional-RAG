"""End-to-end RAG orchestration service."""

from pathlib import Path

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from traditional_rag.core.config import Settings, get_settings
from traditional_rag.core.logging import get_logger
from traditional_rag.generation import SYSTEM_PROMPT, create_chat_model, format_rag_prompt
from traditional_rag.ingestion import load_pdfs, load_single_pdf, split_documents
from traditional_rag.retrieval import ChromaVectorStore, SentenceTransformerEmbeddings
from traditional_rag.schemas import IngestStats, RAGResponse, RetrievedChunk


class RAGService:
    """Coordinates PDF ingestion, ChromaDB retrieval, and LLM answer generation."""

    def __init__(
        self,
        settings: Settings | None = None,
        embeddings: Embeddings | None = None,
        chat_model: BaseChatModel | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.logger = get_logger(__name__, level=self.settings.log_level)
        self.embeddings: Embeddings = embeddings or SentenceTransformerEmbeddings(
            self.settings.rag_embedding_model
        )
        self.vectorstore = ChromaVectorStore(
            persist_dir=self.settings.rag_chroma_dir,
            collection_name=self.settings.rag_collection_name,
            embeddings=self.embeddings,
        )
        self._chat_model = chat_model

    @property
    def chat_model(self) -> BaseChatModel | None:
        """Lazily initialize the configured chat model."""
        if self._chat_model is None and self.settings.rag_llm_provider != "extractive":
            self._chat_model = create_chat_model(self.settings)
        return self._chat_model

    def ingest(self, pdf_dir: Path | None = None, reset: bool = False) -> IngestStats:
        """Load all PDFs from a directory, chunk them, and index into ChromaDB."""
        if reset:
            self.logger.info("Resetting vector store collection '%s'", self.settings.rag_collection_name)
            self.vectorstore.reset()

        target_dir = Path(pdf_dir) if pdf_dir is not None else self.settings.rag_pdf_dir
        docs, pdf_files = load_pdfs(target_dir)
        chunks = split_documents(
            docs,
            chunk_size=self.settings.rag_chunk_size,
            chunk_overlap=self.settings.rag_chunk_overlap,
        )
        added = self.vectorstore.add_documents(chunks)
        total = self.vectorstore.count()
        self.logger.info(
            "Ingested %d file(s), %d pages, %d chunks (total=%d)",
            len(pdf_files),
            len(docs),
            added,
            total,
        )
        return IngestStats(
            files_processed=len(pdf_files),
            pages_loaded=len(docs),
            chunks_indexed=added,
            total_chunks_in_store=total,
        )

    def ingest_file(self, pdf_path: Path) -> IngestStats:
        """Load, chunk, and index a single PDF file."""
        docs = load_single_pdf(pdf_path)
        chunks = split_documents(
            docs,
            chunk_size=self.settings.rag_chunk_size,
            chunk_overlap=self.settings.rag_chunk_overlap,
        )
        added = self.vectorstore.add_documents(chunks)
        total = self.vectorstore.count()
        self.logger.info("Ingested '%s': %d pages, %d chunks", pdf_path.name, len(docs), added)
        return IngestStats(
            files_processed=1,
            pages_loaded=len(docs),
            chunks_indexed=added,
            total_chunks_in_store=total,
        )

    def retrieve(self, question: str, top_k: int | None = None) -> list[RetrievedChunk]:
        """Retrieve top-k relevant chunks for a query."""
        k = top_k or self.settings.rag_top_k
        scored = self.vectorstore.similarity_search(question, k=k)
        return [
            RetrievedChunk(
                content=doc.page_content,
                source_file=str(doc.metadata.get("source_file", "unknown")),
                page=int(doc.metadata.get("page", 0)),
                score=round(score, 4),
            )
            for doc, score in scored
        ]

    def query(self, question: str, top_k: int | None = None) -> RAGResponse:
        """Retrieve context and generate a grounded answer."""
        chunks = self.retrieve(question, top_k=top_k)
        if not chunks:
            return RAGResponse(
                question=question,
                answer="No indexed documents found. Please ingest PDFs first.",
                chunks=[],
                provider=self.settings.rag_llm_provider,
                model=self.settings.rag_llm_model,
            )

        if self.chat_model is None:
            return RAGResponse(
                question=question,
                answer=self._format_extractive_answer(chunks),
                chunks=chunks,
                provider="extractive",
                model="retrieval-only",
            )

        user_prompt = format_rag_prompt(question, chunks)
        response = self.chat_model.invoke(
            [
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=user_prompt),
            ]
        )
        content = response.content if isinstance(response.content, str) else str(response.content)
        return RAGResponse(
            question=question,
            answer=content.strip(),
            chunks=chunks,
            provider=self.settings.rag_llm_provider,
            model=self.settings.rag_llm_model,
        )

    @staticmethod
    def _format_extractive_answer(chunks: list[RetrievedChunk]) -> str:
        """Format retrieved chunks as a readable extractive response when no LLM is used."""
        lines = ["Top relevant excerpts from the indexed documents:"]
        for i, chunk in enumerate(chunks, start=1):
            snippet = chunk.content.replace("\n", " ").strip()
            if len(snippet) > 400:
                snippet = snippet[:397] + "..."
            lines.append(
                f"\n[{i}] ({chunk.source_file}, p. {chunk.page}, score {chunk.score:.2f}):\n{snippet}"
            )
        return "\n".join(lines)

    def stats(self) -> dict[str, object]:
        """Return vector store statistics and current configuration."""
        return {
            "collection_name": self.settings.rag_collection_name,
            "total_chunks": self.vectorstore.count(),
            "sources": self.vectorstore.list_sources(),
            "embedding_model": self.settings.rag_embedding_model,
            "llm_provider": self.settings.rag_llm_provider,
            "llm_model": self.settings.rag_llm_model,
        }

