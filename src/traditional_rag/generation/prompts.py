"""Prompt templates for grounded RAG generation."""

from traditional_rag.schemas.rag import RetrievedChunk

SYSTEM_PROMPT = (
    "You are a helpful, accurate research assistant. Answer the user's question "
    "using ONLY the provided context excerpts. Always cite your sources inline "
    "using [source_file, p. X]. If the context does not contain enough "
    "information to answer the question, state that clearly without fabricating facts."
)


def format_rag_prompt(question: str, chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks and user question into a grounded prompt."""
    context_blocks = [
        f"[{i}] Source: {chunk.source_file}, p. {chunk.page} (score: {chunk.score:.2f})\n{chunk.content}"
        for i, chunk in enumerate(chunks, start=1)
    ]
    context = "\n\n---\n\n".join(context_blocks)
    return f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"

