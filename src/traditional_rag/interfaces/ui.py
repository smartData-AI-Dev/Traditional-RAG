"""Streamlit web UI for Traditional RAG."""

from pathlib import Path
import streamlit as st

from traditional_rag.core.config import get_settings
from traditional_rag.services import RAGService

st.set_page_config(page_title="Traditional RAG", page_icon="📚", layout="wide")


@st.cache_resource
def load_service(provider: str, model: str, temperature: float) -> RAGService:
    """Cache the RAGService per LLM configuration."""
    settings = get_settings().model_copy(
        update={
            "rag_llm_provider": provider,
            "rag_llm_model": model,
            "rag_llm_temperature": temperature,
        }
    )
    return RAGService(settings=settings)


def main() -> None:
    defaults = get_settings()

    st.title("📚 Traditional RAG Assistant")
    st.caption("Ask questions grounded in your indexed PDF documents.")

    with st.sidebar:
        st.header("Configuration")
        providers = ["ollama", "openai", "gemini", "extractive"]
        provider = st.selectbox(
            "LLM Provider",
            options=providers,
            index=providers.index(defaults.rag_llm_provider),
        )
        model = st.text_input("Model Name", value=defaults.rag_llm_model)
        temperature = st.slider("Temperature", 0.0, 1.0, float(defaults.rag_llm_temperature), 0.05)
        top_k = st.slider("Top-K Chunks", 1, 10, int(defaults.rag_top_k))

        service = load_service(provider, model, temperature)

        st.divider()
        st.header("Document Ingestion")
        uploaded = st.file_uploader("Upload PDF", type=["pdf"])
        if uploaded is not None and st.button("Ingest Uploaded PDF", use_container_width=True):
            pdf_dir = service.settings.rag_pdf_dir
            pdf_dir.mkdir(parents=True, exist_ok=True)
            dest = pdf_dir / Path(uploaded.name).name
            dest.write_bytes(uploaded.getvalue())
            with st.spinner("Indexing PDF..."):
                stats = service.ingest_file(dest)
            st.success(f"Indexed {stats.chunks_indexed} chunks from {uploaded.name}.")

        if st.button("Re-index data/pdf", use_container_width=True):
            with st.spinner("Indexing PDFs..."):
                stats = service.ingest(reset=True)
            st.success(
                f"Indexed {stats.chunks_indexed} chunks from {stats.files_processed} file(s)."
            )

        st.divider()
        info = service.stats()
        st.metric("Indexed Chunks", info["total_chunks"])
        sources = info["sources"]
        if sources:
            st.caption("Indexed Sources:")
            for src in sources:
                st.write(f"- `{src}`")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("chunks"):
                with st.expander("Retrieved Sources"):
                    for i, c in enumerate(msg["chunks"], start=1):
                        st.markdown(f"**[{i}] {c['source_file']} (p. {c['page']}, score: {c['score']:.2f})**")
                        st.text(c["content"])

    if prompt := st.chat_input("Ask a question about your PDFs..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Retrieving context and generating answer..."):
                try:
                    res = service.query(prompt, top_k=top_k)
                    st.markdown(res.answer)
                    chunk_dicts = [c.model_dump() for c in res.chunks]
                    if chunk_dicts:
                        with st.expander("Retrieved Sources"):
                            for i, c in enumerate(chunk_dicts, start=1):
                                st.markdown(
                                    f"**[{i}] {c['source_file']} (p. {c['page']}, score: {c['score']:.2f})**"
                                )
                                st.text(c["content"])
                    st.session_state.messages.append(
                        {"role": "assistant", "content": res.answer, "chunks": chunk_dicts}
                    )
                except Exception as exc:
                    st.error(f"Error: {exc}")


if __name__ == "__main__":
    main()

