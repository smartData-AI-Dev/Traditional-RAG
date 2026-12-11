"""Command-line interface for Traditional RAG."""

import argparse
import subprocess
import sys
from pathlib import Path

from traditional_rag.core.config import Settings, get_settings
from traditional_rag.services import RAGService


def _build_settings(args: argparse.Namespace) -> Settings:
    """Create Settings with optional CLI overrides."""
    base = get_settings()
    updates: dict[str, object] = {}
    if getattr(args, "provider", None):
        updates["rag_llm_provider"] = args.provider
    if getattr(args, "model", None):
        updates["rag_llm_model"] = args.model
    return base.model_copy(update=updates) if updates else base


def main(argv: list[str] | None = None) -> int:
    """Entry point for the Traditional RAG CLI."""
    parser = argparse.ArgumentParser(
        prog="traditional-rag",
        description="End-to-end Traditional RAG over PDF documents.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_p = subparsers.add_parser("ingest", help="Ingest PDFs into ChromaDB.")
    ingest_p.add_argument("--dir", type=Path, default=None, help="Directory of PDFs.")
    ingest_p.add_argument("--reset", action="store_true", help="Reset vector store before ingesting.")

    query_p = subparsers.add_parser("query", help="Ask a single question.")
    query_p.add_argument("question", type=str, help="Question to answer.")
    query_p.add_argument("--top-k", type=int, default=None, help="Number of chunks to retrieve.")
    query_p.add_argument("--provider", type=str, default=None, help="LLM provider override.")
    query_p.add_argument("--model", type=str, default=None, help="LLM model override.")

    chat_p = subparsers.add_parser("chat", help="Interactive Q&A session.")
    chat_p.add_argument("--top-k", type=int, default=None, help="Number of chunks to retrieve.")
    chat_p.add_argument("--provider", type=str, default=None, help="LLM provider override.")
    chat_p.add_argument("--model", type=str, default=None, help="LLM model override.")

    subparsers.add_parser("stats", help="Show vector store statistics.")

    api_p = subparsers.add_parser("serve-api", help="Start the FastAPI server.")
    api_p.add_argument("--host", type=str, default="0.0.0.0")
    api_p.add_argument("--port", type=int, default=8000)

    ui_p = subparsers.add_parser("serve-ui", help="Start the Streamlit web UI.")
    ui_p.add_argument("--port", type=int, default=8501)

    args = parser.parse_args(argv)

    if args.command == "serve-api":
        import uvicorn

        uvicorn.run("traditional_rag.interfaces.api:app", host=args.host, port=args.port, reload=False)
        return 0

    if args.command == "serve-ui":
        ui_path = Path(__file__).parent / "ui.py"
        cmd = [sys.executable, "-m", "streamlit", "run", str(ui_path), "--server.port", str(args.port)]
        return subprocess.call(cmd)

    settings = _build_settings(args)
    service = RAGService(settings=settings)

    if args.command == "ingest":
        stats = service.ingest(pdf_dir=args.dir, reset=args.reset)
        print(
            f"Ingested {stats.files_processed} PDF(s), {stats.pages_loaded} pages, "
            f"{stats.chunks_indexed} chunks. Total in store: {stats.total_chunks_in_store}."
        )
        return 0

    if args.command == "stats":
        for key, value in service.stats().items():
            print(f"{key}: {value}")
        return 0

    if args.command == "query":
        res = service.query(args.question, top_k=args.top_k)
        print(f"\nAnswer ({res.provider}/{res.model}):\n{res.answer}\n")
        if res.chunks:
            print("Sources:")
            for c in res.chunks:
                print(f"  - {c.source_file} (p. {c.page}, score: {c.score:.2f})")
        return 0

    if args.command == "chat":
        print(f"Interactive RAG chat ({settings.rag_llm_provider}/{settings.rag_llm_model}). Type 'exit' to quit.")
        while True:
            try:
                question = input("\nYou: ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not question or question.lower() in {"exit", "quit", "q"}:
                break
            res = service.query(question, top_k=args.top_k)
            print(f"\nAssistant:\n{res.answer}")
            if res.chunks:
                cited = ", ".join(f"{c.source_file} p.{c.page}" for c in res.chunks)
                print(f"[Sources: {cited}]")
        return 0

    return 1

