"""PDF document loading utilities."""

from pathlib import Path
from typing import Literal

from langchain_community.document_loaders import PyMuPDFLoader, PyPDFLoader
from langchain_core.documents import Document

LoaderType = Literal["pymupdf", "pypdf"]


def load_single_pdf(pdf_path: Path, loader_type: LoaderType = "pymupdf") -> list[Document]:
    """Load a single PDF file into non-empty LangChain Document pages."""
    path = Path(pdf_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"PDF file not found: {path}")

    loader = PyMuPDFLoader(str(path)) if loader_type == "pymupdf" else PyPDFLoader(str(path))
    raw_docs = loader.load()

    documents: list[Document] = []
    for doc in raw_docs:
        content = doc.page_content.strip()
        if not content:
            continue
        page_num = int(doc.metadata.get("page", 0)) + 1
        documents.append(
            Document(
                page_content=content,
                metadata={
                    "source_file": path.name,
                    "file_path": str(path.resolve()),
                    "page": page_num,
                },
            )
        )
    return documents


def load_pdfs(pdf_dir: Path, loader_type: LoaderType = "pymupdf") -> tuple[list[Document], list[Path]]:
    """Recursively load all PDFs from a directory."""
    directory = Path(pdf_dir)
    if not directory.exists():
        raise FileNotFoundError(f"PDF directory not found: {directory}")

    pdf_files = sorted(directory.glob("**/*.pdf"))
    all_documents: list[Document] = []
    for pdf_file in pdf_files:
        all_documents.extend(load_single_pdf(pdf_file, loader_type=loader_type))

    return all_documents, pdf_files

