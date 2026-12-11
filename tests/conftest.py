"""Shared pytest fixtures and lightweight test doubles."""

from pathlib import Path
from typing import Any

import fitz
import pytest
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult


class DeterministicEmbeddings(Embeddings):
    """Lightweight deterministic embeddings for fast offline tests."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)

    @staticmethod
    def _vec(text: str) -> list[float]:
        lower = text.lower()
        return [
            float(lower.count("chital") + lower.count("deer") + 1),
            float(lower.count("sambar") + lower.count("forest") + 1),
            float(lower.count("tiger") + lower.count("prey") + 1),
            float(len(text) % 10 + 1),
        ]


class StubChatModel(BaseChatModel):
    """Stub chat model returning a predictable grounded answer."""

    @property
    def _llm_type(self) -> str:
        return "stub"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        last_msg = messages[-1].content
        reply = f"Grounded answer based on context. Received prompt length={len(last_msg)}."
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=reply))])


@pytest.fixture
def deterministic_embeddings() -> DeterministicEmbeddings:
    return DeterministicEmbeddings()


@pytest.fixture
def stub_chat_model() -> StubChatModel:
    return StubChatModel()


@pytest.fixture
def sample_pdf_dir(tmp_path: Path) -> Path:
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    doc = fitz.open()
    page1 = doc.new_page()
    page1.insert_text(
        (72, 72),
        "Chital (Axis axis) is one of the most abundant ungulates in Indian forests.",
    )
    page2 = doc.new_page()
    page2.insert_text(
        (72, 72),
        "Sambar (Rusa unicolor) is a large deer species that serves as key tiger prey.",
    )
    doc.save(str(pdf_dir / "ungulates.pdf"))
    doc.close()
    return pdf_dir

