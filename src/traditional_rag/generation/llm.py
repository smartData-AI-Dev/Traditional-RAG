"""Configurable LLM factory supporting Ollama, OpenAI, Gemini, and extractive fallback."""

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

from traditional_rag.core.config import Settings


def create_chat_model(settings: Settings) -> BaseChatModel | None:
    """Instantiate a chat model based on settings, or None for extractive mode."""
    provider = settings.rag_llm_provider

    if provider == "extractive":
        return None

    if provider == "ollama":
        return ChatOllama(
            model=settings.rag_llm_model,
            base_url=settings.ollama_base_url,
            temperature=settings.rag_llm_temperature,
        )

    if provider == "openai":
        if not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY is required when RAG_LLM_PROVIDER=openai.")
        return ChatOpenAI(
            model=settings.rag_llm_model,
            api_key=settings.openai_api_key,
            temperature=settings.rag_llm_temperature,
        )

    if provider == "gemini":
        if not settings.google_api_key:
            raise ValueError("GOOGLE_API_KEY is required when RAG_LLM_PROVIDER=gemini.")
        return ChatGoogleGenerativeAI(
            model=settings.rag_llm_model,
            google_api_key=settings.google_api_key,
            temperature=settings.rag_llm_temperature,
        )

    raise ValueError(f"Unsupported LLM provider: {provider}")

