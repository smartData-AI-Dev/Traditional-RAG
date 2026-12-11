"""Generation layer: LLM factory and prompt templates."""

from traditional_rag.generation.llm import create_chat_model
from traditional_rag.generation.prompts import SYSTEM_PROMPT, format_rag_prompt

__all__ = ["SYSTEM_PROMPT", "create_chat_model", "format_rag_prompt"]

