"""Modular LLM provider layer (Ollama active, Anthropic/Claude placeholder)."""

from code_review_agent.llm.anthropic_provider import AnthropicProvider
from code_review_agent.llm.base import (
    BaseLLMProvider,
    ProviderHealth,
    extract_llm_review_response,
)
from code_review_agent.llm.factory import create_llm
from code_review_agent.llm.ollama_provider import OllamaProvider

__all__ = [
    "AnthropicProvider",
    "BaseLLMProvider",
    "OllamaProvider",
    "ProviderHealth",
    "create_llm",
    "extract_llm_review_response",
]
