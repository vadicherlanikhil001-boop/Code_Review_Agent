"""Factory for selecting and constructing the configured LLM provider."""

from __future__ import annotations

from code_review_agent.config import Settings
from code_review_agent.exceptions import ConfigurationError
from code_review_agent.llm.anthropic_provider import AnthropicProvider
from code_review_agent.llm.base import BaseLLMProvider
from code_review_agent.llm.ollama_provider import OllamaProvider

SUPPORTED_PROVIDERS: tuple[str, ...] = ("ollama", "anthropic")


def create_llm(settings: Settings | None = None) -> BaseLLMProvider:
    """Create a concrete ``BaseLLMProvider`` based on application settings."""
    active_settings = settings if settings is not None else Settings()
    provider_name = str(active_settings.llm_provider).strip().lower()

    if provider_name == "ollama":
        return OllamaProvider(
            base_url=active_settings.ollama_base_url,
            model=active_settings.ollama_model,
            timeout_seconds=active_settings.ollama_timeout_seconds,
            temperature=active_settings.temperature,
        )

    if provider_name == "anthropic":
        return AnthropicProvider(
            model=active_settings.anthropic_model,
            api_key=active_settings.anthropic_api_key,
        )

    raise ConfigurationError(
        f"Unsupported LLM provider: {active_settings.llm_provider!r}. "
        f"Supported providers: {list(SUPPORTED_PROVIDERS)}",
        context={"llm_provider": active_settings.llm_provider},
    )
