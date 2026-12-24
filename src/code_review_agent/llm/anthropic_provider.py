"""Placeholder Anthropic (Claude) provider for future integration.

Does not import or require ``langchain-anthropic`` and does not require an API
key until Claude support is explicitly implemented and enabled.
"""

from __future__ import annotations

from code_review_agent.llm.base import BaseLLMProvider, ProviderHealth
from code_review_agent.schemas import LLMReviewResponse

DEFAULT_ANTHROPIC_MODEL = "claude-3-5-sonnet-latest"
_NOT_IMPLEMENTED_MESSAGE = (
    "Anthropic (Claude) provider integration is not implemented yet. "
    "Install `langchain-anthropic` and complete `anthropic_provider.py` in a future phase."
)


class AnthropicProvider(BaseLLMProvider):
    """Unimplemented placeholder matching ``BaseLLMProvider`` / ``LLMClientProtocol``."""

    def __init__(
        self,
        *,
        model: str = DEFAULT_ANTHROPIC_MODEL,
        api_key: str | None = None,
    ) -> None:
        self._model = model.strip() or DEFAULT_ANTHROPIC_MODEL
        self._api_key_configured = bool(api_key and api_key.strip())

    @property
    def provider_name(self) -> str:
        return "anthropic"

    @property
    def model_name(self) -> str:
        return self._model

    def check_availability(self) -> ProviderHealth:
        return ProviderHealth(
            available=False,
            provider=self.provider_name,
            model=self._model,
            model_available=None,
            detail=_NOT_IMPLEMENTED_MESSAGE,
        )

    def invoke_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> LLMReviewResponse:
        del system_prompt, user_prompt
        raise NotImplementedError(_NOT_IMPLEMENTED_MESSAGE)
