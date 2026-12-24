"""Provider abstraction aligned with ``agents.base.LLMClientProtocol``."""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from code_review_agent.agents.base import LLMClientProtocol
from code_review_agent.exceptions import LLMProviderError
from code_review_agent.schemas import LLMReviewResponse

_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


class ProviderHealth(BaseModel):
    """Result of checking whether an LLM provider and target model are reachable."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    available: bool
    provider: str
    model: str
    model_available: bool | None = None
    available_models: list[str] = Field(default_factory=list)
    detail: str


class BaseLLMProvider(ABC, LLMClientProtocol):
    """Abstract base class for concrete LLM providers.

    Inherits from ``agents.base.LLMClientProtocol`` so there is a single
    shared contract across the agents and provider layers.
    """

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Short identifier matching ``FindingSource`` (e.g. ``ollama``)."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Configured model name for this provider."""

    @abstractmethod
    def check_availability(self) -> ProviderHealth:
        """Check whether the provider endpoint and configured model are ready."""

    def is_available(self) -> bool:
        """Convenience boolean wrapper around ``check_availability()``."""
        return self.check_availability().available

    @abstractmethod
    def invoke_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> LLMReviewResponse:
        """Invoke the model and return a validated ``LLMReviewResponse``."""


def extract_llm_review_response(raw: object, *, provider: str) -> LLMReviewResponse:
    """Validate a raw provider result into ``LLMReviewResponse``."""
    try:
        if isinstance(raw, LLMReviewResponse):
            return raw
        if isinstance(raw, dict):
            return LLMReviewResponse.model_validate(raw)
        if isinstance(raw, str):
            text = raw.strip()
            match = _FENCED_JSON_RE.search(text)
            if match:
                text = match.group(1).strip()
            parsed = json.loads(text)
            return LLMReviewResponse.model_validate(parsed)
    except (json.JSONDecodeError, ValidationError, TypeError, ValueError) as exc:
        raise LLMProviderError(
            f"Malformed structured response from {provider}: {exc}",
            provider=provider,
        ) from exc

    raise LLMProviderError(
        f"Unexpected response type from {provider}: {type(raw).__name__}",
        provider=provider,
    )
