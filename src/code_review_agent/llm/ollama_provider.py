"""Ollama LLM provider implementation using ``langchain-ollama``."""

from __future__ import annotations

from typing import Any

import httpx
import requests
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama

from code_review_agent.exceptions import (
    ConfigurationError,
    LLMProviderError,
    LLMUnavailableError,
)
from code_review_agent.llm.base import (
    BaseLLMProvider,
    ProviderHealth,
    extract_llm_review_response,
)
from code_review_agent.logging_config import get_logger
from code_review_agent.schemas import LLMReviewResponse

logger = get_logger("llm.ollama")

_HEALTH_CHECK_MAX_TIMEOUT = 10.0


def _model_matches(requested: str, installed_names: list[str]) -> bool:
    if requested in installed_names:
        return True
    return ":" not in requested and f"{requested}:latest" in installed_names


class OllamaProvider(BaseLLMProvider):
    """Concrete ``BaseLLMProvider`` backed by a local or remote Ollama server."""

    def __init__(
        self,
        *,
        base_url: str = "http://localhost:11434",
        model: str = "qwen2.5-coder:7b",
        timeout_seconds: float = 60.0,
        temperature: float = 0.0,
        chat_model: Any | None = None,
    ) -> None:
        normalized_url = base_url.strip().rstrip("/")
        if not normalized_url.startswith(("http://", "https://")):
            raise ConfigurationError(
                "Ollama base_url must start with http:// or https://",
                context={"base_url": base_url},
            )

        normalized_model = model.strip()
        if not normalized_model:
            raise ConfigurationError("Ollama model name must not be empty")

        if timeout_seconds <= 0:
            raise ConfigurationError(
                "Ollama timeout_seconds must be positive",
                context={"timeout_seconds": timeout_seconds},
            )

        self._base_url = normalized_url
        self._model = normalized_model
        self._timeout_seconds = timeout_seconds
        self._temperature = temperature
        self._chat_model = chat_model

    @property
    def provider_name(self) -> str:
        return "ollama"

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def base_url(self) -> str:
        return self._base_url

    @property
    def timeout_seconds(self) -> float:
        return self._timeout_seconds

    def _get_chat_model(self) -> Any:
        if self._chat_model is None:
            self._chat_model = ChatOllama(
                model=self._model,
                base_url=self._base_url,
                temperature=self._temperature,
                validate_model_on_init=False,
                client_kwargs={"timeout": self._timeout_seconds},
            )
        return self._chat_model

    def check_availability(self) -> ProviderHealth:
        """Query Ollama's ``/api/tags`` endpoint to verify server and model status."""
        tags_url = f"{self._base_url}/api/tags"
        probe_timeout = min(self._timeout_seconds, _HEALTH_CHECK_MAX_TIMEOUT)

        try:
            response = requests.get(tags_url, timeout=probe_timeout)
        except requests.Timeout:
            msg = f"Ollama health check timed out after {probe_timeout}s at {self._base_url}."
            logger.warning(msg)
            return ProviderHealth(
                available=False,
                provider=self.provider_name,
                model=self._model,
                model_available=False,
                detail=msg,
            )
        except requests.RequestException as exc:
            msg = f"Ollama server is unreachable at {self._base_url}: {exc}"
            logger.warning(msg)
            return ProviderHealth(
                available=False,
                provider=self.provider_name,
                model=self._model,
                model_available=False,
                detail=msg,
            )

        if response.status_code != 200:
            msg = (
                f"Ollama health check returned HTTP {response.status_code} "
                f"from {tags_url}."
            )
            logger.warning(msg)
            return ProviderHealth(
                available=False,
                provider=self.provider_name,
                model=self._model,
                model_available=False,
                detail=msg,
            )

        try:
            payload = response.json()
        except ValueError as exc:
            msg = f"Ollama health check returned invalid JSON: {exc}"
            logger.warning(msg)
            return ProviderHealth(
                available=False,
                provider=self.provider_name,
                model=self._model,
                model_available=False,
                detail=msg,
            )

        models_raw = payload.get("models") if isinstance(payload, dict) else None
        if not isinstance(models_raw, list):
            return ProviderHealth(
                available=False,
                provider=self.provider_name,
                model=self._model,
                model_available=False,
                detail="Ollama /api/tags response did not contain a 'models' list.",
            )

        installed: list[str] = []
        for entry in models_raw:
            if isinstance(entry, dict):
                name = entry.get("name") or entry.get("model")
                if isinstance(name, str) and name.strip():
                    installed.append(name.strip())

        if _model_matches(self._model, installed):
            return ProviderHealth(
                available=True,
                provider=self.provider_name,
                model=self._model,
                model_available=True,
                available_models=installed,
                detail=f"Ollama is reachable and model '{self._model}' is available.",
            )

        return ProviderHealth(
            available=False,
            provider=self.provider_name,
            model=self._model,
            model_available=False,
            available_models=installed,
            detail=(
                f"Ollama is reachable at {self._base_url}, but model '{self._model}' "
                "is not installed."
            ),
        )

    def invoke_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> LLMReviewResponse:
        """Invoke ``ChatOllama`` with structured output validation."""
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]
        try:
            chat_model = self._get_chat_model()
            runnable = chat_model.with_structured_output(LLMReviewResponse)
            raw_result = runnable.invoke(messages)
        except (TimeoutError, httpx.TimeoutException, requests.Timeout) as exc:
            raise LLMUnavailableError(
                f"Ollama request timed out after {self._timeout_seconds}s: {exc}",
                provider=self.provider_name,
                context={"base_url": self._base_url, "model": self._model},
            ) from exc
        except (
            ConnectionError,
            httpx.ConnectError,
            requests.ConnectionError,
            OSError,
        ) as exc:
            raise LLMUnavailableError(
                f"Could not connect to Ollama at {self._base_url}: {exc}",
                provider=self.provider_name,
                context={"base_url": self._base_url, "model": self._model},
            ) from exc
        except (LLMProviderError, LLMUnavailableError):
            raise
        except Exception as exc:
            raise LLMProviderError(
                f"Ollama invocation failed for model '{self._model}': {exc}",
                provider=self.provider_name,
                context={"base_url": self._base_url, "model": self._model},
            ) from exc

        return extract_llm_review_response(raw_result, provider=self.provider_name)
