"""Centralized exception hierarchy and error-formatting helpers."""

from __future__ import annotations

from typing import Any


class CodeReviewError(Exception):
    """Base exception for all AI Code Review Agent errors."""

    def __init__(self, message: str, *, context: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.context: dict[str, Any] = dict(context) if context else {}

    def __str__(self) -> str:
        if not self.context:
            return self.message
        details = ", ".join(f"{key}={value!r}" for key, value in self.context.items())
        return f"{self.message} ({details})"


class ConfigurationError(CodeReviewError):
    """Raised when configuration values are invalid or inconsistent."""


class InputValidationError(CodeReviewError):
    """Raised when user-submitted Python code or metadata fails validation."""


class StaticAnalysisError(CodeReviewError):
    """Raised when a deterministic static-analysis tool fails unexpectedly."""

    def __init__(
        self,
        message: str,
        *,
        tool_name: str | None = None,
        context: dict[str, Any] | None = None,
    ) -> None:
        merged = dict(context) if context else {}
        if tool_name is not None:
            merged["tool_name"] = tool_name
        super().__init__(message, context=merged)
        self.tool_name = tool_name


class ToolTimeoutError(StaticAnalysisError):
    """Raised when an external static-analysis tool exceeds its timeout."""


class LLMProviderError(CodeReviewError):
    """Raised when an LLM provider encounters an error during invocation."""

    def __init__(
        self,
        message: str,
        *,
        provider: str | None = None,
        context: dict[str, Any] | None = None,
    ) -> None:
        merged = dict(context) if context else {}
        if provider is not None:
            merged["provider"] = provider
        super().__init__(message, context=merged)
        self.provider = provider


class LLMUnavailableError(LLMProviderError):
    """Raised when the configured LLM provider is unreachable or not configured."""


class AgentExecutionError(CodeReviewError):
    """Raised when a specialist review agent encounters an unrecoverable error."""

    def __init__(
        self,
        message: str,
        *,
        agent_name: str | None = None,
        context: dict[str, Any] | None = None,
    ) -> None:
        merged = dict(context) if context else {}
        if agent_name is not None:
            merged["agent_name"] = agent_name
        super().__init__(message, context=merged)
        self.agent_name = agent_name


class ReportGenerationError(CodeReviewError):
    """Raised when aggregating or formatting a review report fails."""


def format_exception_detail(exc: BaseException) -> str:
    """Return a concise, uniform string describing an exception."""
    return f"{type(exc).__name__}: {exc}"
