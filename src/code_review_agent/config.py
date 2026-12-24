"""Centralized configuration for the AI Code Review Agent."""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from code_review_agent.exceptions import ConfigurationError
from code_review_agent.logging_config import LogFormat
from code_review_agent.schemas import ALL_AGENTS, AgentName

LLMProviderName = Literal["ollama", "anthropic"]
LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]

_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})
_FALSE_VALUES = frozenset({"0", "false", "no", "off"})


def _parse_bool(raw: str, name: str) -> bool:
    normalized = raw.strip().lower()
    if normalized in _TRUE_VALUES:
        return True
    if normalized in _FALSE_VALUES:
        return False
    raise ConfigurationError(f"Invalid boolean value for {name}: {raw!r}")


def _parse_int(raw: str, name: str) -> int:
    try:
        return int(raw.strip())
    except ValueError as exc:
        raise ConfigurationError(f"Invalid integer value for {name}: {raw!r}") from exc


def _parse_float(raw: str, name: str) -> float:
    try:
        return float(raw.strip())
    except ValueError as exc:
        raise ConfigurationError(f"Invalid float value for {name}: {raw!r}") from exc


def _parse_agents(raw: str, name: str) -> tuple[AgentName, ...]:
    parts = [part.strip().lower() for part in raw.split(",") if part.strip()]
    if not parts:
        raise ConfigurationError(f"{name} must specify at least one agent")
    invalid = [part for part in parts if part not in ALL_AGENTS]
    if invalid:
        raise ConfigurationError(
            f"Unknown agent(s) in {name}: {invalid}. Allowed: {list(ALL_AGENTS)}"
        )
    return tuple(dict.fromkeys(parts))  # type: ignore[return-value]


class Settings(BaseModel):
    """Immutable application settings loaded from defaults or environment variables."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    llm_provider: LLMProviderName = "ollama"
    enable_llm: bool = True
    static_only_fallback: bool = True

    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5-coder:7b"
    ollama_timeout_seconds: float = Field(default=60.0, gt=0.0, le=600.0)

    anthropic_api_key: str | None = Field(default=None, repr=False)
    anthropic_model: str = "claude-3-5-sonnet-latest"

    enabled_agents: tuple[AgentName, ...] = ALL_AGENTS
    max_source_bytes: int = Field(default=200_000, gt=0, le=5_000_000)
    max_project_files: int = Field(default=100, gt=0, le=1000)
    max_project_total_bytes: int = Field(default=5_000_000, gt=0, le=50_000_000)
    tool_timeout_seconds: float = Field(default=30.0, gt=0.0, le=300.0)
    temperature: float = Field(default=0.0, ge=0.0, le=1.0)

    log_level: LogLevel = "INFO"
    log_format: LogFormat = "text"

    @field_validator("ollama_base_url")
    @classmethod
    def validate_ollama_url(cls, value: str) -> str:
        stripped = value.strip().rstrip("/")
        if not stripped.startswith(("http://", "https://")):
            raise ValueError("ollama_base_url must start with http:// or https://")
        return stripped

    @field_validator("ollama_model", "anthropic_model")
    @classmethod
    def validate_model_name(cls, value: str, info) -> str:  # type: ignore[no-untyped-def]
        stripped = value.strip()
        if not stripped:
            raise ValueError(f"{info.field_name} must not be empty")
        return stripped

    @field_validator("enabled_agents")
    @classmethod
    def validate_enabled_agents(cls, value: tuple[AgentName, ...]) -> tuple[AgentName, ...]:
        if not value:
            raise ValueError("enabled_agents must contain at least one agent")
        return tuple(dict.fromkeys(value))

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        """Build Settings from the provided mapping (defaults to os.environ)."""
        source = os.environ if env is None else env
        data: dict[str, object] = {}

        if (val := source.get("CODE_REVIEW_LLM_PROVIDER")) is not None:
            data["llm_provider"] = val.strip().lower()
        if (val := source.get("CODE_REVIEW_ENABLE_LLM")) is not None:
            data["enable_llm"] = _parse_bool(val, "CODE_REVIEW_ENABLE_LLM")
        if (val := source.get("CODE_REVIEW_STATIC_ONLY_FALLBACK")) is not None:
            data["static_only_fallback"] = _parse_bool(val, "CODE_REVIEW_STATIC_ONLY_FALLBACK")

        if (val := source.get("OLLAMA_HOST")) is not None:
            data["ollama_base_url"] = val
        if (val := source.get("CODE_REVIEW_OLLAMA_MODEL")) is not None:
            data["ollama_model"] = val
        if (val := source.get("CODE_REVIEW_OLLAMA_TIMEOUT_SECONDS")) is not None:
            data["ollama_timeout_seconds"] = _parse_float(
                val, "CODE_REVIEW_OLLAMA_TIMEOUT_SECONDS"
            )

        if (val := source.get("ANTHROPIC_API_KEY")) is not None:
            stripped = val.strip()
            data["anthropic_api_key"] = stripped or None
        if (val := source.get("CODE_REVIEW_ANTHROPIC_MODEL")) is not None:
            data["anthropic_model"] = val

        if (val := source.get("CODE_REVIEW_ENABLED_AGENTS")) is not None:
            data["enabled_agents"] = _parse_agents(val, "CODE_REVIEW_ENABLED_AGENTS")
        if (val := source.get("CODE_REVIEW_MAX_SOURCE_BYTES")) is not None:
            data["max_source_bytes"] = _parse_int(val, "CODE_REVIEW_MAX_SOURCE_BYTES")
        if (val := source.get("CODE_REVIEW_MAX_PROJECT_FILES")) is not None:
            data["max_project_files"] = _parse_int(val, "CODE_REVIEW_MAX_PROJECT_FILES")
        if (val := source.get("CODE_REVIEW_MAX_PROJECT_TOTAL_BYTES")) is not None:
            data["max_project_total_bytes"] = _parse_int(
                val, "CODE_REVIEW_MAX_PROJECT_TOTAL_BYTES"
            )
        if (val := source.get("CODE_REVIEW_TOOL_TIMEOUT_SECONDS")) is not None:
            data["tool_timeout_seconds"] = _parse_float(
                val, "CODE_REVIEW_TOOL_TIMEOUT_SECONDS"
            )
        if (val := source.get("CODE_REVIEW_TEMPERATURE")) is not None:
            data["temperature"] = _parse_float(val, "CODE_REVIEW_TEMPERATURE")

        if (val := source.get("CODE_REVIEW_LOG_LEVEL")) is not None:
            data["log_level"] = val.strip().upper()
        if (val := source.get("CODE_REVIEW_LOG_FORMAT")) is not None:
            data["log_format"] = val.strip().lower()

        try:
            return cls(**data)  # type: ignore[arg-type]
        except ValidationError as exc:
            raise ConfigurationError(f"Invalid configuration: {exc}") from exc
