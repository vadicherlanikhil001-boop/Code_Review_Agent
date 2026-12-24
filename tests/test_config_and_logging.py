"""Tests for configuration, exceptions, and centralized logging."""

from __future__ import annotations

import io
import json
import logging

import pytest

from code_review_agent.config import Settings
from code_review_agent.exceptions import (
    AgentExecutionError,
    CodeReviewError,
    ConfigurationError,
    LLMProviderError,
    StaticAnalysisError,
    format_exception_detail,
)
from code_review_agent.logging_config import (
    PACKAGE_LOGGER_NAME,
    configure_logging,
    get_logger,
)


def test_settings_defaults() -> None:
    settings = Settings()
    assert settings.llm_provider == "ollama"
    assert settings.enable_llm is True
    assert settings.static_only_fallback is True
    assert settings.ollama_base_url == "http://localhost:11434"
    assert settings.enabled_agents == ("debug", "security", "quality", "performance")
    assert settings.anthropic_api_key is None


def test_settings_from_env_parses_values() -> None:
    settings = Settings.from_env(
        {
            "CODE_REVIEW_LLM_PROVIDER": "anthropic",
            "CODE_REVIEW_ENABLE_LLM": "false",
            "CODE_REVIEW_STATIC_ONLY_FALLBACK": "yes",
            "OLLAMA_HOST": "http://127.0.0.1:11434/",
            "CODE_REVIEW_OLLAMA_MODEL": "llama3.2",
            "CODE_REVIEW_OLLAMA_TIMEOUT_SECONDS": "45.5",
            "ANTHROPIC_API_KEY": "sk-test-secret",
            "CODE_REVIEW_ENABLED_AGENTS": "security, debug, security",
            "CODE_REVIEW_MAX_SOURCE_BYTES": "100000",
            "CODE_REVIEW_TOOL_TIMEOUT_SECONDS": "15",
            "CODE_REVIEW_TEMPERATURE": "0.2",
            "CODE_REVIEW_LOG_LEVEL": "debug",
            "CODE_REVIEW_LOG_FORMAT": "json",
        }
    )
    assert settings.llm_provider == "anthropic"
    assert settings.enable_llm is False
    assert settings.static_only_fallback is True
    assert settings.ollama_base_url == "http://127.0.0.1:11434"
    assert settings.ollama_model == "llama3.2"
    assert settings.ollama_timeout_seconds == 45.5
    assert settings.anthropic_api_key == "sk-test-secret"
    assert "sk-test-secret" not in repr(settings)
    assert settings.enabled_agents == ("security", "debug")
    assert settings.max_source_bytes == 100000
    assert settings.tool_timeout_seconds == 15.0
    assert settings.temperature == 0.2
    assert settings.log_level == "DEBUG"
    assert settings.log_format == "json"


@pytest.mark.parametrize(
    "env",
    [
        {"CODE_REVIEW_ENABLE_LLM": "maybe"},
        {"CODE_REVIEW_MAX_SOURCE_BYTES": "abc"},
        {"CODE_REVIEW_OLLAMA_TIMEOUT_SECONDS": "not-a-float"},
        {"CODE_REVIEW_ENABLED_AGENTS": "unknown_agent"},
        {"CODE_REVIEW_ENABLED_AGENTS": "   "},
        {"OLLAMA_HOST": "ftp://localhost:11434"},
        {"CODE_REVIEW_LLM_PROVIDER": "openai"},
        {"CODE_REVIEW_LOG_LEVEL": "VERBOSE"},
    ],
)
def test_settings_from_env_rejects_invalid_values(env: dict[str, str]) -> None:
    with pytest.raises(ConfigurationError):
        Settings.from_env(env)


def test_exception_hierarchy_and_formatting() -> None:
    static_err = StaticAnalysisError("ruff failed", tool_name="ruff")
    llm_err = LLMProviderError("connection refused", provider="ollama")
    agent_err = AgentExecutionError("crash", agent_name="security")

    assert isinstance(static_err, CodeReviewError)
    assert isinstance(llm_err, CodeReviewError)
    assert isinstance(agent_err, CodeReviewError)
    assert "tool_name='ruff'" in str(static_err)
    assert "provider='ollama'" in str(llm_err)
    assert "agent_name='security'" in str(agent_err)
    assert format_exception_detail(static_err).startswith("StaticAnalysisError:")


def test_configure_logging_text_and_no_duplicate_handlers() -> None:
    stream = io.StringIO()
    logger = configure_logging(level="INFO", log_format="text", stream=stream)
    configure_logging(level="INFO", log_format="text", stream=stream)

    assert logger.name == PACKAGE_LOGGER_NAME
    assert len(logger.handlers) == 1

    child = get_logger("tools.ruff")
    assert child.name == f"{PACKAGE_LOGGER_NAME}.tools.ruff"
    child.info("running ruff check")

    output = stream.getvalue()
    assert "INFO" in output
    assert "running ruff check" in output


def test_configure_logging_json_format() -> None:
    stream = io.StringIO()
    configure_logging(level="WARNING", log_format="json", stream=stream)
    logger = get_logger(f"{PACKAGE_LOGGER_NAME}.agents.debug")
    logger.warning("llm unavailable")

    record = json.loads(stream.getvalue().strip())
    assert record["level"] == "WARNING"
    assert record["logger"] == f"{PACKAGE_LOGGER_NAME}.agents.debug"
    assert record["message"] == "llm unavailable"
    assert "timestamp" in record


def test_configure_logging_rejects_invalid_level() -> None:
    with pytest.raises(ValueError, match="Unsupported log level"):
        configure_logging(level="INVALID_LEVEL")
    assert logging.getLogger(PACKAGE_LOGGER_NAME) is not None
