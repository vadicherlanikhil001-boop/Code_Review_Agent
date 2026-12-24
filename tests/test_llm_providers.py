"""Tests for Phase 4 LLM provider integration (all external calls mocked)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import pytest
import requests

from code_review_agent.agents import LLMClientProtocol, run_debug_agent
from code_review_agent.config import Settings
from code_review_agent.exceptions import (
    ConfigurationError,
    LLMProviderError,
    LLMUnavailableError,
)
from code_review_agent.llm import (
    AnthropicProvider,
    OllamaProvider,
    create_llm,
    extract_llm_review_response,
)
from code_review_agent.schemas import CodeInput, LLMReviewResponse, RawLLMFinding


def _make_mock_chat_model(return_value: object = None, error: Exception | None = None) -> MagicMock:
    runnable = MagicMock()
    if error is not None:
        runnable.invoke.side_effect = error
    else:
        runnable.invoke.return_value = return_value

    chat_model = MagicMock()
    chat_model.with_structured_output.return_value = runnable
    return chat_model


# ---------------------------------------------------------------------------
# Factory tests
# ---------------------------------------------------------------------------


def test_create_llm_selects_ollama_with_settings() -> None:
    settings = Settings(
        llm_provider="ollama",
        ollama_base_url="http://127.0.0.1:11434",
        ollama_model="codellama:7b",
        ollama_timeout_seconds=42.0,
        temperature=0.1,
    )
    provider = create_llm(settings)
    assert isinstance(provider, OllamaProvider)
    assert isinstance(provider, LLMClientProtocol)
    assert provider.provider_name == "ollama"
    assert provider.model_name == "codellama:7b"
    assert provider.base_url == "http://127.0.0.1:11434"
    assert provider.timeout_seconds == 42.0


def test_create_llm_selects_anthropic_placeholder_without_key() -> None:
    settings = Settings(llm_provider="anthropic", anthropic_api_key=None)
    provider = create_llm(settings)
    assert isinstance(provider, AnthropicProvider)
    assert isinstance(provider, LLMClientProtocol)
    assert provider.provider_name == "anthropic"


def test_create_llm_rejects_unsupported_provider() -> None:
    fake_settings = Settings().model_copy(update={"llm_provider": "unsupported"})
    with pytest.raises(ConfigurationError, match="Unsupported LLM provider"):
        create_llm(fake_settings)


# ---------------------------------------------------------------------------
# Ollama configuration & lazy ChatOllama construction tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"base_url": "ftp://localhost:11434"},
        {"model": "   "},
        {"timeout_seconds": 0},
    ],
)
def test_ollama_provider_validates_configuration(kwargs: dict[str, object]) -> None:
    with pytest.raises(ConfigurationError):
        OllamaProvider(**kwargs)  # type: ignore[arg-type]


def test_ollama_provider_builds_chat_ollama_lazily() -> None:
    mock_chat = _make_mock_chat_model(LLMReviewResponse(summary="ok"))
    with patch("code_review_agent.llm.ollama_provider.ChatOllama", return_value=mock_chat) as cls:
        provider = OllamaProvider(
            base_url="http://localhost:11434/",
            model="qwen2.5-coder:7b",
            timeout_seconds=33.0,
            temperature=0.0,
        )
        cls.assert_not_called()
        result = provider.invoke_structured(system_prompt="sys", user_prompt="usr")
        assert result.summary == "ok"
        cls.assert_called_once_with(
            model="qwen2.5-coder:7b",
            base_url="http://localhost:11434",
            temperature=0.0,
            validate_model_on_init=False,
            client_kwargs={"timeout": 33.0},
        )


# ---------------------------------------------------------------------------
# Ollama availability check tests
# ---------------------------------------------------------------------------


def _mock_http_response(status_code: int, payload: object = None, *, json_error: bool = False):
    resp = MagicMock()
    resp.status_code = status_code
    if json_error:
        resp.json.side_effect = ValueError("invalid json")
    else:
        resp.json.return_value = payload
    return resp


def test_ollama_check_availability_exact_and_latest_match() -> None:
    provider = OllamaProvider(model="qwen2.5-coder:7b")
    with patch(
        "code_review_agent.llm.ollama_provider.requests.get",
        return_value=_mock_http_response(200, {"models": [{"name": "qwen2.5-coder:7b"}]}),
    ):
        health = provider.check_availability()
        assert provider.is_available() is True
    assert health.available is True
    assert health.model_available is True

    untagged = OllamaProvider(model="llama3.2")
    with patch(
        "code_review_agent.llm.ollama_provider.requests.get",
        return_value=_mock_http_response(200, {"models": [{"name": "llama3.2:latest"}]}),
    ):
        health = untagged.check_availability()
    assert health.available is True
    assert health.model_available is True


def test_ollama_check_availability_model_missing() -> None:
    provider = OllamaProvider(model="qwen2.5-coder:7b")
    with patch(
        "code_review_agent.llm.ollama_provider.requests.get",
        return_value=_mock_http_response(200, {"models": [{"name": "mistral:latest"}]}),
    ):
        health = provider.check_availability()
    assert health.available is False
    assert health.model_available is False
    assert "not installed" in health.detail
    assert health.available_models == ["mistral:latest"]


@pytest.mark.parametrize(
    "side_effect",
    [
        requests.ConnectionError("connection refused"),
        requests.Timeout("timed out"),
    ],
)
def test_ollama_check_availability_unreachable_or_timeout(side_effect: Exception) -> None:
    provider = OllamaProvider()
    with patch("code_review_agent.llm.ollama_provider.requests.get", side_effect=side_effect):
        health = provider.check_availability()
    assert health.available is False
    assert health.model_available is False


@pytest.mark.parametrize(
    "response",
    [
        _mock_http_response(503, {}),
        _mock_http_response(200, json_error=True),
        _mock_http_response(200, {"unexpected": []}),
    ],
)
def test_ollama_check_availability_handles_bad_http_responses(response: MagicMock) -> None:
    provider = OllamaProvider()
    with patch("code_review_agent.llm.ollama_provider.requests.get", return_value=response):
        health = provider.check_availability()
    assert health.available is False


# ---------------------------------------------------------------------------
# Ollama structured invocation & error handling tests
# ---------------------------------------------------------------------------


def test_ollama_invoke_structured_accepts_model_dict_and_fenced_json() -> None:
    model_resp = LLMReviewResponse(summary="model ok", findings=[])
    provider = OllamaProvider(chat_model=_make_mock_chat_model(model_resp))
    assert provider.invoke_structured(system_prompt="s", user_prompt="u").summary == "model ok"

    dict_provider = OllamaProvider(
        chat_model=_make_mock_chat_model({"summary": "dict ok", "findings": []})
    )
    assert dict_provider.invoke_structured(system_prompt="s", user_prompt="u").summary == "dict ok"

    fenced = '```json\n{"summary": "fenced ok", "findings": []}\n```'
    assert extract_llm_review_response(fenced, provider="ollama").summary == "fenced ok"


@pytest.mark.parametrize(
    "bad_output",
    [
        None,
        "{invalid json",
        123,
        {"summary": "bad", "findings": [{"severity": "CRITICAL_PLUS"}]},
    ],
)
def test_ollama_invoke_structured_rejects_malformed_output(bad_output: object) -> None:
    provider = OllamaProvider(chat_model=_make_mock_chat_model(bad_output))
    with pytest.raises(LLMProviderError):
        provider.invoke_structured(system_prompt="s", user_prompt="u")


@pytest.mark.parametrize(
    ("error", "expected_exc"),
    [
        (ConnectionError("refused"), LLMUnavailableError),
        (httpx.ConnectError("refused"), LLMUnavailableError),
        (TimeoutError("timed out"), LLMUnavailableError),
        (httpx.ReadTimeout("timed out"), LLMUnavailableError),
        (requests.Timeout("timed out"), LLMUnavailableError),
        (RuntimeError("internal error"), LLMProviderError),
    ],
)
def test_ollama_invoke_structured_maps_errors(
    error: Exception, expected_exc: type[Exception]
) -> None:
    provider = OllamaProvider(chat_model=_make_mock_chat_model(error=error))
    with pytest.raises(expected_exc):
        provider.invoke_structured(system_prompt="s", user_prompt="u")


# ---------------------------------------------------------------------------
# Anthropic placeholder & specialist-agent compatibility tests
# ---------------------------------------------------------------------------


def test_anthropic_placeholder_is_explicitly_unimplemented() -> None:
    provider = AnthropicProvider()
    assert provider.provider_name == "anthropic"
    assert isinstance(provider, LLMClientProtocol)

    health = provider.check_availability()
    assert health.available is False
    assert "not implemented" in health.detail.lower()

    with pytest.raises(NotImplementedError, match="not implemented"):
        provider.invoke_structured(system_prompt="s", user_prompt="u")


def test_ollama_provider_integrates_with_debug_agent() -> None:
    code_input = CodeInput(
        filename="calc.py",
        source_code="def divide(a, b):\n    return a / b\n",
    )
    mocked_response = LLMReviewResponse(
        summary="Division lacks zero guard.",
        findings=[
            RawLLMFinding(
                severity="medium",
                title="Unchecked division by zero",
                description="Parameter b could be zero.",
                recommendation="Guard against b == 0.",
                line_start=2,
                line_end=2,
                evidence_excerpt="return a / b",
                evidence_detail="Unchecked division by b.",
                confidence="high",
            )
        ],
    )
    provider = OllamaProvider(chat_model=_make_mock_chat_model(mocked_response))
    completed = run_debug_agent(code_input, llm_client=provider)
    assert completed.status == "completed"
    assert completed.llm_used is True
    assert completed.llm_provider == "ollama"
    assert len(completed.llm_findings) == 1

    failing_provider = OllamaProvider(
        chat_model=_make_mock_chat_model(error=httpx.ConnectError("down"))
    )
    fallback = run_debug_agent(code_input, llm_client=failing_provider)
    assert fallback.status == "static_only"
    assert fallback.llm_used is False
    assert "Could not connect to Ollama" in (fallback.error or "")

    # Confirm SimpleNamespace won't satisfy LLMClientProtocol without invoke_structured
    assert not isinstance(SimpleNamespace(provider_name="ollama"), LLMClientProtocol)
