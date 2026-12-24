"""Tests for Phase 3 specialist review agents and evidence verification."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from code_review_agent.agents import (
    add_line_numbers,
    format_static_findings_for_prompt,
    run_debug_agent,
    run_performance_agent,
    run_quality_agent,
    run_security_agent,
    verify_llm_findings,
)
from code_review_agent.agents.prompts import build_user_prompt
from code_review_agent.config import Settings
from code_review_agent.exceptions import (
    LLMProviderError,
    LLMUnavailableError,
    StaticAnalysisError,
)
from code_review_agent.schemas import CodeInput, LLMReviewResponse, RawLLMFinding


class FakeLLMClient:
    """Simple test double implementing LLMClientProtocol."""

    def __init__(
        self,
        response: object,
        *,
        provider_name: str = "ollama",
        model_name: str = "qwen2.5-coder:7b",
        error: Exception | None = None,
    ) -> None:
        self._response = response
        self._provider_name = provider_name
        self._model_name = model_name
        self._error = error
        self.calls: list[tuple[str, str]] = []

    @property
    def provider_name(self) -> str:
        return self._provider_name

    @property
    def model_name(self) -> str:
        return self._model_name

    def invoke_structured(self, *, system_prompt: str, user_prompt: str) -> object:
        self.calls.append((system_prompt, user_prompt))
        if self._error is not None:
            raise self._error
        return self._response


# ---------------------------------------------------------------------------
# Helper & evidence verification tests
# ---------------------------------------------------------------------------


def test_prompt_helpers_include_line_numbers_and_static_context(
    sample_code_input: CodeInput, sample_static_finding
) -> None:
    numbered = add_line_numbers(sample_code_input.source_code)
    assert "1 | def add" in numbered
    assert "3 |     return a + b" in numbered

    formatted = format_static_findings_for_prompt([sample_static_finding])
    assert "[ruff:F401]" in formatted
    assert "None reported" in format_static_findings_for_prompt([])

    prompt = build_user_prompt(
        focus_label="Debug Analysis",
        code_input=sample_code_input,
        static_findings=[sample_static_finding],
        extra_metrics_text="- syntax_valid: True",
    )
    assert "Debug Analysis" in prompt
    assert "syntax_valid: True" in prompt
    assert "ruff:F401" in prompt


def test_verify_llm_findings_accepts_grounded_and_rejects_unverified() -> None:
    code = "def divide(a, b):\n    return a / b\n"
    raw_findings = [
        RawLLMFinding(
            severity="medium",
            title="Unchecked division by zero",
            description="b is not checked before division.",
            recommendation="Check b == 0 before dividing.",
            line_start=2,
            line_end=2,
            evidence_excerpt="return a / b",
            evidence_detail="Division executes with no zero guard.",
            confidence="high",
        ),
        # Fabricated excerpt
        RawLLMFinding(
            severity="high",
            title="Fake SQL injection",
            description="Claims SQL query exists.",
            recommendation="Use parameterized query.",
            line_start=2,
            line_end=2,
            evidence_excerpt="cursor.execute(query)",
            evidence_detail="Unsafe SQL execution.",
        ),
        # Wrong line number for real snippet
        RawLLMFinding(
            severity="low",
            title="Wrong line",
            description="Points to line 1 instead of line 2.",
            recommendation="Fix line number.",
            line_start=1,
            line_end=1,
            evidence_excerpt="return a / b",
            evidence_detail="Line mismatch.",
        ),
        # Out-of-bounds line range
        RawLLMFinding(
            severity="low",
            title="Out of range",
            description="Line 99 does not exist.",
            recommendation="Fix range.",
            line_start=99,
            line_end=99,
            evidence_excerpt="return a / b",
            evidence_detail="Line out of bounds.",
        ),
        # Missing line_start
        RawLLMFinding(
            severity="low",
            title="No line",
            description="Missing line number.",
            recommendation="Include line_start.",
            line_start=None,
            evidence_excerpt="return a / b",
            evidence_detail="No line provided.",
        ),
        # Missing excerpt
        RawLLMFinding(
            severity="low",
            title="No excerpt",
            description="Missing quoted evidence.",
            recommendation="Quote code.",
            line_start=2,
            line_end=2,
            evidence_excerpt="   ",
            evidence_detail="Blank excerpt.",
        ),
        # Missing detail
        RawLLMFinding(
            severity="low",
            title="No detail",
            description="Missing explanation.",
            recommendation="Explain evidence.",
            line_start=2,
            line_end=2,
            evidence_excerpt="return a / b",
            evidence_detail="   ",
        ),
    ]

    verified, rejected, notes = verify_llm_findings(
        raw_findings,
        source_code=code,
        category="debug",
        source="ollama",
        agent_name="debug",
    )
    assert len(verified) == 1
    assert rejected == 6
    assert len(notes) == 6
    assert verified[0].origin == "llm"
    assert verified[0].source == "ollama"
    assert verified[0].category == "debug"
    assert verified[0].evidence.excerpt == "return a / b"


def test_verify_llm_findings_rejects_static_source() -> None:
    with pytest.raises(ValueError, match="LLM finding source"):
        verify_llm_findings(
            [],
            source_code="x = 1\n",
            category="debug",
            source="ruff",
            agent_name="debug",
        )


# ---------------------------------------------------------------------------
# Specialist agent static-only & mocked LLM tests
# ---------------------------------------------------------------------------


def test_debug_agent_static_only_and_mocked_llm() -> None:
    code = (
        "def divide(a, b):\n"
        "    try:\n"
        "        return a / b\n"
        "    except:\n"
        "        pass\n"
    )
    code_input = CodeInput(filename="div.py", source_code=code)

    static_result = run_debug_agent(code_input, llm_client=None)
    assert static_result.agent_name == "debug"
    assert static_result.status == "static_only"
    assert static_result.llm_used is False
    assert static_result.llm_findings == []
    rule_ids = {f.evidence.rule_id for f in static_result.static_findings}
    assert "AST_BARE_EXCEPT" in rule_ids
    assert "AST_EMPTY_EXCEPT_PASS" in rule_ids

    llm = FakeLLMClient(
        LLMReviewResponse(
            summary="Identified unchecked division.",
            findings=[
                RawLLMFinding(
                    severity="medium",
                    title="Unchecked division by zero",
                    description="b may be zero.",
                    recommendation="Validate b != 0.",
                    line_start=3,
                    line_end=3,
                    evidence_excerpt="return a / b",
                    evidence_detail="Direct division without guarding b.",
                )
            ],
        )
    )
    full_result = run_debug_agent(code_input, llm_client=llm)
    assert full_result.status == "completed"
    assert full_result.llm_used is True
    assert full_result.llm_provider == "ollama"
    assert full_result.summary == "Identified unchecked division."
    assert len(full_result.static_findings) >= 2
    assert len(full_result.llm_findings) == 1
    assert all(f.origin == "static" for f in full_result.static_findings)
    assert all(f.origin == "llm" for f in full_result.llm_findings)


def test_security_agent_static_only_and_mocked_llm() -> None:
    code = (
        "import subprocess\n"
        "\n"
        "def run_cmd(cmd: str) -> None:\n"
        "    subprocess.run(cmd, shell=True, check=False)\n"
    )
    code_input = CodeInput(filename="runner.py", source_code=code)

    static_result = run_security_agent(code_input, llm_client=None)
    assert static_result.status == "static_only"
    assert any(f.evidence.rule_id == "B602" for f in static_result.static_findings)
    assert static_result.llm_findings == []

    # Verify JSON string response is accepted and verified
    json_payload = (
        '{"summary": "Command injection risk noted.", "findings": [{'
        '"severity": "high", '
        '"title": "Unsanitized shell command input", '
        '"description": "Parameter cmd flows directly into shell=True.", '
        '"recommendation": "Pass an argument list with shell=False.", '
        '"line_start": 4, "line_end": 4, '
        '"evidence_excerpt": "subprocess.run(cmd, shell=True, check=False)", '
        '"evidence_detail": "Direct cmd argument passed with shell=True.", '
        '"confidence": "high"}]}'
    )
    llm = FakeLLMClient(json_payload)
    result = run_security_agent(code_input, llm_client=llm)
    assert result.status == "completed"
    assert len(result.llm_findings) == 1
    assert result.llm_findings[0].category == "security"


def test_security_agent_records_bandit_syntax_error_note() -> None:
    code_input = CodeInput(filename="broken.py", source_code="def broken(:\n    pass\n")
    result = run_security_agent(code_input, llm_client=None)
    assert result.status == "static_only"
    assert result.static_findings == []
    assert any("Bandit tool note:" in note for note in result.notes)


def test_quality_agent_static_only_and_mocked_llm() -> None:
    code = "import os\n\ndef f(x):\n    return x + 1\n"
    code_input = CodeInput(filename="qual.py", source_code=code)

    static_result = run_quality_agent(code_input, llm_client=None)
    assert static_result.status == "static_only"
    assert any(f.evidence.rule_id == "F401" for f in static_result.static_findings)

    # Verify dict response works cleanly
    llm = FakeLLMClient(
        {
            "summary": "Naming can be improved.",
            "findings": [
                {
                    "severity": "low",
                    "title": "Non-descriptive function name",
                    "description": "Function name `f` does not explain intent.",
                    "recommendation": "Rename to a descriptive verb phrase.",
                    "line_start": 3,
                    "line_end": 3,
                    "evidence_excerpt": "def f(x):",
                    "evidence_detail": "Single-letter function name obscures purpose.",
                    "confidence": "medium",
                }
            ],
        }
    )
    result = run_quality_agent(code_input, llm_client=llm)
    assert result.status == "completed"
    assert len(result.llm_findings) == 1
    assert result.llm_findings[0].category == "quality"


def test_performance_agent_static_only_and_mocked_llm() -> None:
    code = (
        "def find_dupes(items):\n"
        "    dupes = []\n"
        "    for i in items:\n"
        "        for j in items:\n"
        "            if i == j:\n"
        "                dupes.append(i)\n"
        "    return dupes\n"
    )
    code_input = CodeInput(filename="perf.py", source_code=code)

    static_result = run_performance_agent(code_input, llm_client=None)
    assert static_result.status == "static_only"
    assert any(f.evidence.rule_id == "AST_NESTED_LOOP" for f in static_result.static_findings)

    llm = FakeLLMClient(
        LLMReviewResponse(
            summary="Quadratic duplicate search detected.",
            findings=[
                RawLLMFinding(
                    severity="medium",
                    title="Quadratic nested scan",
                    description="Loops iterate over items twice.",
                    recommendation="Track seen items in a set.",
                    line_start=3,
                    line_end=4,
                    evidence_excerpt="for i in items:\n        for j in items:",
                    evidence_detail="Two nested loops over the same collection.",
                    confidence="high",
                )
            ],
        )
    )
    result = run_performance_agent(code_input, llm_client=llm)
    assert result.status == "completed"
    assert len(result.llm_findings) == 1
    assert result.llm_findings[0].category == "performance"


# ---------------------------------------------------------------------------
# Unavailable provider, malformed responses, and failure isolation tests
# ---------------------------------------------------------------------------


def test_agent_falls_back_to_static_only_when_llm_unavailable() -> None:
    code_input = CodeInput(filename="mod.py", source_code="import os\nx = 1\n")
    llm = FakeLLMClient(None, error=LLMUnavailableError("Ollama not running", provider="ollama"))

    result = run_quality_agent(code_input, llm_client=llm)
    assert result.status == "static_only"
    assert result.llm_used is False
    assert result.llm_findings == []
    assert any(f.evidence.rule_id == "F401" for f in result.static_findings)
    assert result.error is not None and "Ollama not running" in result.error
    assert any("fell back to static-only" in note for note in result.notes)


def test_agent_respects_enable_llm_false(sample_code_input: CodeInput) -> None:
    llm = FakeLLMClient(LLMReviewResponse(summary="should not be called"))
    settings = Settings(enable_llm=False)

    result = run_debug_agent(sample_code_input, settings=settings, llm_client=llm)
    assert result.status == "static_only"
    assert result.llm_used is False
    assert llm.calls == []


def test_agent_marks_failed_when_fallback_disabled(sample_code_input: CodeInput) -> None:
    llm = FakeLLMClient(None, error=LLMProviderError("timeout", provider="ollama"))
    settings = Settings(static_only_fallback=False)

    result = run_quality_agent(sample_code_input, settings=settings, llm_client=llm)
    assert result.status == "failed"
    assert result.error is not None and "timeout" in result.error


@pytest.mark.parametrize(
    "bad_response",
    [
        "{not valid json",
        12345,
        ["not", "an", "object"],
        {"summary": "bad", "findings": [{"severity": "EXTREME"}]},
    ],
)
def test_agent_handles_malformed_llm_responses(
    sample_code_input: CodeInput, bad_response: object
) -> None:
    llm = FakeLLMClient(bad_response)
    result = run_debug_agent(sample_code_input, llm_client=llm)
    assert result.status == "static_only"
    assert result.llm_used is False
    assert result.llm_findings == []
    assert result.error is not None


def test_agent_rejects_unsupported_llm_provider(sample_code_input: CodeInput) -> None:
    llm = FakeLLMClient(LLMReviewResponse(summary="hi"), provider_name="unknown_llm")
    result = run_debug_agent(sample_code_input, llm_client=llm)
    assert result.status == "static_only"
    assert result.llm_used is False
    assert "Unsupported LLM provider source" in (result.error or "")


def test_static_tool_failure_is_isolated_within_and_across_agents() -> None:
    code = "def broken(:\n    pass\n"
    code_input = CodeInput(filename="broken.py", source_code=code)

    # Even if Ruff crashes inside debug_agent, AST debug finding still survives.
    with patch(
        "code_review_agent.agents.debug_agent.run_ruff",
        side_effect=StaticAnalysisError("ruff crashed", tool_name="ruff"),
    ):
        debug_result = run_debug_agent(code_input, llm_client=None)
    assert debug_result.status == "static_only"
    assert any(f.evidence.rule_id == "AST_SYNTAX_ERROR" for f in debug_result.static_findings)
    assert any("Ruff check failed" in note for note in debug_result.notes)

    # Even if Bandit crashes in security_agent, sibling agents still complete.
    with patch(
        "code_review_agent.agents.security_agent.run_bandit",
        side_effect=StaticAnalysisError("bandit crashed", tool_name="bandit"),
    ):
        security_result = run_security_agent(code_input, llm_client=None)
    assert security_result.status == "failed"
    assert "bandit crashed" in (security_result.error or "")

    quality_result = run_quality_agent(code_input, llm_client=None)
    perf_result = run_performance_agent(code_input, llm_client=None)
    assert quality_result.status == "static_only"
    assert perf_result.status == "static_only"


def test_agents_never_execute_submitted_code(tmp_path: Path) -> None:
    marker = tmp_path / "pwned.txt"
    payload = f"from pathlib import Path\nPath({str(marker)!r}).write_text('oops')\n"
    code_input = CodeInput(filename="untrusted.py", source_code=payload)

    run_debug_agent(code_input, llm_client=None)
    run_security_agent(code_input, llm_client=None)
    run_quality_agent(code_input, llm_client=None)
    run_performance_agent(code_input, llm_client=None)

    assert not marker.exists()
