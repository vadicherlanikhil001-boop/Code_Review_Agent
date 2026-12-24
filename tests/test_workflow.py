"""Tests for Phase 5 sequential LangGraph workflow orchestration."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from code_review_agent.config import Settings
from code_review_agent.exceptions import StaticAnalysisError
from code_review_agent.graph import (
    AGENT_EXECUTION_ORDER,
    build_review_workflow,
    run_review_workflow,
)
from code_review_agent.llm.base import ProviderHealth
from code_review_agent.schemas import CodeInput, LLMReviewResponse, RawLLMFinding


class SequenceMockLLM:
    """Mock LLM implementing optional health check and recording invocation order."""

    def __init__(
        self,
        *,
        available: bool = True,
        provider_name: str = "ollama",
        model_name: str = "qwen2.5-coder:7b",
        findings_by_focus: dict[str, list[RawLLMFinding]] | None = None,
    ) -> None:
        self._available = available
        self._provider_name = provider_name
        self._model_name = model_name
        self._findings_by_focus = findings_by_focus or {}
        self.call_order: list[str] = []
        self.health_checks = 0

    @property
    def provider_name(self) -> str:
        return self._provider_name

    @property
    def model_name(self) -> str:
        return self._model_name

    def check_availability(self) -> ProviderHealth:
        self.health_checks += 1
        return ProviderHealth(
            available=self._available,
            provider=self._provider_name,
            model=self._model_name,
            model_available=self._available,
            detail="available" if self._available else "Ollama offline",
        )

    def invoke_structured(self, *, system_prompt: str, user_prompt: str) -> LLMReviewResponse:
        del user_prompt
        lower = system_prompt.lower()
        for key in ("debug", "security", "quality", "performance"):
            if key in lower:
                self.call_order.append(key)
                return LLMReviewResponse(
                    summary=f"{key} review done",
                    findings=self._findings_by_focus.get(key, []),
                )
        self.call_order.append("unknown")
        return LLMReviewResponse(summary="review done", findings=[])


def test_sequential_execution_order_and_shared_tools_run_once() -> None:
    code = (
        "import os\n"
        "import subprocess\n"
        "def run(items):\n"
        "    for a in items:\n"
        "        for b in items:\n"
        "            if a == b:\n"
        "                subprocess.run(str(a), shell=True, check=False)\n"
    )
    code_input = CodeInput(filename="combo.py", source_code=code)
    llm = SequenceMockLLM(
        findings_by_focus={
            "debug": [
                RawLLMFinding(
                    severity="low",
                    title="Missing return handling",
                    description="Subprocess result is ignored.",
                    recommendation="Capture or check the return value.",
                    line_start=7,
                    line_end=7,
                    evidence_excerpt="subprocess.run(str(a), shell=True, check=False)",
                    evidence_detail="Return code is discarded with check=False.",
                )
            ]
        }
    )

    with (
        patch("code_review_agent.graph.workflow.analyze_ast", wraps=__import__(
            "code_review_agent.tools.ast_tool", fromlist=["analyze_ast"]
        ).analyze_ast) as mock_ast,
        patch("code_review_agent.graph.workflow.run_ruff", wraps=__import__(
            "code_review_agent.tools.ruff_tool", fromlist=["run_ruff"]
        ).run_ruff) as mock_ruff,
        patch("code_review_agent.graph.workflow.run_bandit", wraps=__import__(
            "code_review_agent.tools.bandit_tool", fromlist=["run_bandit"]
        ).run_bandit) as mock_bandit,
    ):
        state = run_review_workflow(code_input, llm_client=llm)

    # Exact sequential order verified
    assert tuple(state["execution_order"]) == AGENT_EXECUTION_ORDER
    assert llm.call_order == ["debug", "security", "quality", "performance"]
    assert llm.health_checks == 1

    # Shared tools invoked only once
    assert mock_ast.call_count == 1
    assert mock_ruff.call_count == 1
    assert mock_bandit.call_count == 1

    # Strict static/LLM separation and objective metrics preserved
    report = state["report"]
    assert report.execution_mode == "sequential"
    assert report.static_only is False
    assert report.metrics.syntax_valid is True
    assert report.metrics.static_finding_count == len(state["static_findings"])
    assert report.metrics.llm_finding_count == len(state["llm_findings"]) == 1
    assert report.metrics.total_finding_count == (
        report.metrics.static_finding_count + report.metrics.llm_finding_count
    )
    assert all(f.origin == "static" for f in report.static_findings)
    assert all(f.origin == "llm" for f in report.llm_findings)
    assert state["total_duration_ms"] >= 0.0
    assert all(res.duration_ms >= 0.0 for res in report.agent_results)


def test_disabled_agents_are_skipped_without_running_unused_tools() -> None:
    code_input = CodeInput(filename="only_sec.py", source_code="import subprocess\nx = 1\n")
    settings = Settings(enabled_agents=("security",))
    llm = SequenceMockLLM()

    with (
        patch("code_review_agent.graph.workflow.analyze_ast") as mock_ast,
        patch("code_review_agent.graph.workflow.run_ruff") as mock_ruff,
    ):
        state = run_review_workflow(code_input, settings=settings, llm_client=llm)

    mock_ast.assert_not_called()
    mock_ruff.assert_not_called()
    assert llm.call_order == ["security"]
    assert state["execution_order"] == ["debug", "security", "quality", "performance"]
    statuses = state["report"].metrics.agent_statuses
    assert statuses == {
        "debug": "skipped",
        "security": "completed",
        "quality": "skipped",
        "performance": "skipped",
    }
    assert state["report"].metrics.syntax_valid is None


def test_static_only_fallback_when_llm_unavailable() -> None:
    code_input = CodeInput(filename="unused.py", source_code="import os\nx = 1\n")
    llm = SequenceMockLLM(available=False)

    state = run_review_workflow(code_input, llm_client=llm)
    report = state["report"]

    assert llm.health_checks == 1
    assert llm.call_order == []
    assert report.static_only is True
    assert report.llm_findings == []
    assert any(f.evidence.rule_id == "F401" for f in report.static_findings)
    assert all(status == "static_only" for status in report.metrics.agent_statuses.values())
    assert any("Ollama offline" in note for note in report.limitations)


def test_static_only_when_enable_llm_false_does_not_call_factory() -> None:
    code_input = CodeInput(filename="clean.py", source_code="x = 1\n")
    settings = Settings(enable_llm=False)

    with patch("code_review_agent.graph.workflow.create_llm") as mock_factory:
        state = run_review_workflow(code_input, settings=settings)

    mock_factory.assert_not_called()
    assert state["report"].static_only is True
    assert state["llm_available"] is False


def test_agent_exception_is_isolated_and_subsequent_agents_still_run() -> None:
    code_input = CodeInput(filename="sample.py", source_code="import os\nx = 1\n")
    llm = SequenceMockLLM()

    with patch(
        "code_review_agent.graph.workflow.run_security_agent",
        side_effect=RuntimeError("security node exploded"),
    ):
        state = run_review_workflow(code_input, llm_client=llm)

    report = state["report"]
    statuses = report.metrics.agent_statuses
    assert statuses["debug"] == "completed"
    assert statuses["security"] == "failed"
    assert statuses["quality"] == "completed"
    assert statuses["performance"] == "completed"
    assert any("security node exploded" in lim for lim in report.limitations)
    assert any(f.evidence.rule_id == "F401" for f in report.static_findings)


def test_shared_ruff_failure_runs_once_and_preserves_ast_and_bandit() -> None:
    code = "def bad(:\n    pass\n"
    code_input = CodeInput(filename="bad.py", source_code=code)
    settings = Settings(enable_llm=False)

    with patch(
        "code_review_agent.graph.workflow.run_ruff",
        side_effect=StaticAnalysisError("ruff unavailable", tool_name="ruff"),
    ) as mock_ruff:
        state = run_review_workflow(code_input, settings=settings)

    assert mock_ruff.call_count == 1
    report = state["report"]
    assert any(f.evidence.rule_id == "AST_SYNTAX_ERROR" for f in report.static_findings)
    assert any("Ruff analysis failed" in lim for lim in report.limitations)
    debug_res = next(r for r in report.agent_results if r.agent_name == "debug")
    assert any("Shared ruff analysis failed" in n for n in debug_res.notes)


def test_shared_bandit_failure_marks_security_failed_only() -> None:
    code_input = CodeInput(filename="ok.py", source_code="import os\nx = 1\n")
    settings = Settings(enable_llm=False)

    with patch(
        "code_review_agent.graph.workflow.run_bandit",
        side_effect=StaticAnalysisError("bandit boom", tool_name="bandit"),
    ) as mock_bandit:
        state = run_review_workflow(code_input, settings=settings)

    assert mock_bandit.call_count == 1
    statuses = state["report"].metrics.agent_statuses
    assert statuses["security"] == "failed"
    assert statuses["debug"] == "static_only"
    assert statuses["quality"] == "static_only"
    assert statuses["performance"] == "static_only"


def test_build_review_workflow_compiles_and_never_executes_code(tmp_path: Path) -> None:
    marker = tmp_path / "executed.txt"
    payload = f"from pathlib import Path\nPath({str(marker)!r}).write_text('pwned')\n"
    code_input = CodeInput(filename="untrusted.py", source_code=payload)

    compiled = build_review_workflow(settings=Settings(enable_llm=False))
    state = compiled.invoke({"code_input": code_input})
    assert state["report"].metrics.syntax_valid is True
    assert not marker.exists()
