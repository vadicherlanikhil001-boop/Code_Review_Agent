"""End-to-end evaluation and pipeline integration tests (Phase 8).

Separates deterministic static-analysis ground-truth evaluation from mocked
LLM verification-pipeline checks. No live Ollama server or API key is used,
and no fabricated LLM accuracy/precision/recall/F1 scores are claimed.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import pytest
from streamlit.testing.v1 import AppTest

from code_review_agent.config import Settings
from code_review_agent.exceptions import InputValidationError, StaticAnalysisError
from code_review_agent.graph import AGENT_EXECUTION_ORDER, run_review_workflow
from code_review_agent.llm.base import ProviderHealth
from code_review_agent.reporting import (
    aggregate_report,
    format_json_report,
    format_markdown_report,
)
from code_review_agent.schemas import CodeInput, LLMReviewResponse, RawLLMFinding
from code_review_agent.tools.safe_file import validate_python_source


@dataclass(frozen=True)
class EvalCase:
    """Curated Python evaluation sample with deterministic rule expectations."""

    case_id: str
    filename: str
    source_code: str
    expected_syntax_valid: bool
    expected_rules: frozenset[tuple[str, int]]  # (rule_id, line_start)


EVAL_CASES: tuple[EvalCase, ...] = (
    EvalCase(
        case_id="clean_module",
        filename="clean_module.py",
        source_code=(
            "def add(a: int, b: int) -> int:\n"
            '    """Return the sum of two integers."""\n'
            "    return a + b\n"
        ),
        expected_syntax_valid=True,
        expected_rules=frozenset(),
    ),
    EvalCase(
        case_id="syntax_error",
        filename="syntax_error.py",
        source_code="def broken(:\n    return 1\n",
        expected_syntax_valid=False,
        expected_rules=frozenset({("AST_SYNTAX_ERROR", 1)}),
    ),
    EvalCase(
        case_id="debug_bare_except",
        filename="debug_bare_except.py",
        source_code=(
            "def parse(value: str) -> int:\n"
            "    try:\n"
            "        return int(value)\n"
            "    except:\n"
            "        pass\n"
            "    return 0\n"
        ),
        expected_syntax_valid=True,
        expected_rules=frozenset({("AST_BARE_EXCEPT", 4), ("AST_EMPTY_EXCEPT_PASS", 4)}),
    ),
    EvalCase(
        case_id="security_shell_injection",
        filename="security_shell_injection.py",
        source_code=(
            "import subprocess\n"
            "\n"
            "def run_cmd(cmd: str) -> None:\n"
            "    subprocess.run(cmd, shell=True, check=False)\n"
        ),
        expected_syntax_valid=True,
        expected_rules=frozenset({("B602", 4)}),
    ),
    EvalCase(
        case_id="quality_unused_import",
        filename="quality_unused_import.py",
        source_code="import os\n\nx = 1\nprint(x)\n",
        expected_syntax_valid=True,
        expected_rules=frozenset({("F401", 1)}),
    ),
    EvalCase(
        case_id="performance_nested_loop",
        filename="performance_nested_loop.py",
        source_code=(
            "def has_duplicate(items: list[int]) -> bool:\n"
            "    for i in items:\n"
            "        for j in items:\n"
            "            if i == j:\n"
            "                return True\n"
            "    return False\n"
        ),
        expected_syntax_valid=True,
        expected_rules=frozenset({("AST_NESTED_LOOP", 3)}),
    ),
)


class MockEvalLLMClient:
    """Deterministic test double returning controlled grounded and fabricated claims."""

    def __init__(self, *, available: bool = True) -> None:
        self._available = available
        self.calls: list[str] = []

    @property
    def provider_name(self) -> str:
        return "ollama"

    @property
    def model_name(self) -> str:
        return "mock-coder:eval"

    def check_availability(self) -> ProviderHealth:
        return ProviderHealth(
            available=self._available,
            provider=self.provider_name,
            model=self.model_name,
            model_available=self._available,
            detail="mock available" if self._available else "mock offline",
        )

    def invoke_structured(self, *, system_prompt: str, user_prompt: str) -> LLMReviewResponse:
        del user_prompt
        lower = system_prompt.lower()
        if "debug analysis specialist" in lower:
            self.calls.append("debug")
            return LLMReviewResponse(
                summary="One grounded bug risk; one unverified claim included for filter check.",
                findings=[
                    RawLLMFinding(
                        severity="medium",
                        title="Swallowed exception hides conversion failures",
                        description="Exceptions during parsing are silently discarded.",
                        recommendation="Catch ValueError explicitly and log or handle it.",
                        line_start=4,
                        line_end=5,
                        evidence_excerpt="except:\n        pass",
                        evidence_detail="Handler ignores all exceptions without logging.",
                        confidence="high",
                    ),
                    # Intentionally fabricated claim — must be rejected by verify_llm_findings
                    RawLLMFinding(
                        severity="critical",
                        title="Fabricated SQL injection",
                        description="Claims an SQL statement exists.",
                        recommendation="Use parameterized SQL.",
                        line_start=2,
                        line_end=2,
                        evidence_excerpt="cursor.execute('SELECT * FROM users')",
                        evidence_detail="Fabricated snippet not present in source.",
                        confidence="high",
                    ),
                ],
            )
        for name in ("security", "quality", "performance"):
            if f"{name}" in lower:
                self.calls.append(name)
                return LLMReviewResponse(summary=f"{name} checked.", findings=[])
        return LLMReviewResponse(summary="checked", findings=[])


# ---------------------------------------------------------------------------
# 1. Input validation & safety evaluation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("filename", "source", "max_bytes"),
    [
        ("empty.py", "", 1024),
        ("blank.py", "  \n\t ", 1024),
        ("script.js", "console.log('hi')", 1024),
        ("big.py", "x = 1\n" * 100, 64),
    ],
)
def test_eval_input_validation_rejects_invalid_submissions(
    filename: str, source: str, max_bytes: int
) -> None:
    with pytest.raises(InputValidationError):
        validate_python_source(source, filename=filename, max_bytes=max_bytes)


def test_eval_pipeline_never_executes_submitted_code(tmp_path: Path) -> None:
    marker = tmp_path / "executed_marker.txt"
    payload = f"from pathlib import Path\nPath({str(marker)!r}).write_text('pwned')\n"
    code_input = CodeInput(filename="untrusted_eval.py", source_code=payload)

    state = run_review_workflow(code_input, settings=Settings(enable_llm=False))
    report = aggregate_report(state)

    assert report.metrics.syntax_valid is True
    assert not marker.exists()


# ---------------------------------------------------------------------------
# 2. Deterministic static-analysis benchmark (ground-truth rule recall)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", EVAL_CASES, ids=lambda c: c.case_id)
def test_eval_deterministic_static_ground_truth(case: EvalCase) -> None:
    code_input = CodeInput(filename=case.filename, source_code=case.source_code)
    state = run_review_workflow(code_input, settings=Settings(enable_llm=False))
    report = aggregate_report(state)

    # Strict static-only fallback guarantees
    assert report.static_only is True
    assert report.llm_findings == []
    assert report.metrics.syntax_valid is case.expected_syntax_valid
    assert tuple(state["execution_order"]) == AGENT_EXECUTION_ORDER

    observed_rules = {
        (f.evidence.rule_id or "", f.line_start or 0) for f in report.static_findings
    }
    expected = set(case.expected_rules)

    # Compute exact deterministic counts against curated rule expectations.
    tp = len(expected & observed_rules)
    fn = len(expected - observed_rules)
    assert fn == 0, f"{case.case_id}: missed expected rule(s) {expected - observed_rules}"
    assert tp == len(expected)

    if case.case_id == "clean_module":
        assert report.static_findings == []
    if case.case_id == "syntax_error":
        security_res = next(r for r in report.agent_results if r.agent_name == "security")
        assert any("Bandit tool note:" in note for note in security_res.notes)


# ---------------------------------------------------------------------------
# 3. Full pipeline evaluation: static + mocked LLM separation & verification
# ---------------------------------------------------------------------------


def test_eval_combined_pipeline_separation_rejection_and_reporting() -> None:
    code = (
        "import os\n"
        "import subprocess\n"
        "def run_all(items):\n"
        "    except_val = 0\n"
        "    try:\n"
        "        for a in items:\n"
        "            for b in items:\n"
        "                if a == b:\n"
        "                    subprocess.run(str(a), shell=True, check=False)\n"
        "    except:\n"
        "        pass\n"
        "    return except_val\n"
    )
    # Use debug_bare_except lines matching MockEvalLLMClient's grounded excerpt (lines 4..5)
    llm_code = (
        "def parse(value: str) -> int:\n"
        "    try:\n"
        "        return int(value)\n"
        "    except:\n"
        "        pass\n"
        "    return 0\n"
    )
    client = MockEvalLLMClient(available=True)
    state = run_review_workflow(
        CodeInput(filename="eval_combined.py", source_code=llm_code),
        llm_client=client,
    )
    report = aggregate_report(state)

    assert client.calls == ["debug", "security", "quality", "performance"]
    assert report.static_only is False
    assert all(f.origin == "static" for f in report.static_findings)
    assert all(f.origin == "llm" for f in report.llm_findings)
    # Grounded claim retained; fabricated SQL injection rejected!
    assert len(report.llm_findings) == 1
    assert report.llm_findings[0].title == "Swallowed exception hides conversion failures"
    assert report.metrics.rejected_llm_findings_count == 1
    assert any("rejected 1 unverified LLM finding" in lim for lim in report.limitations)

    # Confirm severity ordering on static findings
    mixed_state = run_review_workflow(
        CodeInput(filename="mixed.py", source_code=code),
        settings=Settings(enable_llm=False),
    )
    mixed_report = aggregate_report(mixed_state)
    severities = [f.severity for f in mixed_report.static_findings]
    rank = {"critical": 0, "high": 1, "medium": 2, "low": 3, "info": 4}
    assert [rank[s] for s in severities] == sorted(rank[s] for s in severities)
    observed_ids = {f.evidence.rule_id for f in mixed_report.static_findings}
    assert {"F401", "B602", "AST_NESTED_LOOP", "AST_BARE_EXCEPT", "AST_EMPTY_EXCEPT_PASS"} <= (
        observed_ids
    )

    # Markdown and JSON report generation + strict round-trip serialization
    md = format_markdown_report(state)
    assert "## 1. Review Summary" in md
    assert "## 2. Objective Review Metrics" in md
    assert "## 4. Static-Analysis Findings" in md
    assert "## 5. LLM Review Findings" in md
    assert "No arbitrary overall quality score" in md
    assert "Swallowed exception hides conversion failures" in md
    assert "Fabricated SQL injection" not in md

    parsed = json.loads(format_json_report(state))
    assert parsed["summary"]["static_only"] is False
    assert parsed["summary"]["total_finding_count"] == (
        len(parsed["static_findings"]) + len(parsed["llm_findings"])
    )
    assert "score" not in parsed["metrics"]


# ---------------------------------------------------------------------------
# 4. Configuration, fallback & failure isolation evaluation
# ---------------------------------------------------------------------------


def test_eval_enabled_agents_and_failure_isolation() -> None:
    code_input = CodeInput(filename="iso.py", source_code="import os\n\nx = 1\n")

    # Disabled agents are skipped
    subset_state = run_review_workflow(
        code_input,
        settings=Settings(enabled_agents=("quality",), enable_llm=False),
    )
    subset_report = aggregate_report(subset_state)
    assert subset_report.metrics.agent_statuses["quality"] == "static_only"
    assert subset_report.metrics.agent_statuses["debug"] == "skipped"
    assert subset_report.metrics.agent_statuses["security"] == "skipped"
    assert subset_report.metrics.agent_statuses["performance"] == "skipped"

    # Offline LLM triggers static-only fallback without invoking agents' LLM step
    offline_llm = MockEvalLLMClient(available=False)
    offline_state = run_review_workflow(code_input, llm_client=offline_llm)
    offline_report = aggregate_report(offline_state)
    assert offline_report.static_only is True
    assert offline_llm.calls == []
    assert any(f.evidence.rule_id == "F401" for f in offline_report.static_findings)

    # Tool crash isolates failure without halting sibling agents
    with patch(
        "code_review_agent.graph.workflow.run_bandit",
        side_effect=StaticAnalysisError("bandit unavailable", tool_name="bandit"),
    ):
        fault_state = run_review_workflow(code_input, settings=Settings(enable_llm=False))
    fault_report = aggregate_report(fault_state)
    assert fault_report.metrics.agent_statuses["security"] == "failed"
    assert fault_report.metrics.agent_statuses["quality"] == "static_only"
    assert any(f.evidence.rule_id == "F401" for f in fault_report.static_findings)


# ---------------------------------------------------------------------------
# 5. Streamlit headless smoke check (no live LLM calls)
# ---------------------------------------------------------------------------


def test_eval_streamlit_app_import_and_headless_smoke() -> None:
    project_root = Path(__file__).resolve().parent.parent
    app_path = project_root / "app.py"
    src_path = project_root / "src"
    if str(src_path) not in sys.path:
        sys.path.insert(0, str(src_path))

    fake_health = ProviderHealth(
        available=False,
        provider="ollama",
        model="qwen2.5-coder:7b",
        model_available=False,
        detail="Ollama offline (mocked)",
    )
    with patch(
        "code_review_agent.llm.ollama_provider.OllamaProvider.check_availability",
        return_value=fake_health,
    ):
        at = AppTest.from_file(str(app_path), default_timeout=30)
        at.run()
        assert not at.exception
        assert any("AI Code Review Agent" in t.value for t in at.title)

        at.toggle(key="toggle_enable_llm").set_value(False).run()
        at.text_input(key="input_filename").set_value("eval_ui.py").run()
        at.text_area(key="input_source_code").set_value("import os\nx = 1\n").run()
        review_btn = next(b for b in at.button if b.label == "Review Code")
        review_btn.click().run()

        assert not at.exception
        assert "last_review_state" in at.session_state
        report = aggregate_report(at.session_state["last_review_state"])
        assert report.static_only is True
        assert any(f.evidence.rule_id == "F401" for f in report.static_findings)
        assert len(at.tabs) == 4
