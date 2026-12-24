"""Tests for evidence-backed Pydantic schemas."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from code_review_agent.schemas import (
    AgentResult,
    CodeInput,
    Evidence,
    Finding,
    LLMReviewResponse,
    ReviewMetrics,
    ReviewReport,
)


def test_evidence_requires_detail_and_anchor() -> None:
    with pytest.raises(ValidationError, match="must not be empty"):
        Evidence(detail="   ", rule_id="F401")

    with pytest.raises(ValidationError, match="at least one of"):
        Evidence(detail="Suspicious pattern found")

    ev = Evidence(detail="Ruff reported F401", rule_id="F401")
    assert ev.rule_id == "F401"
    assert ev.excerpt is None


def test_finding_validates_origin_source_alignment(
    sample_static_finding: Finding, sample_llm_finding: Finding
) -> None:
    assert sample_static_finding.origin == "static"
    assert sample_llm_finding.origin == "llm"

    with pytest.raises(ValidationError, match="Static finding source"):
        Finding(
            id="bad-1",
            origin="static",
            source="ollama",
            category="quality",
            severity="low",
            title="Mismatch",
            description="Static finding cannot claim ollama as source.",
            recommendation="Fix source.",
            evidence=Evidence(detail="Mismatch test", rule_id="TEST"),
        )

    with pytest.raises(ValidationError, match="LLM finding source"):
        Finding(
            id="bad-2",
            origin="llm",
            source="ruff",
            category="quality",
            severity="low",
            title="Mismatch",
            description="LLM finding cannot claim ruff as source.",
            recommendation="Fix source.",
            evidence=Evidence(detail="Mismatch test", excerpt="x = 1"),
        )


def test_finding_validates_line_range() -> None:
    with pytest.raises(ValidationError, match="line_end must be greater"):
        Finding(
            id="bad-line",
            origin="static",
            source="ast",
            category="debug",
            severity="high",
            title="Bad line range",
            description="End precedes start.",
            recommendation="Fix range.",
            line_start=10,
            line_end=5,
            evidence=Evidence(detail="Line check", rule_id="AST_TEST"),
        )


def test_code_input_enforces_python_only(sample_code_input: CodeInput) -> None:
    assert sample_code_input.line_count == 3

    with pytest.raises(ValidationError, match="Only Python"):
        CodeInput(filename="index.js", source_code="console.log('hi');")

    with pytest.raises(ValidationError, match="must not be empty"):
        CodeInput(filename="empty.py", source_code="   \n\t  ")


def test_agent_result_separates_static_and_llm_findings(
    sample_static_finding: Finding, sample_llm_finding: Finding
) -> None:
    result = AgentResult(
        agent_name="debug",
        status="completed",
        static_findings=[sample_static_finding],
        llm_findings=[sample_llm_finding],
        llm_used=True,
    )
    assert len(result.static_findings) == 1
    assert len(result.llm_findings) == 1

    with pytest.raises(ValidationError, match="static_findings"):
        AgentResult(
            agent_name="debug",
            status="completed",
            static_findings=[sample_llm_finding],
        )

    with pytest.raises(ValidationError, match="llm_findings"):
        AgentResult(
            agent_name="debug",
            status="completed",
            llm_findings=[sample_static_finding],
        )


def test_review_metrics_and_report_integrity(
    sample_static_finding: Finding, sample_llm_finding: Finding
) -> None:
    with pytest.raises(ValidationError, match="total_finding_count"):
        ReviewMetrics(
            line_count=10,
            syntax_valid=True,
            static_finding_count=1,
            llm_finding_count=1,
            total_finding_count=5,
        )

    metrics = ReviewMetrics(
        line_count=10,
        syntax_valid=True,
        static_finding_count=1,
        llm_finding_count=1,
        total_finding_count=2,
        counts_by_severity={"low": 1, "medium": 1},
        counts_by_category={"quality": 1, "debug": 1},
        counts_by_source={"ruff": 1, "ollama": 1},
        agent_statuses={"debug": "completed"},
    )
    report = ReviewReport(
        report_id="rep-001",
        filename="sample.py",
        static_only=False,
        static_findings=[sample_static_finding],
        llm_findings=[sample_llm_finding],
        metrics=metrics,
    )
    assert report.language == "python"
    assert report.execution_mode == "sequential"
    assert report.metrics.total_finding_count == 2

    with pytest.raises(ValidationError, match="report.static_findings"):
        ReviewReport(
            report_id="rep-bad",
            filename="sample.py",
            static_only=False,
            static_findings=[sample_llm_finding],
            metrics=metrics,
        )


def test_llm_review_response_schema() -> None:
    payload = LLMReviewResponse(
        summary="Found one potential issue.",
        findings=[
            {
                "severity": "medium",
                "title": "Unchecked division",
                "description": "Possible ZeroDivisionError",
                "recommendation": "Guard denominator != 0",
                "line_start": 4,
                "evidence_excerpt": "return a / b",
                "evidence_detail": "No zero check precedes division.",
            }
        ],
    )
    assert len(payload.findings) == 1
    assert payload.findings[0].confidence == "medium"
