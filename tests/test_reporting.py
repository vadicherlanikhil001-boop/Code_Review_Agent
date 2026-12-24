"""Tests for Phase 6 reporting aggregation, deduplication, and formatters."""

from __future__ import annotations

import json

import pytest

from code_review_agent.exceptions import ReportGenerationError
from code_review_agent.reporting import (
    aggregate_report,
    build_json_report_dict,
    deduplicate_findings,
    format_json_report,
    format_markdown_report,
    sort_findings,
)
from code_review_agent.schemas import (
    AgentResult,
    CodeInput,
    Evidence,
    Finding,
    ReviewMetrics,
    ReviewReport,
)


def _static_finding(
    fid: str,
    *,
    source: str = "ruff",
    category: str = "quality",
    severity: str = "low",
    title: str = "Unused import `os`",
    rule_id: str = "F401",
    line_start: int | None = 1,
    line_end: int | None = ...,  # type: ignore[assignment]
    confidence: str | None = "high",
    detail: str = "Ruff reported F401 at line 1.",
    excerpt: str | None = "import os",
) -> Finding:
    resolved_end = line_start if line_end is ... else line_end
    return Finding(
        id=fid,
        origin="static",
        source=source,  # type: ignore[arg-type]
        category=category,  # type: ignore[arg-type]
        severity=severity,  # type: ignore[arg-type]
        title=title,
        description=detail,
        recommendation="Fix the issue.",
        line_start=line_start,
        line_end=resolved_end,
        evidence=Evidence(
            detail=detail,
            excerpt=excerpt,
            rule_id=rule_id,
            raw_reference=f"{source}:{rule_id}",
        ),
        confidence=confidence,  # type: ignore[arg-type]
    )


def _llm_finding(
    fid: str,
    *,
    category: str = "debug",
    severity: str = "medium",
    title: str = "Unchecked division by zero",
    line_start: int | None = 3,
    line_end: int | None = 3,
    confidence: str | None = "medium",
    excerpt: str | None = "return a / b",
    detail: str = "No zero guard precedes division.",
) -> Finding:
    return Finding(
        id=fid,
        origin="llm",
        source="ollama",
        category=category,  # type: ignore[arg-type]
        severity=severity,  # type: ignore[arg-type]
        title=title,
        description=detail,
        recommendation="Guard denominator before dividing.",
        line_start=line_start,
        line_end=line_end,
        evidence=Evidence(
            detail=detail,
            excerpt=excerpt,
            raw_reference=f"ollama:{category}",
        ),
        confidence=confidence,  # type: ignore[arg-type]
    )


def test_deduplicate_findings_merges_only_true_duplicates_and_prefers_richer_copy() -> None:
    low_conf = _static_finding("dup-1", confidence="low", detail="Short detail.")
    high_conf = _static_finding(
        "dup-2",
        confidence="high",
        detail="More detailed Ruff F401 diagnostic message.",
    )
    different_rule_same_line = _static_finding("diff-rule", rule_id="F841", title="Unused var")
    same_rule_diff_line = _static_finding("diff-line", line_start=5, line_end=5)

    unique, removed, notes = deduplicate_findings(
        [low_conf, high_conf, different_rule_same_line, same_rule_diff_line]
    )
    assert len(unique) == 3
    assert removed == 1
    assert len(notes) == 1
    assert "dup-1" in notes[0] and "dup-2" in notes[0]
    kept_ids = {f.id for f in unique}
    assert kept_ids == {"dup-2", "diff-rule", "diff-line"}


def test_deduplicate_findings_never_merges_static_with_llm() -> None:
    static_f = _static_finding(
        "s-1",
        category="security",
        severity="high",
        title="Shell command injection",
        line_start=4,
        line_end=4,
        source="bandit",
        rule_id="B602",
        excerpt="subprocess.run(cmd, shell=True)",
    )
    llm_f = _llm_finding(
        "l-1",
        category="security",
        severity="high",
        title="Shell command injection",
        line_start=4,
        line_end=4,
        excerpt="subprocess.run(cmd, shell=True)",
    )
    # Deduplicating across combined list still keeps static and LLM separate.
    unique, removed, _ = deduplicate_findings([static_f, llm_f])
    assert len(unique) == 2
    assert removed == 0


def test_sort_findings_orders_by_severity_then_line() -> None:
    items = [
        _static_finding("info-1", severity="info", line_start=1),
        _static_finding("low-2", severity="low", line_start=10),
        _static_finding("crit-1", severity="critical", line_start=5),
        _static_finding("high-2", severity="high", line_start=8),
        _static_finding("high-1", severity="high", line_start=2),
        _static_finding("med-1", severity="medium", line_start=None, line_end=None),
    ]
    ordered = sort_findings(items)
    assert [f.id for f in ordered] == [
        "crit-1",
        "high-1",
        "high-2",
        "med-1",
        "low-2",
        "info-1",
    ]


def test_aggregate_report_across_agents_preserves_separation_and_metadata() -> None:
    debug_res = AgentResult(
        agent_name="debug",
        status="completed",
        summary="Found one bug.",
        static_findings=[
            _static_finding(
                "ast-1",
                source="ast",
                category="debug",
                severity="high",
                rule_id="AST_BARE_EXCEPT",
                title="Bare except",
            )
        ],
        llm_findings=[_llm_finding("llm-1", severity="medium")],
        llm_used=True,
        llm_provider="ollama",
        llm_model="qwen2.5-coder:7b",
        rejected_llm_findings_count=1,
        duration_ms=12.5,
    )
    sec_res = AgentResult(
        agent_name="security",
        status="failed",
        summary="Bandit crashed.",
        error="StaticAnalysisError: bandit failed",
        duration_ms=5.0,
    )
    qual_res = AgentResult(
        agent_name="quality",
        status="completed",
        static_findings=[
            _static_finding("ruff-1", severity="low", line_start=1),
            _static_finding("ruff-dup", severity="low", line_start=1),
        ],
        llm_used=True,
        llm_provider="ollama",
        llm_model="qwen2.5-coder:7b",
        duration_ms=8.0,
    )
    perf_res = AgentResult(
        agent_name="performance",
        status="skipped",
        summary="Skipped.",
        duration_ms=0.0,
    )

    state = {
        "code_input": CodeInput(filename="app.py", source_code="import os\n\nx = 1\n"),
        "agent_results": [debug_res, sec_res, qual_res, perf_res],
        "llm_provider": "ollama",
        "llm_model": "qwen2.5-coder:7b",
        "tool_errors": {"bandit": "timeout"},
        "limitations": ["One unverified LLM claim dropped."],
        "total_duration_ms": 25.5,
    }

    report = aggregate_report(state, report_id="rep-123")
    assert report.report_id == "rep-123"
    assert report.filename == "app.py"
    assert report.static_only is False
    assert [f.id for f in report.static_findings] == ["ast-1", "ruff-1"]
    assert [f.id for f in report.llm_findings] == ["llm-1"]
    assert report.metrics.static_finding_count == 2
    assert report.metrics.llm_finding_count == 1
    assert report.metrics.total_finding_count == 3
    assert report.metrics.rejected_llm_findings_count == 1
    assert report.metrics.agent_statuses["security"] == "failed"
    assert report.metrics.agent_statuses["performance"] == "skipped"
    assert any("Deduplicated static finding" in lim for lim in report.limitations)
    assert any("Tool error (bandit): timeout" in lim for lim in report.limitations)

    # Verify original evidence & metadata intact
    kept_ast = report.static_findings[0]
    assert kept_ast.evidence.rule_id == "AST_BARE_EXCEPT"
    assert kept_ast.source == "ast"
    assert kept_ast.confidence == "high"
    assert kept_ast.line_start == 1


def test_format_markdown_and_json_with_findings_errors_and_limitations() -> None:
    state = {
        "code_input": CodeInput(filename="service.py", source_code="import os\nprint('hi')\n"),
        "agent_results": [
            AgentResult(
                agent_name="quality",
                status="completed",
                summary="One lint issue.",
                static_findings=[_static_finding("ruff-1", excerpt="```triple backtick```")],
                llm_findings=[_llm_finding("llm-1", severity="high")],
                llm_used=True,
                llm_provider="ollama",
                llm_model="qwen2.5-coder:7b",
                duration_ms=10.2,
            ),
            AgentResult(
                agent_name="security",
                status="failed",
                error="Bandit timeout",
                duration_ms=3.1,
            ),
            AgentResult(
                agent_name="performance",
                status="skipped",
                summary="Disabled.",
                duration_ms=0.0,
            ),
        ],
        "llm_provider": "ollama",
        "llm_model": "qwen2.5-coder:7b",
        "tool_errors": {"bandit": "Timed out after 30s"},
        "limitations": ["Partial static scan only."],
        "total_duration_ms": 13.3,
    }

    md = format_markdown_report(state)
    assert "# Code Review Report: `service.py`" in md
    assert "## 1. Review Summary" in md
    assert "## 2. Objective Review Metrics" in md
    assert "No arbitrary overall quality score" in md
    assert "## 3. Agent Execution Statuses" in md
    assert "## 4. Static-Analysis Findings" in md
    assert "## 5. LLM Review Findings" in md
    assert "## 6. Tool Errors" in md
    assert "Timed out after 30s" in md
    assert "## 7. Limitations & Notes" in md
    assert "Partial static scan only." in md
    assert "````python" in md
    assert "`F401`" in md
    assert "`security` | `failed`" in md
    assert "`performance` | `skipped`" in md

    json_str = format_json_report(state)
    parsed = json.loads(json_str)
    assert parsed["summary"]["filename"] == "service.py"
    assert parsed["summary"]["static_only"] is False
    assert parsed["total_duration_ms"] == 13.3
    assert len(parsed["static_findings"]) == 1
    assert len(parsed["llm_findings"]) == 1
    assert len(parsed["agent_results"]) == 3
    assert parsed["tool_errors"] == {"bandit": "Timed out after 30s"}
    assert "Partial static scan only." in parsed["limitations"]
    assert "score" not in parsed["metrics"]


def test_empty_findings_and_static_only_fallback_reporting() -> None:
    report = ReviewReport(
        report_id="rep-empty",
        filename="clean.py",
        static_only=True,
        static_findings=[],
        llm_findings=[],
        agent_results=[
            AgentResult(
                agent_name="debug",
                status="static_only",
                summary="Clean.",
                duration_ms=2.0,
            )
        ],
        metrics=ReviewMetrics(
            line_count=5,
            syntax_valid=True,
            static_finding_count=0,
            llm_finding_count=0,
            total_finding_count=0,
            agent_statuses={"debug": "static_only"},
        ),
        limitations=["Ollama unavailable; static-only fallback active."],
    )

    md = format_markdown_report(report)
    assert "Static-Only Fallback Active" in md
    assert "No static-analysis findings reported." in md
    assert "static-only mode" in md

    payload = build_json_report_dict(report)
    assert payload["summary"]["static_only"] is True
    assert payload["summary"]["total_finding_count"] == 0
    assert payload["static_findings"] == []
    assert payload["llm_findings"] == []
    assert payload["total_duration_ms"] == 2.0


def test_missing_optional_fields_and_invalid_input() -> None:
    minimal_state = {
        "static_findings": [
            _static_finding(
                "s-min",
                line_start=None,
                line_end=None,
                confidence=None,
                excerpt=None,
            )
        ],
    }
    report = aggregate_report(minimal_state)
    assert report.filename == "submission.py"
    assert report.metrics.syntax_valid is None
    assert report.llm_provider is None
    assert report.llm_model is None
    assert report.static_only is True

    md = format_markdown_report(minimal_state)
    assert "`N/A`" in md
    assert "`unspecified`" in md
    assert "Not evaluated" in md

    with pytest.raises(ReportGenerationError):
        aggregate_report("not-a-report")  # type: ignore[arg-type]

    with pytest.raises(ReportGenerationError):
        format_markdown_report(12345)  # type: ignore[arg-type]
