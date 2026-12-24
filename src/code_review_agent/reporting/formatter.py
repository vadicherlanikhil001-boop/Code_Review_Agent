"""Markdown and JSON report formatters for ``ReviewReport`` (UI-independent)."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from code_review_agent.exceptions import ReportGenerationError
from code_review_agent.reporting.aggregator import aggregate_report
from code_review_agent.schemas import Finding, ReviewReport


def _extract_extras(
    source: ReviewReport | Mapping[str, Any],
    *,
    tool_errors: Mapping[str, str] | None,
    total_duration_ms: float | None,
) -> tuple[ReviewReport, dict[str, str], float]:
    """Resolve ReviewReport, tool_errors dict, and total duration cleanly."""
    if isinstance(source, ReviewReport):
        report = aggregate_report(source)
        resolved_errors = dict(tool_errors) if tool_errors is not None else {}
    elif isinstance(source, Mapping):
        report = aggregate_report(source)
        raw_errors = source.get("tool_errors")
        merged_errors: dict[str, str] = {}
        if isinstance(raw_errors, Mapping):
            merged_errors.update({str(k): str(v) for k, v in raw_errors.items()})
        if tool_errors is not None:
            merged_errors.update({str(k): str(v) for k, v in tool_errors.items()})
        resolved_errors = merged_errors
    else:
        raise ReportGenerationError(
            f"Expected ReviewReport or workflow state mapping, got {type(source).__name__}"
        )

    if total_duration_ms is not None:
        resolved_duration = round(float(total_duration_ms), 2)
    elif isinstance(source, Mapping) and isinstance(
        source.get("total_duration_ms"), (int, float)
    ):
        resolved_duration = round(float(source["total_duration_ms"]), 2)
    else:
        resolved_duration = round(sum(res.duration_ms for res in report.agent_results), 2)

    return report, resolved_errors, resolved_duration


def _format_line_range(finding: Finding) -> str:
    if finding.line_start is None:
        return "N/A"
    if finding.line_end is None or finding.line_end == finding.line_start:
        return str(finding.line_start)
    return f"{finding.line_start}–{finding.line_end}"


def _fence_code(snippet: str) -> str:
    fence = "````" if "```" in snippet else "```"
    return f"{fence}python\n{snippet}\n{fence}"


def _format_finding_markdown(finding: Finding, index: int) -> str:
    rule = finding.evidence.rule_id or "N/A"
    confidence = finding.confidence or "unspecified"
    lines = [
        f"#### {index}. [{finding.severity.upper()}] {finding.title}",
        "",
        f"- **ID:** `{finding.id}`",
        f"- **Origin / Source:** `{finding.origin}` / `{finding.source}`",
        f"- **Category:** `{finding.category}`",
        f"- **Rule ID:** `{rule}`",
        f"- **Line(s):** `{_format_line_range(finding)}`",
        f"- **Confidence:** `{confidence}`",
        f"- **Description:** {finding.description}",
        f"- **Recommendation:** {finding.recommendation}",
        f"- **Evidence Detail:** {finding.evidence.detail}",
    ]
    if finding.evidence.raw_reference:
        lines.append(f"- **Reference:** `{finding.evidence.raw_reference}`")
    if finding.evidence.excerpt:
        lines.extend(["", "**Evidence Excerpt:**", "", _fence_code(finding.evidence.excerpt)])
    return "\n".join(lines)


def _format_counts_inline(counts: Mapping[str, int]) -> str:
    if not counts:
        return "None"
    return ", ".join(f"{key}: {value}" for key, value in counts.items())


def format_markdown_report(
    source: ReviewReport | Mapping[str, Any],
    *,
    tool_errors: Mapping[str, str] | None = None,
    total_duration_ms: float | None = None,
) -> str:
    """Render a readable Markdown report with static and LLM sections separated."""
    report, resolved_errors, duration_ms = _extract_extras(
        source,
        tool_errors=tool_errors,
        total_duration_ms=total_duration_ms,
    )
    metrics = report.metrics
    provider_label = report.llm_provider or "none"
    model_label = report.llm_model or "none"
    syntax_label = (
        "Valid"
        if metrics.syntax_valid is True
        else "Invalid"
        if metrics.syntax_valid is False
        else "Not evaluated"
    )

    sections: list[str] = [
        f"# Code Review Report: `{report.filename}`",
        "",
        "## 1. Review Summary",
        "",
        f"- **Report ID:** `{report.report_id}`",
        f"- **Generated At (UTC):** `{report.generated_at.isoformat()}`",
        f"- **File:** `{report.filename}`",
        f"- **Language:** `{report.language}`",
        f"- **Execution Mode:** `{report.execution_mode}`",
        f"- **Review Mode:** `{'static-only' if report.static_only else 'static + LLM'}`",
        f"- **LLM Provider / Model:** `{provider_label}` / `{model_label}`",
        f"- **Total Duration:** `{duration_ms:.2f} ms`",
    ]

    if report.static_only:
        sections.extend(
            [
                "",
                "> **Static-Only Fallback Active:** LLM analysis did not run for this review. "
                "Findings below come solely from deterministic static analysis tools.",
            ]
        )

    sections.extend(
        [
            "",
            "## 2. Objective Review Metrics",
            "",
            "> No arbitrary overall quality score is computed. All values below are direct counts.",
            "",
            "| Metric | Value |",
            "|---|---|",
            f"| Lines of code | {metrics.line_count} |",
            f"| Syntax valid (AST) | {syntax_label} |",
            f"| Static findings | {metrics.static_finding_count} |",
            f"| LLM findings | {metrics.llm_finding_count} |",
            f"| Total findings | {metrics.total_finding_count} |",
            f"| Rejected unverified LLM findings | {metrics.rejected_llm_findings_count} |",
            f"| Counts by severity | {_format_counts_inline(metrics.counts_by_severity)} |",
            f"| Counts by category | {_format_counts_inline(metrics.counts_by_category)} |",
            f"| Counts by source | {_format_counts_inline(metrics.counts_by_source)} |",
        ]
    )

    sections.extend(["", "## 3. Agent Execution Statuses", ""])
    if report.agent_results:
        sections.extend(
            [
                "| Agent | Status | Duration (ms) | Static | LLM | Rejected LLM | Notes / Error |",
                "|---|---|---:|---:|---:|---:|---|",
            ]
        )
        for res in report.agent_results:
            note_text = res.error or res.summary or "—"
            note_text = note_text.replace("\n", " ").replace("|", "\\|")
            sections.append(
                f"| `{res.agent_name}` | `{res.status}` | {res.duration_ms:.2f} "
                f"| {len(res.static_findings)} | {len(res.llm_findings)} "
                f"| {res.rejected_llm_findings_count} | {note_text} |"
            )
    else:
        sections.append("No per-agent execution records were provided.")

    sections.extend(["", "## 4. Static-Analysis Findings", ""])
    if report.static_findings:
        for idx, finding in enumerate(report.static_findings, start=1):
            sections.extend([_format_finding_markdown(finding, idx), ""])
    else:
        sections.extend(["No static-analysis findings reported.", ""])

    sections.extend(["## 5. LLM Review Findings", ""])
    if report.llm_findings:
        for idx, finding in enumerate(report.llm_findings, start=1):
            sections.extend([_format_finding_markdown(finding, idx), ""])
    elif report.static_only:
        sections.extend(
            [
                "No LLM findings reported because this review ran in static-only mode.",
                "",
            ]
        )
    else:
        sections.extend(["No verified LLM findings reported.", ""])

    sections.extend(["## 6. Tool Errors", ""])
    if resolved_errors:
        for tool_name, err_msg in resolved_errors.items():
            sections.append(f"- **`{tool_name}`:** {err_msg}")
    else:
        sections.append("None reported.")

    sections.extend(["", "## 7. Limitations & Notes", ""])
    if report.limitations:
        for item in report.limitations:
            sections.append(f"- {item}")
    else:
        sections.append("None reported.")

    return "\n".join(sections).rstrip() + "\n"


def build_json_report_dict(
    source: ReviewReport | Mapping[str, Any],
    *,
    tool_errors: Mapping[str, str] | None = None,
    total_duration_ms: float | None = None,
) -> dict[str, Any]:
    """Build a standard-library JSON-serializable report dictionary."""
    report, resolved_errors, duration_ms = _extract_extras(
        source,
        tool_errors=tool_errors,
        total_duration_ms=total_duration_ms,
    )

    return {
        "summary": {
            "report_id": report.report_id,
            "generated_at": report.generated_at.isoformat(),
            "filename": report.filename,
            "language": report.language,
            "execution_mode": report.execution_mode,
            "static_only": report.static_only,
            "llm_provider": report.llm_provider,
            "llm_model": report.llm_model,
            "total_duration_ms": duration_ms,
            "static_finding_count": report.metrics.static_finding_count,
            "llm_finding_count": report.metrics.llm_finding_count,
            "total_finding_count": report.metrics.total_finding_count,
        },
        "metrics": report.metrics.model_dump(mode="json"),
        "static_findings": [f.model_dump(mode="json") for f in report.static_findings],
        "llm_findings": [f.model_dump(mode="json") for f in report.llm_findings],
        "agent_results": [r.model_dump(mode="json") for r in report.agent_results],
        "tool_errors": resolved_errors,
        "limitations": list(report.limitations),
        "total_duration_ms": duration_ms,
    }


def format_json_report(
    source: ReviewReport | Mapping[str, Any],
    *,
    tool_errors: Mapping[str, str] | None = None,
    total_duration_ms: float | None = None,
    indent: int = 2,
) -> str:
    """Serialize a review report to JSON using Python's standard ``json`` module."""
    payload = build_json_report_dict(
        source,
        tool_errors=tool_errors,
        total_duration_ms=total_duration_ms,
    )
    return json.dumps(payload, indent=indent, ensure_ascii=False)
