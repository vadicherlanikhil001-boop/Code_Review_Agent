"""Markdown and JSON formatters for multi-file ``ProjectReviewReport``."""

from __future__ import annotations

import json
from typing import Any

from code_review_agent.reporting.formatter import _fence_code, _format_line_range
from code_review_agent.schemas import Finding, ProjectReviewReport


def _format_counts(counts: dict[str, int]) -> str:
    if not counts:
        return "None"
    return ", ".join(f"{key}: {value}" for key, value in counts.items())


def _render_file_findings_md(findings: list[Finding]) -> list[str]:
    lines: list[str] = []
    for idx, finding in enumerate(findings, start=1):
        rule = finding.evidence.rule_id or "N/A"
        lines.extend(
            [
                f"##### {idx}. [{finding.severity.upper()}] {finding.title}",
                f"- **Origin / Source:** `{finding.origin}` / `{finding.source}` "
                f"| **Category:** `{finding.category}` | **Rule:** `{rule}` "
                f"| **Line(s):** `{_format_line_range(finding)}` "
                f"| **Confidence:** `{finding.confidence or 'unspecified'}`",
                f"- **Description:** {finding.description}",
                f"- **Recommendation:** {finding.recommendation}",
                f"- **Evidence Detail:** {finding.evidence.detail}",
            ]
        )
        if finding.evidence.excerpt:
            lines.append(_fence_code(finding.evidence.excerpt))
        lines.append("")
    return lines


def format_project_markdown_report(project_report: ProjectReviewReport) -> str:
    """Render a combined Markdown report for a project/folder review."""
    metrics = project_report.metrics
    sections: list[str] = [
        f"# Project Code Review Report: `{project_report.project_name}`",
        "",
        "## 1. Project Summary",
        "",
        f"- **Project Report ID:** `{project_report.project_report_id}`",
        f"- **Generated At (UTC):** `{project_report.generated_at.isoformat()}`",
        f"- **Input Mode:** `{project_report.input_mode}`",
        f"- **Execution Mode:** `{project_report.execution_mode}` (`python`)",
        f"- **Review Mode:** `{'static-only' if project_report.static_only else 'static + LLM'}`",
        f"- **LLM Provider / Model:** `{project_report.llm_provider or 'none'}` / "
        f"`{project_report.llm_model or 'none'}`",
        f"- **Total Duration:** `{project_report.total_duration_ms:.2f} ms`",
    ]

    if project_report.static_only:
        sections.extend(
            [
                "",
                "> **Static-Only Fallback Active:** LLM analysis did not run for this project "
                "scan. Findings below come solely from deterministic static analysis tools.",
            ]
        )

    sections.extend(
        [
            "",
            "## 2. Objective Project Metrics",
            "",
            "> No arbitrary overall quality score is computed. All values below are direct counts.",
            "",
            "| Metric | Value |",
            "|---|---:|",
            f"| Files reviewed | {metrics.files_reviewed} |",
            f"| Files completed with LLM | {metrics.files_completed_with_llm} |",
            f"| Files static-only | {metrics.files_static_only} |",
            f"| Files failed | {metrics.files_failed} |",
            f"| Files/dirs skipped | {metrics.files_skipped} |",
            f"| Total lines of code | {metrics.total_lines} |",
            f"| Total static findings | {metrics.total_static_findings} |",
            f"| Total LLM findings | {metrics.total_llm_findings} |",
            f"| Total findings | {metrics.total_findings} |",
            f"| Rejected unverified LLM findings | {metrics.total_rejected_llm_findings} |",
            f"| Counts by severity | {_format_counts(metrics.counts_by_severity)} |",
            f"| Counts by category | {_format_counts(metrics.counts_by_category)} |",
            f"| Counts by source | {_format_counts(metrics.counts_by_source)} |",
            "",
            "## 3. Per-File Summary",
            "",
        ]
    )

    if project_report.file_entries:
        sections.extend(
            [
                "| File | Status | Static | LLM | Rejected LLM | Duration (ms) |",
                "|---|---|---:|---:|---:|---:|",
            ]
        )
        for entry in project_report.file_entries:
            if entry.report is not None:
                rm = entry.report.metrics
                sections.append(
                    f"| `{entry.relative_path}` | `{entry.status}` "
                    f"| {rm.static_finding_count} | {rm.llm_finding_count} "
                    f"| {rm.rejected_llm_findings_count} | {entry.duration_ms:.2f} |"
                )
            else:
                sections.append(
                    f"| `{entry.relative_path}` | `{entry.status}` | 0 | 0 | 0 "
                    f"| {entry.duration_ms:.2f} |"
                )
    else:
        sections.append("No Python files were reviewed.")

    sections.extend(["", "## 4. Findings by File", ""])
    for entry in project_report.file_entries:
        sections.append(f"### `{entry.relative_path}` (`{entry.status}`)")
        sections.append("")
        if entry.status == "failed" or entry.report is None:
            sections.append(f"Review failed: {entry.error or 'unknown error'}")
            sections.append("")
            continue

        rep = entry.report
        sections.append("#### Static-Analysis Findings")
        sections.append("")
        if rep.static_findings:
            sections.extend(_render_file_findings_md(rep.static_findings))
        else:
            sections.extend(["None reported.", ""])

        sections.append("#### LLM Review Findings")
        sections.append("")
        if rep.llm_findings:
            sections.extend(_render_file_findings_md(rep.llm_findings))
        elif rep.static_only:
            sections.extend(["LLM analysis did not run for this file (static-only mode).", ""])
        else:
            sections.extend(["No verified LLM findings reported.", ""])

    sections.extend(["## 5. Skipped Files & Directories", ""])
    if project_report.skipped_files:
        for skipped in project_report.skipped_files:
            sections.append(f"- `{skipped.path}` — {skipped.reason}")
    else:
        sections.append("None.")

    sections.extend(["", "## 6. Limitations & Notes", ""])
    if project_report.limitations:
        for item in project_report.limitations:
            sections.append(f"- {item}")
    else:
        sections.append("None reported.")

    return "\n".join(sections).rstrip() + "\n"


def build_project_json_report_dict(project_report: ProjectReviewReport) -> dict[str, Any]:
    """Build a standard-library JSON-serializable project report dictionary."""
    return {
        "summary": {
            "project_report_id": project_report.project_report_id,
            "generated_at": project_report.generated_at.isoformat(),
            "project_name": project_report.project_name,
            "input_mode": project_report.input_mode,
            "execution_mode": project_report.execution_mode,
            "static_only": project_report.static_only,
            "llm_provider": project_report.llm_provider,
            "llm_model": project_report.llm_model,
            "total_duration_ms": project_report.total_duration_ms,
        },
        "metrics": project_report.metrics.model_dump(mode="json"),
        "files": [
            {
                "relative_path": entry.relative_path,
                "status": entry.status,
                "duration_ms": entry.duration_ms,
                "tool_errors": entry.tool_errors,
                "error": entry.error,
                "report": (
                    entry.report.model_dump(mode="json") if entry.report is not None else None
                ),
            }
            for entry in project_report.file_entries
        ],
        "skipped_files": [s.model_dump(mode="json") for s in project_report.skipped_files],
        "limitations": list(project_report.limitations),
        "total_duration_ms": project_report.total_duration_ms,
    }


def format_project_json_report(project_report: ProjectReviewReport, *, indent: int = 2) -> str:
    """Serialize a ``ProjectReviewReport`` to JSON using the standard ``json`` module."""
    return json.dumps(
        build_project_json_report_dict(project_report),
        indent=indent,
        ensure_ascii=False,
    )
