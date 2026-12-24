"""Finding aggregation, conservative deduplication, and objective metrics.

Reuses Phase 1–5 schemas without introducing arbitrary quality scores,
inventing findings, or silently merging unrelated issues.
"""

from __future__ import annotations

import uuid
from collections import Counter
from collections.abc import Mapping
from typing import Any

from code_review_agent.exceptions import ReportGenerationError
from code_review_agent.logging_config import get_logger
from code_review_agent.schemas import (
    AgentName,
    AgentResult,
    AgentStatus,
    Category,
    Finding,
    FindingSource,
    ReviewMetrics,
    ReviewReport,
    Severity,
)

logger = get_logger("reporting.aggregator")

SEVERITY_RANK: dict[Severity, int] = {
    "critical": 0,
    "high": 1,
    "medium": 2,
    "low": 3,
    "info": 4,
}
_CONFIDENCE_RANK: dict[str, int] = {
    "high": 0,
    "medium": 1,
    "low": 2,
}


def _norm(text: str | None) -> str:
    return " ".join((text or "").lower().split())


def _duplicate_key(finding: Finding) -> tuple[object, ...]:
    """Return a conservative identity key for genuine duplicate detection.

    Static findings and LLM findings never share keys. Unrelated rules on the
    same line or identical rules on different lines remain separate.
    """
    if finding.origin == "static":
        return (
            "static",
            finding.source,
            finding.category,
            finding.evidence.rule_id or "",
            finding.line_start,
            finding.line_end,
            _norm(finding.title),
        )
    return (
        "llm",
        finding.source,
        finding.category,
        finding.line_start,
        finding.line_end,
        _norm(finding.title),
        _norm(finding.evidence.excerpt),
    )


def _evidence_richness_score(finding: Finding) -> tuple[int, int, int, int]:
    """Rank duplicate candidates to retain the most complete original record."""
    conf_rank = _CONFIDENCE_RANK.get(finding.confidence or "", 3)
    has_excerpt = 1 if finding.evidence.excerpt else 0
    has_raw_ref = 1 if finding.evidence.raw_reference else 0
    detail_len = len(finding.evidence.detail)
    # Negate conf_rank so smaller numeric rank ("high"=0) wins under max().
    return (-conf_rank, has_excerpt, has_raw_ref, detail_len)


def deduplicate_findings(findings: list[Finding]) -> tuple[list[Finding], int, list[str]]:
    """Conservatively remove genuine duplicates without altering kept findings.

    Returns ``(unique_findings, removed_count, notes)``. Every removal is logged
    and explained in ``notes`` so findings are never silently discarded.
    """
    selected: dict[tuple[object, ...], Finding] = {}
    removed_count = 0
    notes: list[str] = []

    for finding in findings:
        key = _duplicate_key(finding)
        existing = selected.get(key)
        if existing is None:
            selected[key] = finding
            continue

        removed_count += 1
        if _evidence_richness_score(finding) > _evidence_richness_score(existing):
            dropped_id = existing.id
            kept_id = finding.id
            selected[key] = finding
        else:
            dropped_id = finding.id
            kept_id = existing.id

        line_label = (
            f"line {finding.line_start}"
            if finding.line_start is not None
            else "unknown line"
        )
        note = (
            f"Deduplicated {finding.origin} finding {dropped_id!r} "
            f"(kept {kept_id!r}: {finding.source}, {finding.title!r}, {line_label})."
        )
        notes.append(note)
        logger.debug(note)

    return list(selected.values()), removed_count, notes


def sort_findings(findings: list[Finding]) -> list[Finding]:
    """Sort findings deterministically by severity, then location and metadata."""
    return sorted(
        findings,
        key=lambda f: (
            SEVERITY_RANK.get(f.severity, 99),
            f.line_start if f.line_start is not None else 10**9,
            f.line_end if f.line_end is not None else 10**9,
            f.category,
            f.source,
            f.evidence.rule_id or "",
            f.title.lower(),
            f.id,
        ),
    )


def build_metrics(
    *,
    agent_results: list[AgentResult],
    static_findings: list[Finding],
    llm_findings: list[Finding],
    line_count: int,
    syntax_valid: bool | None,
) -> ReviewMetrics:
    """Compute objective, measurable metrics without arbitrary quality scores."""
    all_findings = static_findings + llm_findings
    counts_by_severity: dict[Severity, int] = dict(Counter(f.severity for f in all_findings))
    counts_by_category: dict[Category, int] = dict(Counter(f.category for f in all_findings))
    counts_by_source: dict[FindingSource, int] = dict(Counter(f.source for f in all_findings))
    agent_statuses: dict[AgentName, AgentStatus] = {
        res.agent_name: res.status for res in agent_results
    }
    rejected_total = sum(res.rejected_llm_findings_count for res in agent_results)

    return ReviewMetrics(
        line_count=max(0, line_count),
        syntax_valid=syntax_valid,
        static_finding_count=len(static_findings),
        llm_finding_count=len(llm_findings),
        total_finding_count=len(all_findings),
        rejected_llm_findings_count=rejected_total,
        counts_by_severity=counts_by_severity,
        counts_by_category=counts_by_category,
        counts_by_source=counts_by_source,
        agent_statuses=agent_statuses,
    )


def _extract_source_components(
    source: Mapping[str, Any] | ReviewReport,
) -> dict[str, Any]:
    """Normalize a Phase 5 workflow state mapping or ReviewReport into raw parts."""
    if isinstance(source, ReviewReport):
        return {
            "report_id": source.report_id,
            "generated_at": source.generated_at,
            "filename": source.filename,
            "language": source.language,
            "execution_mode": source.execution_mode,
            "llm_provider": source.llm_provider,
            "llm_model": source.llm_model,
            "static_only": source.static_only,
            "agent_results": list(source.agent_results),
            "static_findings": list(source.static_findings),
            "llm_findings": list(source.llm_findings),
            "limitations": list(source.limitations),
            "line_count": source.metrics.line_count,
            "syntax_valid": source.metrics.syntax_valid,
            "tool_errors": {},
        }

    if not isinstance(source, Mapping):
        raise ReportGenerationError(
            f"Expected workflow state mapping or ReviewReport, got {type(source).__name__}"
        )

    existing_report = source.get("report")
    if isinstance(existing_report, ReviewReport):
        base = _extract_source_components(existing_report)
    else:
        base = {
            "report_id": None,
            "generated_at": None,
            "filename": None,
            "language": "python",
            "execution_mode": "sequential",
            "llm_provider": None,
            "llm_model": None,
            "static_only": None,
            "agent_results": [],
            "static_findings": [],
            "llm_findings": [],
            "limitations": [],
            "line_count": 0,
            "syntax_valid": None,
            "tool_errors": {},
        }

    code_input = source.get("code_input")
    if code_input is not None:
        base["filename"] = getattr(code_input, "filename", base["filename"])
        base["line_count"] = getattr(code_input, "line_count", base["line_count"])

    if "agent_results" in source and source["agent_results"] is not None:
        base["agent_results"] = list(source["agent_results"])
    if "static_findings" in source and source["static_findings"] is not None:
        base["static_findings"] = list(source["static_findings"])
    if "llm_findings" in source and source["llm_findings"] is not None:
        base["llm_findings"] = list(source["llm_findings"])
    if "limitations" in source and source["limitations"] is not None:
        base["limitations"] = list(source["limitations"])
    if "llm_provider" in source and source["llm_provider"] is not None:
        base["llm_provider"] = source["llm_provider"]
    if "llm_model" in source and source["llm_model"] is not None:
        base["llm_model"] = source["llm_model"]
    if "tool_errors" in source and isinstance(source["tool_errors"], Mapping):
        base["tool_errors"] = {str(k): str(v) for k, v in source["tool_errors"].items()}

    ast_result = source.get("ast_result")
    if ast_result is not None and getattr(ast_result, "metrics", None) is not None:
        base["syntax_valid"] = ast_result.metrics.syntax_valid

    return base


def aggregate_report(
    workflow_output: Mapping[str, Any] | ReviewReport,
    *,
    report_id: str | None = None,
    filename: str | None = None,
    line_count: int | None = None,
) -> ReviewReport:
    """Aggregate agent results into a deduplicated, severity-sorted ``ReviewReport``.

    Keeps deterministic static findings and LLM findings strictly separated,
    preserves all evidence and metadata verbatim, and records deduplication
    actions and tool errors in ``limitations``.
    """
    parts = _extract_source_components(workflow_output)
    agent_results: list[AgentResult] = parts["agent_results"]

    raw_static: list[Finding] = []
    raw_llm: list[Finding] = []
    if agent_results:
        for res in agent_results:
            raw_static.extend(res.static_findings)
            raw_llm.extend(res.llm_findings)
        # Preserve any standalone findings supplied outside agent_results too.
        seen_static_ids = {f.id for f in raw_static}
        seen_llm_ids = {f.id for f in raw_llm}
        raw_static.extend(f for f in parts["static_findings"] if f.id not in seen_static_ids)
        raw_llm.extend(f for f in parts["llm_findings"] if f.id not in seen_llm_ids)
    else:
        raw_static.extend(parts["static_findings"])
        raw_llm.extend(parts["llm_findings"])

    # Enforce strict origin separation defensively before deduplication.
    for finding in raw_static:
        if finding.origin != "static":
            raise ReportGenerationError(
                f"Non-static finding {finding.id!r} cannot enter static_findings"
            )
    for finding in raw_llm:
        if finding.origin != "llm":
            raise ReportGenerationError(
                f"Non-LLM finding {finding.id!r} cannot enter llm_findings"
            )

    deduped_static, static_removed, static_notes = deduplicate_findings(raw_static)
    deduped_llm, llm_removed, llm_notes = deduplicate_findings(raw_llm)

    sorted_static = sort_findings(deduped_static)
    sorted_llm = sort_findings(deduped_llm)

    resolved_filename = filename or parts["filename"] or "submission.py"
    resolved_line_count = line_count if line_count is not None else parts["line_count"]
    resolved_report_id = report_id or parts["report_id"] or f"review-{uuid.uuid4().hex[:12]}"

    limitations: list[str] = list(parts["limitations"])
    tool_errors: dict[str, str] = parts["tool_errors"]
    for tool_name, err_msg in tool_errors.items():
        limitations.append(f"Tool error ({tool_name}): {err_msg}")
    limitations.extend(static_notes)
    limitations.extend(llm_notes)
    limitations = list(dict.fromkeys(limitations))

    any_llm_used = any(res.llm_used for res in agent_results) if agent_results else bool(sorted_llm)
    static_only = not any_llm_used if parts["static_only"] is None else (
        parts["static_only"] and not any_llm_used
    )

    metrics = build_metrics(
        agent_results=agent_results,
        static_findings=sorted_static,
        llm_findings=sorted_llm,
        line_count=resolved_line_count,
        syntax_valid=parts["syntax_valid"],
    )

    logger.info(
        "Aggregated report %s: static=%d (removed %d dup), llm=%d (removed %d dup)",
        resolved_report_id,
        len(sorted_static),
        static_removed,
        len(sorted_llm),
        llm_removed,
    )

    kwargs: dict[str, Any] = {
        "report_id": resolved_report_id,
        "filename": resolved_filename,
        "language": parts["language"],
        "execution_mode": parts["execution_mode"],
        "llm_provider": parts["llm_provider"],
        "llm_model": parts["llm_model"],
        "static_only": static_only,
        "static_findings": sorted_static,
        "llm_findings": sorted_llm,
        "agent_results": agent_results,
        "metrics": metrics,
        "limitations": limitations,
    }
    if parts["generated_at"] is not None:
        kwargs["generated_at"] = parts["generated_at"]

    return ReviewReport(**kwargs)
