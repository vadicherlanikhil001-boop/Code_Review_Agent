"""Sequential project-wide review runner reusing the single-file LangGraph workflow.

Resolves and health-checks the configured LLM provider once upfront so that:
- When available (e.g. local Ollama running), every file receives full
  static + LLM multi-agent review.
- When unavailable, every file cleanly falls back to static-only analysis
  without incurring repeated connection timeouts.
"""

from __future__ import annotations

import time
import uuid
from collections import Counter
from collections.abc import Callable

from code_review_agent.agents import LLMClientProtocol
from code_review_agent.config import Settings
from code_review_agent.exceptions import format_exception_detail
from code_review_agent.graph.workflow import _resolve_llm_client, run_review_workflow
from code_review_agent.logging_config import get_logger
from code_review_agent.reporting.aggregator import aggregate_report
from code_review_agent.schemas import (
    Category,
    FileReviewEntry,
    FileReviewStatus,
    Finding,
    FindingSource,
    ProjectReviewMetrics,
    ProjectReviewReport,
    Severity,
)
from code_review_agent.tools.project_loader import ProjectLoadResult

logger = get_logger("graph.project_runner")

ProgressCallback = Callable[[int, int, str], None]


class _CheckedLLMClient:
    """Wraps an already health-checked LLM client so per-file workflows skip re-probing."""

    def __init__(self, inner: LLMClientProtocol) -> None:
        self._inner = inner

    @property
    def provider_name(self) -> str:
        return self._inner.provider_name

    @property
    def model_name(self) -> str:
        return self._inner.model_name

    def invoke_structured(self, *, system_prompt: str, user_prompt: str):  # type: ignore[no-untyped-def]
        return self._inner.invoke_structured(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )


def run_project_review(
    load_result: ProjectLoadResult,
    *,
    settings: Settings | None = None,
    llm_client: LLMClientProtocol | None = None,
    progress_callback: ProgressCallback | None = None,
) -> ProjectReviewReport:
    """Execute the sequential review workflow across all loaded Python files."""
    started = time.perf_counter()
    active_settings = settings if settings is not None else Settings()

    # Probe LLM once upfront so folder scans don't repeat timeouts on every file.
    active_client, llm_available, provider_name, model_name, llm_note = _resolve_llm_client(
        active_settings,
        llm_client,
    )
    per_file_client: LLMClientProtocol | None = (
        _CheckedLLMClient(active_client) if (llm_available and active_client is not None) else None
    )
    per_file_settings = (
        active_settings
        if llm_available
        else active_settings.model_copy(update={"enable_llm": False})
    )

    file_entries: list[FileReviewEntry] = []
    limitations: list[str] = []
    if llm_note:
        limitations.append(llm_note)

    total_files = len(load_result.files)
    if total_files == 0:
        limitations.append("No eligible Python (.py) files were found to review.")

    for index, code_input in enumerate(load_result.files, start=1):
        if progress_callback is not None:
            progress_callback(index, total_files, code_input.filename)

        file_started = time.perf_counter()
        try:
            state = run_review_workflow(
                code_input,
                settings=per_file_settings,
                llm_client=per_file_client,
            )
            report = aggregate_report(state)
            raw_errors = state.get("tool_errors")
            tool_errors = (
                {str(k): str(v) for k, v in raw_errors.items()}
                if isinstance(raw_errors, dict)
                else {}
            )
            file_duration = round((time.perf_counter() - file_started) * 1000.0, 2)
            file_status: FileReviewStatus = "static_only" if report.static_only else "completed"
            file_entries.append(
                FileReviewEntry(
                    relative_path=code_input.filename,
                    status=file_status,
                    report=report,
                    tool_errors=tool_errors,
                    duration_ms=file_duration,
                )
            )
        except Exception as exc:
            err_msg = format_exception_detail(exc)
            file_duration = round((time.perf_counter() - file_started) * 1000.0, 2)
            logger.error("Project review failed for %s: %s", code_input.filename, err_msg)
            file_entries.append(
                FileReviewEntry(
                    relative_path=code_input.filename,
                    status="failed",
                    duration_ms=file_duration,
                    error=err_msg,
                )
            )
            limitations.append(f"File review failed ({code_input.filename}): {err_msg}")

    all_findings: list[Finding] = []
    total_lines = 0
    total_static = 0
    total_llm = 0
    total_rejected = 0
    completed_llm_files = 0
    static_only_files = 0
    failed_files = 0

    for entry in file_entries:
        if entry.status == "failed" or entry.report is None:
            failed_files += 1
            continue
        if entry.status == "completed":
            completed_llm_files += 1
        else:
            static_only_files += 1
        rep = entry.report
        total_lines += rep.metrics.line_count
        total_static += rep.metrics.static_finding_count
        total_llm += rep.metrics.llm_finding_count
        total_rejected += rep.metrics.rejected_llm_findings_count
        all_findings.extend(rep.static_findings)
        all_findings.extend(rep.llm_findings)

    severity_counts: dict[Severity, int] = dict(Counter(f.severity for f in all_findings))
    category_counts: dict[Category, int] = dict(Counter(f.category for f in all_findings))
    source_counts: dict[FindingSource, int] = dict(Counter(f.source for f in all_findings))

    metrics = ProjectReviewMetrics(
        files_discovered=total_files + len(load_result.skipped_files),
        files_reviewed=completed_llm_files + static_only_files,
        files_completed_with_llm=completed_llm_files,
        files_static_only=static_only_files,
        files_failed=failed_files,
        files_skipped=len(load_result.skipped_files),
        total_lines=total_lines,
        total_static_findings=total_static,
        total_llm_findings=total_llm,
        total_findings=total_static + total_llm,
        total_rejected_llm_findings=total_rejected,
        counts_by_severity=severity_counts,
        counts_by_category=category_counts,
        counts_by_source=source_counts,
    )

    total_duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
    project_report = ProjectReviewReport(
        project_report_id=f"project-{uuid.uuid4().hex[:12]}",
        project_name=load_result.project_name,
        input_mode=load_result.input_mode,
        execution_mode="sequential",
        llm_provider=provider_name,
        llm_model=model_name,
        static_only=completed_llm_files == 0,
        file_entries=file_entries,
        skipped_files=list(load_result.skipped_files),
        metrics=metrics,
        limitations=list(dict.fromkeys(limitations)),
        total_duration_ms=total_duration_ms,
    )
    logger.info(
        "Project review complete for %s in %.2f ms: files=%d (llm=%d, static_only=%d, failed=%d), "
        "static=%d, llm=%d",
        project_report.project_name,
        total_duration_ms,
        total_files,
        completed_llm_files,
        static_only_files,
        failed_files,
        total_static,
        total_llm,
    )
    return project_report
