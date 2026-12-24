"""Streamlit presentation components for aggregated code review results."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import streamlit as st

from code_review_agent.reporting import (
    SEVERITY_RANK,
    aggregate_report,
    format_json_report,
    format_markdown_report,
    format_project_json_report,
    format_project_markdown_report,
)
from code_review_agent.schemas import Finding, ProjectReviewReport, ReviewReport

_SEVERITY_EMOJI: dict[str, str] = {
    "critical": "🔴",
    "high": "🟠",
    "medium": "🟡",
    "low": "🔵",
    "info": "⚪",
}


def prepare_report_downloads(workflow_state: Mapping[str, Any]) -> tuple[str, str]:
    """Generate Markdown and JSON download payloads using Phase 6 formatters."""
    markdown_content = format_markdown_report(workflow_state)
    json_content = format_json_report(workflow_state)
    return markdown_content, json_content


def prepare_project_report_downloads(project_report: ProjectReviewReport) -> tuple[str, str]:
    """Generate project-wide Markdown and JSON download payloads."""
    return (
        format_project_markdown_report(project_report),
        format_project_json_report(project_report),
    )


def filter_findings(
    findings: list[Finding],
    *,
    severities: list[str] | None = None,
    sources: list[str] | None = None,
) -> list[Finding]:
    """Filter findings by selected severity levels and sources."""
    allowed_sev = set(severities) if severities else None
    allowed_src = set(sources) if sources else None

    result: list[Finding] = []
    for finding in findings:
        if allowed_sev is not None and finding.severity not in allowed_sev:
            continue
        if allowed_src is not None and finding.source not in allowed_src:
            continue
        result.append(finding)
    return result


def _format_lines(finding: Finding) -> str:
    if finding.line_start is None:
        return "N/A"
    if finding.line_end is None or finding.line_end == finding.line_start:
        return str(finding.line_start)
    return f"{finding.line_start}-{finding.line_end}"


def _render_finding_card(finding: Finding) -> None:
    badge = _SEVERITY_EMOJI.get(finding.severity, "⚪")
    rule = finding.evidence.rule_id or "N/A"
    lines_label = _format_lines(finding)
    header = (
        f"{badge} [{finding.severity.upper()}] {finding.title} "
        f"— {finding.source} ({rule}) | Line {lines_label}"
    )

    with st.expander(header, expanded=finding.severity in {"critical", "high"}):
        col1, col2, col3, col4 = st.columns(4)
        col1.markdown(f"**Origin:** `{finding.origin}`")
        col2.markdown(f"**Source:** `{finding.source}`")
        col3.markdown(f"**Category:** `{finding.category}`")
        col4.markdown(f"**Confidence:** `{finding.confidence or 'unspecified'}`")

        st.markdown(f"**Description:** {finding.description}")
        st.markdown(f"**Recommendation:** {finding.recommendation}")
        st.markdown(f"**Evidence Detail:** {finding.evidence.detail}")
        if finding.evidence.rule_id:
            st.markdown(f"**Rule ID:** `{finding.evidence.rule_id}`")
        if finding.evidence.raw_reference:
            st.markdown(f"**Reference:** `{finding.evidence.raw_reference}`")
        if finding.evidence.excerpt:
            st.caption("Supporting code excerpt:")
            st.code(finding.evidence.excerpt, language="python")


def _render_findings_list(findings: list[Finding], *, key_prefix: str, empty_message: str) -> None:
    if not findings:
        st.info(empty_message)
        return

    available_severities = list(dict.fromkeys(f.severity for f in findings))
    available_sources = list(dict.fromkeys(f.source for f in findings))

    fcol1, fcol2 = st.columns(2)
    selected_severities = fcol1.multiselect(
        "Filter by severity",
        options=available_severities,
        default=available_severities,
        key=f"{key_prefix}_sev_filter",
    )
    selected_sources = fcol2.multiselect(
        "Filter by source",
        options=available_sources,
        default=available_sources,
        key=f"{key_prefix}_src_filter",
    )

    filtered = filter_findings(
        findings,
        severities=selected_severities,
        sources=selected_sources,
    )
    if not filtered:
        st.warning("No findings match the active filters.")
        return

    st.caption(f"Showing {len(filtered)} of {len(findings)} finding(s), sorted by severity.")
    for finding in filtered:
        _render_finding_card(finding)


def _render_summary_tab(
    report: ReviewReport,
    *,
    tool_errors: Mapping[str, str],
    duration_ms: float,
) -> None:
    metrics = report.metrics
    syntax_text = (
        "Valid"
        if metrics.syntax_valid is True
        else "Invalid"
        if metrics.syntax_valid is False
        else "Not evaluated"
    )

    st.markdown(
        "\n".join(
            [
                f"- **Report ID:** `{report.report_id}`",
                f"- **File:** `{report.filename}`",
                f"- **Execution Mode:** `{report.execution_mode}` (`{report.language}`)",
                f"- **Review Mode:** `{'static-only' if report.static_only else 'static + LLM'}`",
                f"- **LLM Provider / Model:** `{report.llm_provider or 'none'}` / "
                f"`{report.llm_model or 'none'}`",
                f"- **Syntax Valid (AST):** `{syntax_text}`",
                f"- **Total Duration:** `{duration_ms:.2f} ms`",
            ]
        )
    )

    st.subheader("Breakdown Counts")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**By Severity**")
        if metrics.counts_by_severity:
            st.json(metrics.counts_by_severity)
        else:
            st.caption("None")
    with c2:
        st.markdown("**By Category**")
        if metrics.counts_by_category:
            st.json(metrics.counts_by_category)
        else:
            st.caption("None")
    with c3:
        st.markdown("**By Source**")
        if metrics.counts_by_source:
            st.json(metrics.counts_by_source)
        else:
            st.caption("None")

    if tool_errors:
        st.subheader("Tool Errors")
        for tool_name, err_msg in tool_errors.items():
            st.error(f"**{tool_name}:** {err_msg}")

    if report.limitations:
        st.subheader("Limitations & Notes")
        for item in report.limitations:
            st.markdown(f"- {item}")


def _render_execution_tab(report: ReviewReport, *, tool_errors: Mapping[str, str]) -> None:
    if report.agent_results:
        rows = [
            {
                "Agent": res.agent_name,
                "Status": res.status,
                "Duration (ms)": round(res.duration_ms, 2),
                "Static Findings": len(res.static_findings),
                "LLM Findings": len(res.llm_findings),
                "Rejected LLM": res.rejected_llm_findings_count,
                "Summary / Error": res.error or res.summary or "—",
            }
            for res in report.agent_results
        ]
        st.dataframe(rows, width="stretch", hide_index=True)

        for res in report.agent_results:
            if res.notes:
                with st.expander(f"{res.agent_name.capitalize()} agent notes"):
                    for note in res.notes:
                        st.markdown(f"- {note}")
    else:
        st.info("No per-agent execution details available.")

    if tool_errors:
        st.subheader("Tool Errors")
        for tool_name, err_msg in tool_errors.items():
            st.error(f"**{tool_name}:** {err_msg}")


def render_results(workflow_state: Mapping[str, Any]) -> None:
    """Render aggregated metrics, separated findings, execution details, and downloads."""
    report = aggregate_report(workflow_state)
    raw_errors = workflow_state.get("tool_errors")
    tool_errors: dict[str, str] = (
        {str(k): str(v) for k, v in raw_errors.items()}
        if isinstance(raw_errors, Mapping)
        else {}
    )
    raw_duration = workflow_state.get("total_duration_ms")
    duration_ms = (
        float(raw_duration)
        if isinstance(raw_duration, (int, float))
        else sum(res.duration_ms for res in report.agent_results)
    )

    st.divider()
    st.header("Review Results")

    if report.static_only:
        st.warning(
            "**Static-Only Fallback Active:** LLM analysis did not run for this review. "
            "Findings shown are solely from deterministic static-analysis tools."
        )

    metrics = report.metrics
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Lines", metrics.line_count)
    m2.metric("Static Findings", metrics.static_finding_count)
    m3.metric("LLM Findings", metrics.llm_finding_count)
    m4.metric("Total Findings", metrics.total_finding_count)
    m5.metric("Rejected LLM", metrics.rejected_llm_findings_count)
    st.caption(
        "Objective counts only — no arbitrary overall quality score is computed."
    )

    markdown_payload, json_payload = prepare_report_downloads(workflow_state)
    stem = report.filename[:-3] if report.filename.lower().endswith(".py") else report.filename
    d1, d2 = st.columns(2)
    d1.download_button(
        label="Download Markdown Report",
        data=markdown_payload,
        file_name=f"{stem}_review_report.md",
        mime="text/markdown",
        width="stretch",
        key="download_markdown_report",
    )
    d2.download_button(
        label="Download JSON Report",
        data=json_payload,
        file_name=f"{stem}_review_report.json",
        mime="application/json",
        width="stretch",
        key="download_json_report",
    )

    tab_summary, tab_static, tab_llm, tab_execution = st.tabs(
        [
            "Summary",
            f"Static Findings ({metrics.static_finding_count})",
            f"LLM Findings ({metrics.llm_finding_count})",
            "Execution Details",
        ]
    )

    with tab_summary:
        _render_summary_tab(report, tool_errors=tool_errors, duration_ms=duration_ms)

    with tab_static:
        _render_findings_list(
            report.static_findings,
            key_prefix="static",
            empty_message="No deterministic static-analysis findings were reported.",
        )

    with tab_llm:
        empty_llm_msg = (
            "LLM analysis did not run (static-only mode). Configure/start Ollama to enable "
            "LLM review findings."
            if report.static_only
            else "No verified LLM review findings were reported."
        )
        _render_findings_list(
            report.llm_findings,
            key_prefix="llm",
            empty_message=empty_llm_msg,
        )

    with tab_execution:
        _render_execution_tab(report, tool_errors=tool_errors)


def render_project_results(project_report: ProjectReviewReport) -> None:
    """Render aggregated multi-file / folder review results and project downloads."""
    st.divider()
    st.header(f"Project Review Results: `{project_report.project_name}`")

    if project_report.static_only:
        st.warning(
            "**Static-Only Fallback Active:** LLM analysis did not run for this project scan. "
            "Findings shown are solely from deterministic static-analysis tools."
        )
    else:
        st.success(
            f"**LLM Analysis Active:** `{project_report.llm_provider or 'llm'}` / "
            f"`{project_report.llm_model or 'configured model'}` "
            f"({project_report.metrics.files_completed_with_llm} file(s) reviewed with LLM)."
        )

    metrics = project_report.metrics
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Files Reviewed", metrics.files_reviewed)
    m2.metric("With LLM", metrics.files_completed_with_llm)
    m3.metric("Static Findings", metrics.total_static_findings)
    m4.metric("LLM Findings", metrics.total_llm_findings)
    m5.metric("Failed", metrics.files_failed)
    m6.metric("Skipped", metrics.files_skipped)
    st.caption("Objective counts only — no arbitrary overall quality score is computed.")

    md_payload, json_payload = prepare_project_report_downloads(project_report)
    safe_stem = project_report.project_name.replace(" ", "_").replace("/", "_").replace("\\", "_")
    d1, d2 = st.columns(2)
    d1.download_button(
        label="Download Project Markdown Report",
        data=md_payload,
        file_name=f"{safe_stem}_project_review.md",
        mime="text/markdown",
        width="stretch",
        key="download_project_markdown",
    )
    d2.download_button(
        label="Download Project JSON Report",
        data=json_payload,
        file_name=f"{safe_stem}_project_review.json",
        mime="application/json",
        width="stretch",
        key="download_project_json",
    )

    tab_overview, tab_static, tab_llm, tab_file, tab_skipped = st.tabs(
        [
            "Project Overview",
            f"All Static ({metrics.total_static_findings})",
            f"All LLM ({metrics.total_llm_findings})",
            "Inspect File",
            f"Skipped & Errors ({metrics.files_skipped + metrics.files_failed})",
        ]
    )

    with tab_overview:
        st.markdown(
            "\n".join(
                [
                    f"- **Project Report ID:** `{project_report.project_report_id}`",
                    f"- **Input Mode:** `{project_report.input_mode}`",
                    f"- **Execution Mode:** `{project_report.execution_mode}`",
                    f"- **Total Lines Scanned:** `{metrics.total_lines}`",
                    f"- **Rejected Unverified LLM Findings:** "
                    f"`{metrics.total_rejected_llm_findings}`",
                    f"- **Total Duration:** `{project_report.total_duration_ms:.2f} ms`",
                ]
            )
        )

        if project_report.file_entries:
            st.subheader("Per-File Summary")
            rows = []
            for entry in project_report.file_entries:
                rep = entry.report
                high_crit = (
                    sum(
                        1
                        for f in (rep.static_findings + rep.llm_findings)
                        if f.severity in {"critical", "high"}
                    )
                    if rep is not None
                    else 0
                )
                rows.append(
                    {
                        "File": entry.relative_path,
                        "Status": entry.status,
                        "High / Critical": high_crit,
                        "Static": rep.metrics.static_finding_count if rep else 0,
                        "LLM": rep.metrics.llm_finding_count if rep else 0,
                        "Rejected LLM": rep.metrics.rejected_llm_findings_count if rep else 0,
                        "Duration (ms)": round(entry.duration_ms, 2),
                    }
                )
            rows.sort(
                key=lambda r: (
                    -int(r["High / Critical"]),
                    -(int(r["Static"]) + int(r["LLM"])),
                    str(r["File"]),
                )
            )
            st.dataframe(rows, width="stretch", hide_index=True)

        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**By Severity**")
            if metrics.counts_by_severity:
                st.json(metrics.counts_by_severity)
            else:
                st.caption("None")
        with c2:
            st.markdown("**By Category**")
            if metrics.counts_by_category:
                st.json(metrics.counts_by_category)
            else:
                st.caption("None")
        with c3:
            st.markdown("**By Source**")
            if metrics.counts_by_source:
                st.json(metrics.counts_by_source)
            else:
                st.caption("None")

        if project_report.limitations:
            st.subheader("Limitations & Notes")
            for item in project_report.limitations:
                st.markdown(f"- {item}")

    def _render_project_findings_pool(origin: str) -> None:
        items: list[tuple[str, Finding]] = []
        for entry in project_report.file_entries:
            if entry.report is None:
                continue
            pool = (
                entry.report.static_findings
                if origin == "static"
                else entry.report.llm_findings
            )
            items.extend((entry.relative_path, finding) for finding in pool)

        if not items:
            msg = (
                "No static-analysis findings reported across the project."
                if origin == "static"
                else (
                    "LLM analysis did not run (static-only mode). Start Ollama and refresh "
                    "status to run LLM folder reviews."
                    if project_report.static_only
                    else "No verified LLM findings reported across the project."
                )
            )
            st.info(msg)
            return

        available_sev = list(dict.fromkeys(f.severity for _, f in items))
        available_files = list(dict.fromkeys(path for path, _ in items))
        fc1, fc2 = st.columns(2)
        sel_sev = fc1.multiselect(
            "Filter by severity",
            options=available_sev,
            default=available_sev,
            key=f"proj_{origin}_sev_filter",
        )
        sel_files = fc2.multiselect(
            "Filter by file",
            options=available_files,
            default=[],
            placeholder="All files",
            key=f"proj_{origin}_file_filter",
        )
        filtered = [
            (path, f)
            for path, f in items
            if (not sel_sev or f.severity in sel_sev) and (not sel_files or path in sel_files)
        ]
        filtered.sort(
            key=lambda pair: (
                SEVERITY_RANK.get(pair[1].severity, 99),
                pair[0],
                pair[1].line_start if pair[1].line_start is not None else 10**9,
            )
        )
        if not filtered:
            st.warning("No findings match the active filters.")
            return

        st.caption(f"Showing {len(filtered)} of {len(items)} finding(s).")
        for rel_path, finding in filtered:
            badge = _SEVERITY_EMOJI.get(finding.severity, "⚪")
            rule = finding.evidence.rule_id or "N/A"
            lines_label = _format_lines(finding)
            header = (
                f"{badge} [{finding.severity.upper()}] {rel_path}:{lines_label} — "
                f"{finding.title} ({finding.source}:{rule})"
            )
            with st.expander(header, expanded=finding.severity in {"critical", "high"}):
                c1, c2, c3, c4 = st.columns(4)
                c1.markdown(f"**File:** `{rel_path}`")
                c2.markdown(f"**Source:** `{finding.source}`")
                c3.markdown(f"**Category:** `{finding.category}`")
                c4.markdown(f"**Confidence:** `{finding.confidence or 'unspecified'}`")
                st.markdown(f"**Description:** {finding.description}")
                st.markdown(f"**Recommendation:** {finding.recommendation}")
                st.markdown(f"**Evidence Detail:** {finding.evidence.detail}")
                if finding.evidence.excerpt:
                    st.code(finding.evidence.excerpt, language="python")

    with tab_static:
        _render_project_findings_pool("static")

    with tab_llm:
        _render_project_findings_pool("llm")

    with tab_file:
        reviewed = [e for e in project_report.file_entries if e.report is not None]
        if not reviewed:
            st.info("No reviewed files available to inspect.")
        else:
            selected_path = st.selectbox(
                "Select a file to inspect its full report",
                options=[e.relative_path for e in reviewed],
                key="proj_inspect_file_select",
            )
            selected_entry = next(e for e in reviewed if e.relative_path == selected_path)
            assert selected_entry.report is not None
            rep = selected_entry.report
            st.markdown(
                f"**Status:** `{selected_entry.status}` | "
                f"**Lines:** `{rep.metrics.line_count}` | "
                f"**Static:** `{rep.metrics.static_finding_count}` | "
                f"**LLM:** `{rep.metrics.llm_finding_count}` | "
                f"**Duration:** `{selected_entry.duration_ms:.2f} ms`"
            )
            st.markdown("#### Static Findings")
            _render_findings_list(
                rep.static_findings,
                key_prefix=f"inspect_static_{selected_path}",
                empty_message="No static findings for this file.",
            )
            st.markdown("#### LLM Findings")
            _render_findings_list(
                rep.llm_findings,
                key_prefix=f"inspect_llm_{selected_path}",
                empty_message="No verified LLM findings for this file.",
            )

    with tab_skipped:
        failed_entries = [e for e in project_report.file_entries if e.status == "failed"]
        if failed_entries:
            st.subheader("Failed Files")
            for entry in failed_entries:
                st.error(f"**`{entry.relative_path}`:** {entry.error or 'Unknown error'}")

        if project_report.skipped_files:
            st.subheader("Skipped Files & Directories")
            st.dataframe(
                [{"Path": s.path, "Reason": s.reason} for s in project_report.skipped_files],
                width="stretch",
                hide_index=True,
            )
        elif not failed_entries:
            st.info("No files were skipped or failed.")
