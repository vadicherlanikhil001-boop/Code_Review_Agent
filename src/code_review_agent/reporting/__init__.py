"""Centralized finding aggregation and Markdown/JSON report formatters."""

from code_review_agent.reporting.aggregator import (
    SEVERITY_RANK,
    aggregate_report,
    build_metrics,
    deduplicate_findings,
    sort_findings,
)
from code_review_agent.reporting.formatter import (
    build_json_report_dict,
    format_json_report,
    format_markdown_report,
)
from code_review_agent.reporting.project_formatter import (
    build_project_json_report_dict,
    format_project_json_report,
    format_project_markdown_report,
)

__all__ = [
    "SEVERITY_RANK",
    "aggregate_report",
    "build_json_report_dict",
    "build_metrics",
    "build_project_json_report_dict",
    "deduplicate_findings",
    "format_json_report",
    "format_markdown_report",
    "format_project_json_report",
    "format_project_markdown_report",
    "sort_findings",
]
