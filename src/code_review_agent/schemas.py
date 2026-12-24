"""Evidence-backed Pydantic schemas for the AI Code Review Agent.

All findings strictly separate deterministic static-analysis output from
LLM-generated output and require supporting evidence. Metrics report only
objective, measurable counts without arbitrary quality scores.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Severity = Literal["critical", "high", "medium", "low", "info"]
Category = Literal["debug", "security", "quality", "performance"]
AgentName = Literal["debug", "security", "quality", "performance"]
AgentStatus = Literal["completed", "static_only", "skipped", "failed"]
FindingOrigin = Literal["static", "llm"]
FindingSource = Literal["ruff", "bandit", "ast", "ollama", "anthropic"]
ConfidenceLevel = Literal["high", "medium", "low"]

ALL_AGENTS: tuple[AgentName, ...] = ("debug", "security", "quality", "performance")
ALL_SEVERITIES: tuple[Severity, ...] = ("critical", "high", "medium", "low", "info")
ALL_CATEGORIES: tuple[Category, ...] = ("debug", "security", "quality", "performance")
STATIC_SOURCES: frozenset[FindingSource] = frozenset({"ruff", "bandit", "ast"})
LLM_SOURCES: frozenset[FindingSource] = frozenset({"ollama", "anthropic"})


def _strip_non_empty(value: str, field_name: str) -> str:
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{field_name} must not be empty")
    return stripped


class Evidence(BaseModel):
    """Supporting evidence required for every finding."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    detail: str
    excerpt: str | None = None
    rule_id: str | None = None
    raw_reference: str | None = None

    @field_validator("detail")
    @classmethod
    def validate_detail(cls, value: str) -> str:
        return _strip_non_empty(value, "evidence.detail")

    @field_validator("excerpt", "rule_id", "raw_reference")
    @classmethod
    def normalize_optional(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        return stripped or None

    @model_validator(mode="after")
    def require_anchor(self) -> Evidence:
        if not any((self.excerpt, self.rule_id, self.raw_reference)):
            raise ValueError(
                "evidence must include at least one of: excerpt, rule_id, or raw_reference"
            )
        return self


class Finding(BaseModel):
    """A single validated code review finding with origin, source, and evidence."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    origin: FindingOrigin
    source: FindingSource
    category: Category
    severity: Severity
    title: str
    description: str
    recommendation: str
    line_start: int | None = Field(default=None, ge=1)
    line_end: int | None = Field(default=None, ge=1)
    evidence: Evidence
    confidence: ConfidenceLevel | None = None

    @field_validator("id", "title", "description", "recommendation")
    @classmethod
    def validate_non_empty_text(cls, value: str, info) -> str:  # type: ignore[no-untyped-def]
        return _strip_non_empty(value, info.field_name)

    @model_validator(mode="after")
    def validate_consistency(self) -> Finding:
        if (
            self.line_start is not None
            and self.line_end is not None
            and self.line_end < self.line_start
        ):
            raise ValueError("line_end must be greater than or equal to line_start")

        if self.origin == "static" and self.source not in STATIC_SOURCES:
            allowed = sorted(STATIC_SOURCES)
            raise ValueError(
                f"Static finding source must be one of {allowed}, got {self.source!r}"
            )
        if self.origin == "llm" and self.source not in LLM_SOURCES:
            allowed = sorted(LLM_SOURCES)
            raise ValueError(
                f"LLM finding source must be one of {allowed}, got {self.source!r}"
            )
        return self


class RawLLMFinding(BaseModel):
    """Structured finding schema requested from an LLM before evidence verification."""

    model_config = ConfigDict(extra="ignore")

    severity: Severity
    title: str
    description: str
    recommendation: str
    line_start: int | None = Field(default=None, ge=1)
    line_end: int | None = Field(default=None, ge=1)
    evidence_excerpt: str | None = None
    evidence_detail: str = ""
    confidence: ConfidenceLevel = "medium"


class LLMReviewResponse(BaseModel):
    """Structured response payload expected from an LLM provider."""

    model_config = ConfigDict(extra="ignore")

    summary: str = ""
    findings: list[RawLLMFinding] = Field(default_factory=list)


class CodeInput(BaseModel):
    """Validated Python source code submission."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    filename: str = "submission.py"
    source_code: str

    @field_validator("filename")
    @classmethod
    def validate_python_filename(cls, value: str) -> str:
        stripped = _strip_non_empty(value, "filename")
        if not stripped.lower().endswith(".py"):
            raise ValueError("Only Python (.py) filenames are supported")
        return stripped

    @field_validator("source_code")
    @classmethod
    def validate_source_code(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("source_code must not be empty or whitespace only")
        return value

    @property
    def line_count(self) -> int:
        return len(self.source_code.splitlines())


class AgentResult(BaseModel):
    """Output produced by a single specialist review agent."""

    model_config = ConfigDict(extra="forbid")

    agent_name: AgentName
    status: AgentStatus
    summary: str = ""
    static_findings: list[Finding] = Field(default_factory=list)
    llm_findings: list[Finding] = Field(default_factory=list)
    llm_used: bool = False
    llm_provider: str | None = None
    llm_model: str | None = None
    rejected_llm_findings_count: int = Field(default=0, ge=0)
    error: str | None = None
    notes: list[str] = Field(default_factory=list)
    duration_ms: float = Field(default=0.0, ge=0.0)

    @model_validator(mode="after")
    def validate_finding_separation(self) -> AgentResult:
        for finding in self.static_findings:
            if finding.origin != "static":
                raise ValueError(
                    f"Non-static finding {finding.id!r} placed in static_findings"
                )
        for finding in self.llm_findings:
            if finding.origin != "llm":
                raise ValueError(f"Non-LLM finding {finding.id!r} placed in llm_findings")
        return self


class ReviewMetrics(BaseModel):
    """Objective, measurable summary metrics (no arbitrary quality score)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    line_count: int = Field(ge=0)
    syntax_valid: bool | None = None
    static_finding_count: int = Field(ge=0)
    llm_finding_count: int = Field(ge=0)
    total_finding_count: int = Field(ge=0)
    rejected_llm_findings_count: int = Field(default=0, ge=0)
    counts_by_severity: dict[Severity, int] = Field(default_factory=dict)
    counts_by_category: dict[Category, int] = Field(default_factory=dict)
    counts_by_source: dict[FindingSource, int] = Field(default_factory=dict)
    agent_statuses: dict[AgentName, AgentStatus] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_totals(self) -> ReviewMetrics:
        expected = self.static_finding_count + self.llm_finding_count
        if self.total_finding_count != expected:
            raise ValueError(
                f"total_finding_count ({self.total_finding_count}) must equal "
                f"static_finding_count + llm_finding_count ({expected})"
            )
        return self


class ReviewReport(BaseModel):
    """Centralized review report with static and LLM findings strictly separated."""

    model_config = ConfigDict(extra="forbid")

    report_id: str
    generated_at: datetime = Field(default_factory=lambda: datetime.now(tz=UTC))
    filename: str
    language: Literal["python"] = "python"
    execution_mode: Literal["sequential"] = "sequential"
    llm_provider: str | None = None
    llm_model: str | None = None
    static_only: bool
    static_findings: list[Finding] = Field(default_factory=list)
    llm_findings: list[Finding] = Field(default_factory=list)
    agent_results: list[AgentResult] = Field(default_factory=list)
    metrics: ReviewMetrics
    limitations: list[str] = Field(default_factory=list)

    @field_validator("report_id", "filename")
    @classmethod
    def validate_identifiers(cls, value: str, info) -> str:  # type: ignore[no-untyped-def]
        return _strip_non_empty(value, info.field_name)

    @model_validator(mode="after")
    def validate_finding_separation(self) -> ReviewReport:
        for finding in self.static_findings:
            if finding.origin != "static":
                raise ValueError(
                    f"Non-static finding {finding.id!r} placed in report.static_findings"
                )
        for finding in self.llm_findings:
            if finding.origin != "llm":
                raise ValueError(f"Non-LLM finding {finding.id!r} placed in report.llm_findings")
        return self


ProjectInputMode = Literal["folder", "multi_file", "zip"]
FileReviewStatus = Literal["completed", "static_only", "failed"]


class SkippedFile(BaseModel):
    """Record of a file excluded or skipped during project loading."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    path: str
    reason: str


class FileReviewEntry(BaseModel):
    """Per-file outcome inside a project-wide code review."""

    model_config = ConfigDict(extra="forbid")

    relative_path: str
    status: FileReviewStatus
    report: ReviewReport | None = None
    tool_errors: dict[str, str] = Field(default_factory=dict)
    duration_ms: float = Field(default=0.0, ge=0.0)
    error: str | None = None


class ProjectReviewMetrics(BaseModel):
    """Objective project-level counts (no arbitrary overall quality score)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    files_discovered: int = Field(ge=0)
    files_reviewed: int = Field(ge=0)
    files_completed_with_llm: int = Field(ge=0)
    files_static_only: int = Field(ge=0)
    files_failed: int = Field(ge=0)
    files_skipped: int = Field(ge=0)
    total_lines: int = Field(ge=0)
    total_static_findings: int = Field(ge=0)
    total_llm_findings: int = Field(ge=0)
    total_findings: int = Field(ge=0)
    total_rejected_llm_findings: int = Field(default=0, ge=0)
    counts_by_severity: dict[Severity, int] = Field(default_factory=dict)
    counts_by_category: dict[Category, int] = Field(default_factory=dict)
    counts_by_source: dict[FindingSource, int] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_totals(self) -> ProjectReviewMetrics:
        expected = self.total_static_findings + self.total_llm_findings
        if self.total_findings != expected:
            raise ValueError(
                f"total_findings ({self.total_findings}) must equal "
                f"total_static_findings + total_llm_findings ({expected})"
            )
        return self


class ProjectReviewReport(BaseModel):
    """Aggregated multi-file / folder review report with strict origin separation."""

    model_config = ConfigDict(extra="forbid")

    project_report_id: str
    generated_at: datetime = Field(default_factory=lambda: datetime.now(tz=UTC))
    project_name: str
    input_mode: ProjectInputMode
    execution_mode: Literal["sequential"] = "sequential"
    llm_provider: str | None = None
    llm_model: str | None = None
    static_only: bool
    file_entries: list[FileReviewEntry] = Field(default_factory=list)
    skipped_files: list[SkippedFile] = Field(default_factory=list)
    metrics: ProjectReviewMetrics
    limitations: list[str] = Field(default_factory=list)
    total_duration_ms: float = Field(default=0.0, ge=0.0)
