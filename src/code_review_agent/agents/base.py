"""Shared execution, evidence verification, and failure-isolation helpers for agents.

Specialist agents remain decoupled from concrete LLM provider implementations
via ``LLMClientProtocol``. Every agent runs deterministic static checks first,
verifies LLM findings strictly against the submitted Python source, and returns
a structured ``AgentResult`` without propagating unhandled failures.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from pydantic import ValidationError

from code_review_agent.config import Settings
from code_review_agent.exceptions import (
    CodeReviewError,
    LLMProviderError,
    LLMUnavailableError,
    format_exception_detail,
)
from code_review_agent.logging_config import get_logger
from code_review_agent.schemas import (
    LLM_SOURCES,
    AgentName,
    AgentResult,
    Category,
    CodeInput,
    Evidence,
    Finding,
    FindingSource,
    LLMReviewResponse,
    RawLLMFinding,
)
from code_review_agent.tools.safe_file import extract_excerpt

logger = get_logger("agents.base")


@runtime_checkable
class LLMClientProtocol(Protocol):
    """Minimal provider-agnostic contract injected into specialist agents."""

    @property
    def provider_name(self) -> str: ...

    @property
    def model_name(self) -> str: ...

    def invoke_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> LLMReviewResponse | dict[str, object] | str: ...


@dataclass
class StaticStageOutput:
    """Intermediate container returned by an agent's deterministic static stage."""

    findings: list[Finding] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    extra_metrics_text: str | None = None
    had_error: bool = False
    error_message: str | None = None


def _normalize_whitespace(text: str) -> str:
    return " ".join(text.split())


def add_line_numbers(source_code: str) -> str:
    """Format Python source code with 1-indexed line numbers for LLM prompts."""
    lines = source_code.splitlines()
    width = max(len(str(len(lines))), 1)
    return "\n".join(f"{idx:>{width}} | {line}" for idx, line in enumerate(lines, start=1))


def format_static_findings_for_prompt(findings: list[Finding]) -> str:
    """Render static findings succinctly so LLMs can use them as read-only context."""
    if not findings:
        return "None reported by deterministic static tools for this focus area."

    rows: list[str] = []
    for finding in findings:
        rule = finding.evidence.rule_id or "STATIC"
        line = f"line {finding.line_start}" if finding.line_start is not None else "unknown line"
        rows.append(
            f"- [{finding.source}:{rule}] ({finding.severity}, {line}) {finding.title}"
        )
    return "\n".join(rows)


def _coerce_llm_response(raw: object) -> LLMReviewResponse:
    """Validate an LLM output payload into ``LLMReviewResponse``."""
    if isinstance(raw, LLMReviewResponse):
        return raw
    if isinstance(raw, str):
        parsed = json.loads(raw)
        return LLMReviewResponse.model_validate(parsed)
    if isinstance(raw, dict):
        return LLMReviewResponse.model_validate(raw)
    raise TypeError(
        f"Expected LLMReviewResponse, dict, or JSON string; got {type(raw).__name__}"
    )


def _verify_single_llm_finding(
    raw: RawLLMFinding,
    *,
    lines: list[str],
    source_code: str,
    category: Category,
    source: FindingSource,
    agent_name: AgentName,
) -> tuple[Finding | None, str | None]:
    """Validate one raw LLM finding against the actual submitted Python source."""
    line_count = len(lines)

    title = raw.title.strip()
    description = raw.description.strip()
    recommendation = raw.recommendation.strip()
    evidence_detail = raw.evidence_detail.strip()
    evidence_excerpt = (raw.evidence_excerpt or "").strip()

    if not all((title, description, recommendation)):
        return None, "missing required title, description, or recommendation"
    if not evidence_detail:
        return None, f"finding {title!r} missing evidence_detail"
    if not evidence_excerpt:
        return None, f"finding {title!r} missing evidence_excerpt"

    if raw.line_start is None:
        return None, f"finding {title!r} missing line_start"
    line_start = raw.line_start
    line_end = raw.line_end if raw.line_end is not None else line_start

    if line_start < 1 or line_start > line_count:
        return None, f"finding {title!r} line_start {line_start} out of range (1..{line_count})"
    if line_end < line_start or line_end > line_count:
        return None, (
            f"finding {title!r} line range {line_start}..{line_end} out of range "
            f"(1..{line_count})"
        )

    cited_window = "\n".join(lines[line_start - 1 : line_end])
    norm_excerpt = _normalize_whitespace(evidence_excerpt)
    norm_window = _normalize_whitespace(cited_window)
    if not norm_excerpt or norm_excerpt not in norm_window:
        return (
            None,
            f"finding {title!r} evidence_excerpt does not match lines {line_start}..{line_end}",
        )

    grounded_excerpt = extract_excerpt(source_code, line_start, line_end) or evidence_excerpt
    digest = hashlib.sha1(
        f"{source}:{agent_name}:{line_start}:{line_end}:{title}".encode()
    ).hexdigest()[:8]
    finding_id = f"{source}-{agent_name}-{line_start}-{digest}"

    finding = Finding(
        id=finding_id,
        origin="llm",
        source=source,
        category=category,
        severity=raw.severity,
        title=title,
        description=description,
        recommendation=recommendation,
        line_start=line_start,
        line_end=line_end,
        evidence=Evidence(
            detail=evidence_detail,
            excerpt=grounded_excerpt,
            raw_reference=f"{source}:{agent_name}@lines:{line_start}-{line_end}",
        ),
        confidence=raw.confidence,
    )
    return finding, None


def verify_llm_findings(
    raw_findings: list[RawLLMFinding],
    *,
    source_code: str,
    category: Category,
    source: FindingSource,
    agent_name: AgentName,
) -> tuple[list[Finding], int, list[str]]:
    """Filter raw LLM findings, keeping only items grounded in the submitted code."""
    if source not in LLM_SOURCES:
        raise ValueError(
            f"LLM finding source must be one of {sorted(LLM_SOURCES)}, got {source!r}"
        )

    lines = source_code.splitlines()
    verified: list[Finding] = []
    notes: list[str] = []
    rejected = 0

    for raw in raw_findings:
        finding, reason = _verify_single_llm_finding(
            raw,
            lines=lines,
            source_code=source_code,
            category=category,
            source=source,
            agent_name=agent_name,
        )
        if finding is not None:
            verified.append(finding)
        else:
            rejected += 1
            if reason:
                logger.warning("Agent %s rejected LLM finding: %s", agent_name, reason)
                notes.append(f"Rejected unverified LLM finding: {reason}.")

    return verified, rejected, notes


def _build_default_summary(
    agent_name: AgentName,
    *,
    static_count: int,
    llm_count: int,
    llm_used: bool,
    status: str,
) -> str:
    if status == "failed":
        return f"{agent_name.capitalize()} agent failed (static findings: {static_count})."
    if llm_used:
        return (
            f"{agent_name.capitalize()} review completed: "
            f"{static_count} static finding(s), {llm_count} verified LLM finding(s)."
        )
    return (
        f"{agent_name.capitalize()} static-only review completed: "
        f"{static_count} static finding(s); LLM analysis did not run."
    )


def run_specialist_agent(
    *,
    agent_name: AgentName,
    category: Category,
    code_input: CodeInput,
    settings: Settings | None = None,
    llm_client: LLMClientProtocol | None = None,
    static_runner: Callable[[CodeInput, Settings], StaticStageOutput],
    system_prompt: str,
    user_prompt_builder: Callable[[CodeInput, StaticStageOutput], str],
) -> AgentResult:
    """Execute one specialist agent with strict separation and failure isolation."""
    started = time.perf_counter()
    active_settings = settings if settings is not None else Settings()
    notes: list[str] = []

    def _elapsed_ms() -> float:
        return round((time.perf_counter() - started) * 1000.0, 2)

    # 1. Deterministic static stage (never executes submitted code)
    try:
        static_output = static_runner(code_input, active_settings)
    except (CodeReviewError, Exception) as exc:
        err_msg = format_exception_detail(exc)
        logger.error("Agent %s static stage failed: %s", agent_name, err_msg)
        static_output = StaticStageOutput(
            findings=[],
            notes=[f"Static analysis failed: {err_msg}"],
            had_error=True,
            error_message=err_msg,
        )

    notes.extend(static_output.notes)
    static_findings = static_output.findings

    # 2. Decide whether LLM stage should run
    if not active_settings.enable_llm:
        notes.append("LLM analysis skipped: disabled in settings.")
        status = "failed" if (static_output.had_error and not static_findings) else "static_only"
        return AgentResult(
            agent_name=agent_name,
            status=status,
            summary=_build_default_summary(
                agent_name,
                static_count=len(static_findings),
                llm_count=0,
                llm_used=False,
                status=status,
            ),
            static_findings=static_findings,
            llm_findings=[],
            llm_used=False,
            error=static_output.error_message if status == "failed" else None,
            notes=notes,
            duration_ms=_elapsed_ms(),
        )

    if llm_client is None:
        notes.append("LLM analysis skipped: no LLM provider client available.")
        status = "failed" if (static_output.had_error and not static_findings) else "static_only"
        return AgentResult(
            agent_name=agent_name,
            status=status,
            summary=_build_default_summary(
                agent_name,
                static_count=len(static_findings),
                llm_count=0,
                llm_used=False,
                status=status,
            ),
            static_findings=static_findings,
            llm_findings=[],
            llm_used=False,
            error=static_output.error_message if status == "failed" else None,
            notes=notes,
            duration_ms=_elapsed_ms(),
        )

    # 3. Optional LLM reasoning stage
    provider_name = str(getattr(llm_client, "provider_name", "")).strip().lower()
    model_name = str(getattr(llm_client, "model_name", "")).strip() or None

    try:
        if provider_name not in LLM_SOURCES:
            raise LLMProviderError(
                f"Unsupported LLM provider source: {provider_name!r}",
                provider=provider_name or None,
            )

        user_prompt = user_prompt_builder(code_input, static_output)
        raw_response = llm_client.invoke_structured(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
        parsed = _coerce_llm_response(raw_response)
        llm_findings, rejected_count, verification_notes = verify_llm_findings(
            parsed.findings,
            source_code=code_input.source_code,
            category=category,
            source=provider_name,  # type: ignore[arg-type]
            agent_name=agent_name,
        )
        notes.extend(verification_notes)

        status = "completed"
        summary = parsed.summary.strip() or _build_default_summary(
            agent_name,
            static_count=len(static_findings),
            llm_count=len(llm_findings),
            llm_used=True,
            status=status,
        )
        return AgentResult(
            agent_name=agent_name,
            status=status,
            summary=summary,
            static_findings=static_findings,
            llm_findings=llm_findings,
            llm_used=True,
            llm_provider=provider_name,
            llm_model=model_name,
            rejected_llm_findings_count=rejected_count,
            error=static_output.error_message if static_output.had_error else None,
            notes=notes,
            duration_ms=_elapsed_ms(),
        )

    except (
        LLMUnavailableError,
        LLMProviderError,
        ValidationError,
        json.JSONDecodeError,
        TypeError,
        ValueError,
        Exception,
    ) as exc:
        err_msg = format_exception_detail(exc)
        logger.warning("Agent %s LLM stage failed: %s", agent_name, err_msg)

        if active_settings.static_only_fallback and not (
            static_output.had_error and not static_findings
        ):
            notes.append(f"LLM analysis failed; fell back to static-only output ({err_msg}).")
            return AgentResult(
                agent_name=agent_name,
                status="static_only",
                summary=_build_default_summary(
                    agent_name,
                    static_count=len(static_findings),
                    llm_count=0,
                    llm_used=False,
                    status="static_only",
                ),
                static_findings=static_findings,
                llm_findings=[],
                llm_used=False,
                llm_provider=provider_name or None,
                llm_model=model_name,
                error=err_msg,
                notes=notes,
                duration_ms=_elapsed_ms(),
            )

        notes.append(f"LLM analysis failed without static-only fallback ({err_msg}).")
        return AgentResult(
            agent_name=agent_name,
            status="failed",
            summary=_build_default_summary(
                agent_name,
                static_count=len(static_findings),
                llm_count=0,
                llm_used=False,
                status="failed",
            ),
            static_findings=static_findings,
            llm_findings=[],
            llm_used=False,
            llm_provider=provider_name or None,
            llm_model=model_name,
            error=err_msg,
            notes=notes,
            duration_ms=_elapsed_ms(),
        )
