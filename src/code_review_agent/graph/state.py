"""LangGraph state schema for sequential multi-agent code review."""

from __future__ import annotations

from typing import TypedDict

from code_review_agent.config import Settings
from code_review_agent.schemas import (
    AgentName,
    AgentResult,
    CodeInput,
    Finding,
    ReviewReport,
)
from code_review_agent.tools.ast_tool import ASTAnalysisResult
from code_review_agent.tools.bandit_tool import BanditResult
from code_review_agent.tools.ruff_tool import RuffResult


class ReviewGraphState(TypedDict, total=False):
    """State passed sequentially through LangGraph workflow nodes."""

    # Inputs & configuration
    code_input: CodeInput
    settings: Settings
    workflow_started_at: float

    # LLM availability resolved once upfront
    llm_available: bool
    llm_provider: str | None
    llm_model: str | None
    llm_status_note: str | None

    # Shared precomputed deterministic static-analysis outputs
    ast_result: ASTAnalysisResult | None
    ruff_result: RuffResult | None
    bandit_result: BanditResult | None
    tool_errors: dict[str, str]

    # Sequential agent tracking and separated findings
    execution_order: list[AgentName]
    agent_results: list[AgentResult]
    static_findings: list[Finding]
    llm_findings: list[Finding]
    limitations: list[str]
    total_duration_ms: float

    # Final aggregated structured output
    report: ReviewReport
