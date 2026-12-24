"""Code Quality Specialist Agent (Ruff + AST quality checks + optional LLM)."""

from __future__ import annotations

from code_review_agent.agents.base import (
    LLMClientProtocol,
    StaticStageOutput,
    run_specialist_agent,
)
from code_review_agent.agents.prompts import QUALITY_SYSTEM_PROMPT, build_user_prompt
from code_review_agent.config import Settings
from code_review_agent.exceptions import CodeReviewError, format_exception_detail
from code_review_agent.logging_config import get_logger
from code_review_agent.schemas import AgentResult, CodeInput, Finding
from code_review_agent.tools.ast_tool import ASTAnalysisResult, analyze_ast
from code_review_agent.tools.ruff_tool import RuffResult, run_ruff

logger = get_logger("agents.quality")


def _run_quality_static(
    code_input: CodeInput,
    settings: Settings,
    *,
    ast_result: ASTAnalysisResult | None = None,
    ruff_result: RuffResult | None = None,
) -> StaticStageOutput:
    findings: list[Finding] = []
    notes: list[str] = []
    errors: list[str] = []
    metrics_text: str | None = None

    try:
        active_ruff = ruff_result or run_ruff(
            code_input.source_code,
            filename=code_input.filename,
            max_bytes=settings.max_source_bytes,
            timeout_seconds=settings.tool_timeout_seconds,
        )
        findings.extend(f for f in active_ruff.findings if f.category == "quality")
    except (CodeReviewError, Exception) as exc:
        msg = format_exception_detail(exc)
        logger.warning("Quality agent Ruff check failed: %s", msg)
        errors.append(f"Ruff check failed: {msg}")
        notes.append(f"Ruff check failed: {msg}")

    try:
        active_ast = ast_result or analyze_ast(
            code_input.source_code,
            filename=code_input.filename,
            max_bytes=settings.max_source_bytes,
        )
        findings.extend(f for f in active_ast.findings if f.category == "quality")
        metrics = active_ast.metrics
        metrics_text = (
            f"- line_count: {metrics.line_count}\n"
            f"- function_count: {metrics.function_count}\n"
            f"- class_count: {metrics.class_count}\n"
            f"- max_nesting_depth: {metrics.max_nesting_depth}\n"
            f"- max_function_length: {metrics.max_function_length}\n"
            f"- cyclomatic_complexity_estimate: {metrics.cyclomatic_complexity_estimate}"
        )
    except (CodeReviewError, Exception) as exc:
        msg = format_exception_detail(exc)
        logger.warning("Quality agent AST check failed: %s", msg)
        errors.append(f"AST check failed: {msg}")
        notes.append(f"AST check failed: {msg}")

    return StaticStageOutput(
        findings=findings,
        notes=notes,
        extra_metrics_text=metrics_text,
        had_error=bool(errors),
        error_message="; ".join(errors) if errors else None,
    )


def run_quality_agent(
    code_input: CodeInput,
    *,
    settings: Settings | None = None,
    llm_client: LLMClientProtocol | None = None,
    ast_result: ASTAnalysisResult | None = None,
    ruff_result: RuffResult | None = None,
) -> AgentResult:
    """Run Ruff + AST quality checks and optional evidence-verified LLM analysis."""
    return run_specialist_agent(
        agent_name="quality",
        category="quality",
        code_input=code_input,
        settings=settings,
        llm_client=llm_client,
        static_runner=lambda ci, cfg: _run_quality_static(
            ci,
            cfg,
            ast_result=ast_result,
            ruff_result=ruff_result,
        ),
        system_prompt=QUALITY_SYSTEM_PROMPT,
        user_prompt_builder=lambda ci, static_out: build_user_prompt(
            focus_label="Code Quality (readability, modularity, typing, maintainability)",
            code_input=ci,
            static_findings=static_out.findings,
            extra_metrics_text=static_out.extra_metrics_text,
        ),
    )
