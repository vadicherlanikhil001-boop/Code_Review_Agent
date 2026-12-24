"""Performance Analysis Specialist Agent (AST + Ruff PERF checks + optional LLM)."""

from __future__ import annotations

from code_review_agent.agents.base import (
    LLMClientProtocol,
    StaticStageOutput,
    run_specialist_agent,
)
from code_review_agent.agents.prompts import PERFORMANCE_SYSTEM_PROMPT, build_user_prompt
from code_review_agent.config import Settings
from code_review_agent.exceptions import CodeReviewError, format_exception_detail
from code_review_agent.logging_config import get_logger
from code_review_agent.schemas import AgentResult, CodeInput, Finding
from code_review_agent.tools.ast_tool import ASTAnalysisResult, analyze_ast
from code_review_agent.tools.ruff_tool import RuffResult, run_ruff

logger = get_logger("agents.performance")


def _run_performance_static(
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
        active_ast = ast_result or analyze_ast(
            code_input.source_code,
            filename=code_input.filename,
            max_bytes=settings.max_source_bytes,
        )
        findings.extend(f for f in active_ast.findings if f.category == "performance")
        metrics = active_ast.metrics
        metrics_text = (
            f"- line_count: {metrics.line_count}\n"
            f"- max_loop_nesting_depth: {metrics.max_loop_nesting_depth}\n"
            f"- max_nesting_depth: {metrics.max_nesting_depth}\n"
            f"- branch_count: {metrics.branch_count}"
        )
    except (CodeReviewError, Exception) as exc:
        msg = format_exception_detail(exc)
        logger.warning("Performance agent AST check failed: %s", msg)
        errors.append(f"AST check failed: {msg}")
        notes.append(f"AST check failed: {msg}")

    try:
        active_ruff = ruff_result or run_ruff(
            code_input.source_code,
            filename=code_input.filename,
            max_bytes=settings.max_source_bytes,
            timeout_seconds=settings.tool_timeout_seconds,
        )
        findings.extend(f for f in active_ruff.findings if f.category == "performance")
    except (CodeReviewError, Exception) as exc:
        msg = format_exception_detail(exc)
        logger.warning("Performance agent Ruff check failed: %s", msg)
        errors.append(f"Ruff check failed: {msg}")
        notes.append(f"Ruff check failed: {msg}")

    return StaticStageOutput(
        findings=findings,
        notes=notes,
        extra_metrics_text=metrics_text,
        had_error=bool(errors),
        error_message="; ".join(errors) if errors else None,
    )


def run_performance_agent(
    code_input: CodeInput,
    *,
    settings: Settings | None = None,
    llm_client: LLMClientProtocol | None = None,
    ast_result: ASTAnalysisResult | None = None,
    ruff_result: RuffResult | None = None,
) -> AgentResult:
    """Run AST + Ruff performance checks and optional evidence-verified LLM analysis."""
    return run_specialist_agent(
        agent_name="performance",
        category="performance",
        code_input=code_input,
        settings=settings,
        llm_client=llm_client,
        static_runner=lambda ci, cfg: _run_performance_static(
            ci,
            cfg,
            ast_result=ast_result,
            ruff_result=ruff_result,
        ),
        system_prompt=PERFORMANCE_SYSTEM_PROMPT,
        user_prompt_builder=lambda ci, static_out: build_user_prompt(
            focus_label="Performance Analysis (complexity, loops, allocations, I/O)",
            code_input=ci,
            static_findings=static_out.findings,
            extra_metrics_text=static_out.extra_metrics_text,
        ),
    )
