"""Debug Analysis Specialist Agent (AST + Ruff debug checks + optional LLM)."""

from __future__ import annotations

from code_review_agent.agents.base import (
    LLMClientProtocol,
    StaticStageOutput,
    run_specialist_agent,
)
from code_review_agent.agents.prompts import DEBUG_SYSTEM_PROMPT, build_user_prompt
from code_review_agent.config import Settings
from code_review_agent.exceptions import CodeReviewError, format_exception_detail
from code_review_agent.logging_config import get_logger
from code_review_agent.schemas import AgentResult, CodeInput, Finding
from code_review_agent.tools.ast_tool import ASTAnalysisResult, analyze_ast
from code_review_agent.tools.ruff_tool import RuffResult, run_ruff

logger = get_logger("agents.debug")


def _run_debug_static(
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
        findings.extend(f for f in active_ast.findings if f.category == "debug")
        metrics = active_ast.metrics
        metrics_text = (
            f"- syntax_valid: {metrics.syntax_valid}\n"
            f"- line_count: {metrics.line_count}\n"
            f"- function_count: {metrics.function_count}"
        )
        if not metrics.syntax_valid and metrics.syntax_error_message:
            metrics_text += (
                f"\n- syntax_error_line: {metrics.syntax_error_line}"
                f"\n- syntax_error_message: {metrics.syntax_error_message}"
            )
    except (CodeReviewError, Exception) as exc:
        msg = format_exception_detail(exc)
        logger.warning("Debug agent AST check failed: %s", msg)
        errors.append(f"AST check failed: {msg}")
        notes.append(f"AST check failed: {msg}")

    try:
        active_ruff = ruff_result or run_ruff(
            code_input.source_code,
            filename=code_input.filename,
            max_bytes=settings.max_source_bytes,
            timeout_seconds=settings.tool_timeout_seconds,
        )
        findings.extend(f for f in active_ruff.findings if f.category == "debug")
    except (CodeReviewError, Exception) as exc:
        msg = format_exception_detail(exc)
        logger.warning("Debug agent Ruff check failed: %s", msg)
        errors.append(f"Ruff check failed: {msg}")
        notes.append(f"Ruff check failed: {msg}")

    return StaticStageOutput(
        findings=findings,
        notes=notes,
        extra_metrics_text=metrics_text,
        had_error=bool(errors),
        error_message="; ".join(errors) if errors else None,
    )


def run_debug_agent(
    code_input: CodeInput,
    *,
    settings: Settings | None = None,
    llm_client: LLMClientProtocol | None = None,
    ast_result: ASTAnalysisResult | None = None,
    ruff_result: RuffResult | None = None,
) -> AgentResult:
    """Run deterministic debug checks and optional evidence-verified LLM analysis."""
    return run_specialist_agent(
        agent_name="debug",
        category="debug",
        code_input=code_input,
        settings=settings,
        llm_client=llm_client,
        static_runner=lambda ci, cfg: _run_debug_static(
            ci,
            cfg,
            ast_result=ast_result,
            ruff_result=ruff_result,
        ),
        system_prompt=DEBUG_SYSTEM_PROMPT,
        user_prompt_builder=lambda ci, static_out: build_user_prompt(
            focus_label="Debug Analysis (logic bugs, edge cases, exception handling)",
            code_input=ci,
            static_findings=static_out.findings,
            extra_metrics_text=static_out.extra_metrics_text,
        ),
    )
