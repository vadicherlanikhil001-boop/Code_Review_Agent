"""Security Review Specialist Agent (Bandit + optional LLM)."""

from __future__ import annotations

from code_review_agent.agents.base import (
    LLMClientProtocol,
    StaticStageOutput,
    run_specialist_agent,
)
from code_review_agent.agents.prompts import SECURITY_SYSTEM_PROMPT, build_user_prompt
from code_review_agent.config import Settings
from code_review_agent.exceptions import CodeReviewError, format_exception_detail
from code_review_agent.logging_config import get_logger
from code_review_agent.schemas import AgentResult, CodeInput
from code_review_agent.tools.bandit_tool import BanditResult, run_bandit

logger = get_logger("agents.security")


def _run_security_static(
    code_input: CodeInput,
    settings: Settings,
    *,
    bandit_result: BanditResult | None = None,
) -> StaticStageOutput:
    notes: list[str] = []
    try:
        active_bandit = bandit_result or run_bandit(
            code_input.source_code,
            filename=code_input.filename,
            max_bytes=settings.max_source_bytes,
            timeout_seconds=settings.tool_timeout_seconds,
        )
        for tool_error in active_bandit.tool_errors:
            notes.append(f"Bandit tool note: {tool_error}")
        return StaticStageOutput(
            findings=list(active_bandit.findings),
            notes=notes,
        )
    except (CodeReviewError, Exception) as exc:
        msg = format_exception_detail(exc)
        logger.warning("Security agent Bandit scan failed: %s", msg)
        return StaticStageOutput(
            findings=[],
            notes=[f"Bandit scan failed: {msg}"],
            had_error=True,
            error_message=f"Bandit scan failed: {msg}",
        )


def run_security_agent(
    code_input: CodeInput,
    *,
    settings: Settings | None = None,
    llm_client: LLMClientProtocol | None = None,
    bandit_result: BanditResult | None = None,
) -> AgentResult:
    """Run Bandit security analysis and optional evidence-verified LLM analysis."""
    return run_specialist_agent(
        agent_name="security",
        category="security",
        code_input=code_input,
        settings=settings,
        llm_client=llm_client,
        static_runner=lambda ci, cfg: _run_security_static(
            ci,
            cfg,
            bandit_result=bandit_result,
        ),
        system_prompt=SECURITY_SYSTEM_PROMPT,
        user_prompt_builder=lambda ci, static_out: build_user_prompt(
            focus_label="Security Review (vulnerabilities and trust-boundary risks)",
            code_input=ci,
            static_findings=static_out.findings,
        ),
    )
