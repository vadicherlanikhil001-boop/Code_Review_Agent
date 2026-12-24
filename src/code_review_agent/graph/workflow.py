"""Sequential LangGraph StateGraph orchestrating the four specialist agents.

Execution order:
    prepare_input -> debug_agent -> security_agent -> quality_agent
                  -> performance_agent -> aggregate_results -> END

Shared static tools (AST, Ruff, Bandit) run at most once per review in
``prepare_input`` and their precomputed results are passed to each enabled
specialist agent. Static and LLM findings remain strictly separated.
"""

from __future__ import annotations

import time
import uuid
from collections import Counter
from collections.abc import Callable
from typing import Any

from langgraph.graph import END, START, StateGraph

from code_review_agent.agents import (
    LLMClientProtocol,
    run_debug_agent,
    run_performance_agent,
    run_quality_agent,
    run_security_agent,
)
from code_review_agent.config import Settings
from code_review_agent.exceptions import CodeReviewError, format_exception_detail
from code_review_agent.graph.state import ReviewGraphState
from code_review_agent.llm.factory import create_llm
from code_review_agent.logging_config import get_logger
from code_review_agent.schemas import (
    AgentName,
    AgentResult,
    AgentStatus,
    Category,
    CodeInput,
    Finding,
    FindingSource,
    ReviewMetrics,
    ReviewReport,
    Severity,
)
from code_review_agent.tools.ast_tool import ASTAnalysisResult, analyze_ast
from code_review_agent.tools.bandit_tool import BanditResult, run_bandit
from code_review_agent.tools.ruff_tool import RuffResult, run_ruff

logger = get_logger("graph.workflow")

AGENT_EXECUTION_ORDER: tuple[AgentName, ...] = (
    "debug",
    "security",
    "quality",
    "performance",
)


def _resolve_llm_client(
    settings: Settings,
    injected_client: LLMClientProtocol | None,
) -> tuple[LLMClientProtocol | None, bool, str | None, str | None, str | None]:
    """Resolve and health-check the LLM client once upfront.

    Returns ``(active_client, llm_available, provider_name, model_name, note)``.
    """
    if not settings.enable_llm:
        return None, False, None, None, "LLM analysis disabled in settings (static-only mode)."

    client = injected_client
    if client is None:
        try:
            client = create_llm(settings)
        except (CodeReviewError, Exception) as exc:
            msg = format_exception_detail(exc)
            logger.warning("Failed to initialize LLM provider: %s", msg)
            return None, False, None, None, f"LLM provider unavailable: {msg}"

    provider_name = str(getattr(client, "provider_name", "")).strip().lower() or None
    model_name = str(getattr(client, "model_name", "")).strip() or None

    checker = getattr(client, "check_availability", None)
    if callable(checker):
        try:
            health = checker()
            if not health.available:
                note = f"LLM provider unavailable ({health.detail}); running static-only fallback."
                logger.info(note)
                return None, False, provider_name, model_name, note
        except Exception as exc:
            msg = format_exception_detail(exc)
            note = f"LLM health check failed ({msg}); running static-only fallback."
            logger.warning(note)
            return None, False, provider_name, model_name, note

    return client, True, provider_name, model_name, None


def _run_shared_static_tools(
    code_input: CodeInput,
    settings: Settings,
) -> tuple[
    ASTAnalysisResult | None,
    RuffResult | None,
    BanditResult | None,
    dict[str, str],
    list[str],
]:
    """Execute shared static tools at most once for enabled agents."""
    enabled = set(settings.enabled_agents)
    needs_ast_or_ruff = bool(enabled & {"debug", "quality", "performance"})
    needs_bandit = "security" in enabled

    ast_result: ASTAnalysisResult | None = None
    ruff_result: RuffResult | None = None
    bandit_result: BanditResult | None = None
    tool_errors: dict[str, str] = {}
    limitations: list[str] = []

    if needs_ast_or_ruff:
        try:
            ast_result = analyze_ast(
                code_input.source_code,
                filename=code_input.filename,
                max_bytes=settings.max_source_bytes,
            )
        except (CodeReviewError, Exception) as exc:
            err = format_exception_detail(exc)
            tool_errors["ast"] = err
            limitations.append(f"AST analysis failed: {err}")
            logger.warning("Shared AST analysis failed: %s", err)

        try:
            ruff_result = run_ruff(
                code_input.source_code,
                filename=code_input.filename,
                max_bytes=settings.max_source_bytes,
                timeout_seconds=settings.tool_timeout_seconds,
            )
        except (CodeReviewError, Exception) as exc:
            err = format_exception_detail(exc)
            tool_errors["ruff"] = err
            limitations.append(f"Ruff analysis failed: {err}")
            logger.warning("Shared Ruff analysis failed: %s", err)
            # Sentinel prevents specialist agents from re-running a failed Ruff call.
            ruff_result = RuffResult(findings=[], return_code=-1, raw_stderr=err)

    if needs_bandit:
        try:
            bandit_result = run_bandit(
                code_input.source_code,
                filename=code_input.filename,
                max_bytes=settings.max_source_bytes,
                timeout_seconds=settings.tool_timeout_seconds,
            )
        except (CodeReviewError, Exception) as exc:
            err = format_exception_detail(exc)
            tool_errors["bandit"] = err
            limitations.append(f"Bandit analysis failed: {err}")
            logger.warning("Shared Bandit analysis failed: %s", err)
            bandit_result = BanditResult(
                findings=[],
                tool_errors=[err],
                return_code=-1,
                raw_stderr=err,
            )

    return ast_result, ruff_result, bandit_result, tool_errors, limitations


def _attach_shared_tool_error_notes(
    result: AgentResult,
    *,
    tool_errors: dict[str, str],
    relevant_tools: tuple[str, ...],
) -> AgentResult:
    """Propagate shared static tool failure notes transparently into AgentResult."""
    extra_notes: list[str] = []
    extra_errors: list[str] = []
    for tool_name in relevant_tools:
        if tool_name in tool_errors:
            note = f"Shared {tool_name} analysis failed: {tool_errors[tool_name]}"
            extra_notes.append(note)
            extra_errors.append(note)

    if not extra_notes:
        return result

    merged_notes = list(result.notes) + extra_notes
    merged_error = (
        f"{result.error}; {'; '.join(extra_errors)}"
        if result.error
        else "; ".join(extra_errors)
    )
    all_failed = all(tool in tool_errors for tool in relevant_tools)
    new_status: AgentStatus = result.status
    if all_failed and not result.llm_used and not result.static_findings:
        new_status = "failed"

    return result.model_copy(
        update={
            "notes": merged_notes,
            "error": merged_error,
            "status": new_status,
        }
    )


def _skipped_agent_result(agent_name: AgentName) -> AgentResult:
    return AgentResult(
        agent_name=agent_name,
        status="skipped",
        summary=f"{agent_name.capitalize()} agent skipped (disabled in settings).",
        notes=["Agent disabled via settings.enabled_agents."],
        duration_ms=0.0,
    )


def _failed_agent_result(agent_name: AgentName, exc: Exception, started: float) -> AgentResult:
    err = format_exception_detail(exc)
    duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
    logger.error("Agent node %s raised unexpected error: %s", agent_name, err)
    return AgentResult(
        agent_name=agent_name,
        status="failed",
        summary=f"{agent_name.capitalize()} agent failed unexpectedly.",
        error=err,
        notes=[f"Agent execution failed: {err}"],
        duration_ms=duration_ms,
    )


def build_review_workflow(
    *,
    settings: Settings | None = None,
    llm_client: LLMClientProtocol | None = None,
) -> Any:
    """Build and compile the sequential LangGraph code review workflow."""
    default_settings = settings if settings is not None else Settings()
    runtime_client_holder: dict[str, LLMClientProtocol | None] = {"client": None}

    def prepare_input(state: ReviewGraphState) -> dict[str, Any]:
        started = time.perf_counter()
        active_settings = state.get("settings") or default_settings
        code_input = state["code_input"]

        active_client, llm_available, provider_name, model_name, llm_note = _resolve_llm_client(
            active_settings,
            llm_client,
        )
        runtime_client_holder["client"] = active_client

        ast_result, ruff_result, bandit_result, tool_errors, limitations = (
            _run_shared_static_tools(code_input, active_settings)
        )
        if llm_note:
            limitations.append(llm_note)

        return {
            "settings": active_settings,
            "workflow_started_at": started,
            "llm_available": llm_available,
            "llm_provider": provider_name,
            "llm_model": model_name,
            "llm_status_note": llm_note,
            "ast_result": ast_result,
            "ruff_result": ruff_result,
            "bandit_result": bandit_result,
            "tool_errors": tool_errors,
            "execution_order": [],
            "agent_results": [],
            "static_findings": [],
            "llm_findings": [],
            "limitations": limitations,
        }

    def _make_agent_node(
        agent_name: AgentName,
        relevant_tools: tuple[str, ...],
        runner: Callable[[ReviewGraphState, Settings, LLMClientProtocol | None], AgentResult],
    ) -> Callable[[ReviewGraphState], dict[str, Any]]:
        def _node(state: ReviewGraphState) -> dict[str, Any]:
            active_settings = state["settings"]
            execution_order = list(state.get("execution_order", []))
            agent_results = list(state.get("agent_results", []))
            static_findings = list(state.get("static_findings", []))
            llm_findings = list(state.get("llm_findings", []))

            if agent_name not in active_settings.enabled_agents:
                result = _skipped_agent_result(agent_name)
            else:
                started = time.perf_counter()
                try:
                    result = runner(state, active_settings, runtime_client_holder["client"])
                except Exception as exc:
                    result = _failed_agent_result(agent_name, exc, started)
                result = _attach_shared_tool_error_notes(
                    result,
                    tool_errors=state.get("tool_errors", {}),
                    relevant_tools=relevant_tools,
                )

            execution_order.append(agent_name)
            agent_results.append(result)
            static_findings.extend(result.static_findings)
            llm_findings.extend(result.llm_findings)

            return {
                "execution_order": execution_order,
                "agent_results": agent_results,
                "static_findings": static_findings,
                "llm_findings": llm_findings,
            }

        return _node

    debug_node = _make_agent_node(
        "debug",
        ("ast", "ruff"),
        lambda st, cfg, client: run_debug_agent(
            st["code_input"],
            settings=cfg,
            llm_client=client,
            ast_result=st.get("ast_result"),
            ruff_result=st.get("ruff_result"),
        ),
    )
    security_node = _make_agent_node(
        "security",
        ("bandit",),
        lambda st, cfg, client: run_security_agent(
            st["code_input"],
            settings=cfg,
            llm_client=client,
            bandit_result=st.get("bandit_result"),
        ),
    )
    quality_node = _make_agent_node(
        "quality",
        ("ruff", "ast"),
        lambda st, cfg, client: run_quality_agent(
            st["code_input"],
            settings=cfg,
            llm_client=client,
            ast_result=st.get("ast_result"),
            ruff_result=st.get("ruff_result"),
        ),
    )
    performance_node = _make_agent_node(
        "performance",
        ("ast", "ruff"),
        lambda st, cfg, client: run_performance_agent(
            st["code_input"],
            settings=cfg,
            llm_client=client,
            ast_result=st.get("ast_result"),
            ruff_result=st.get("ruff_result"),
        ),
    )

    def aggregate_results(state: ReviewGraphState) -> dict[str, Any]:
        code_input = state["code_input"]
        agent_results = list(state.get("agent_results", []))
        static_findings = list(state.get("static_findings", []))
        llm_findings = list(state.get("llm_findings", []))
        limitations = list(state.get("limitations", []))
        all_findings: list[Finding] = static_findings + llm_findings

        severity_counts: dict[Severity, int] = dict(Counter(f.severity for f in all_findings))
        category_counts: dict[Category, int] = dict(Counter(f.category for f in all_findings))
        source_counts: dict[FindingSource, int] = dict(Counter(f.source for f in all_findings))
        agent_statuses: dict[AgentName, AgentStatus] = {
            res.agent_name: res.status for res in agent_results
        }
        rejected_total = sum(res.rejected_llm_findings_count for res in agent_results)

        for res in agent_results:
            if res.status == "failed" and res.error:
                limitations.append(f"{res.agent_name} agent failed: {res.error}")
            elif res.status == "skipped":
                limitations.append(f"{res.agent_name} agent was skipped (disabled).")
            if res.rejected_llm_findings_count > 0:
                limitations.append(
                    f"{res.agent_name} agent rejected {res.rejected_llm_findings_count} "
                    "unverified LLM finding(s)."
                )

        ast_result = state.get("ast_result")
        syntax_valid = ast_result.metrics.syntax_valid if ast_result is not None else None

        metrics = ReviewMetrics(
            line_count=code_input.line_count,
            syntax_valid=syntax_valid,
            static_finding_count=len(static_findings),
            llm_finding_count=len(llm_findings),
            total_finding_count=len(static_findings) + len(llm_findings),
            rejected_llm_findings_count=rejected_total,
            counts_by_severity=severity_counts,
            counts_by_category=category_counts,
            counts_by_source=source_counts,
            agent_statuses=agent_statuses,
        )

        any_llm_used = any(res.llm_used for res in agent_results)
        report = ReviewReport(
            report_id=f"review-{uuid.uuid4().hex[:12]}",
            filename=code_input.filename,
            language="python",
            execution_mode="sequential",
            llm_provider=state.get("llm_provider"),
            llm_model=state.get("llm_model"),
            static_only=not any_llm_used,
            static_findings=static_findings,
            llm_findings=llm_findings,
            agent_results=agent_results,
            metrics=metrics,
            limitations=list(dict.fromkeys(limitations)),
        )

        started = state.get("workflow_started_at")
        total_duration_ms = (
            round((time.perf_counter() - started) * 1000.0, 2) if started is not None else 0.0
        )
        logger.info(
            "Sequential review workflow completed in %.2f ms: static=%d, llm=%d, static_only=%s",
            total_duration_ms,
            len(static_findings),
            len(llm_findings),
            report.static_only,
        )
        return {
            "report": report,
            "limitations": report.limitations,
            "total_duration_ms": total_duration_ms,
        }

    graph = StateGraph(ReviewGraphState)
    graph.add_node("prepare_input", prepare_input)
    graph.add_node("debug_agent", debug_node)
    graph.add_node("security_agent", security_node)
    graph.add_node("quality_agent", quality_node)
    graph.add_node("performance_agent", performance_node)
    graph.add_node("aggregate_results", aggregate_results)

    graph.add_edge(START, "prepare_input")
    graph.add_edge("prepare_input", "debug_agent")
    graph.add_edge("debug_agent", "security_agent")
    graph.add_edge("security_agent", "quality_agent")
    graph.add_edge("quality_agent", "performance_agent")
    graph.add_edge("performance_agent", "aggregate_results")
    graph.add_edge("aggregate_results", END)

    return graph.compile()


def run_review_workflow(
    code_input: CodeInput,
    *,
    settings: Settings | None = None,
    llm_client: LLMClientProtocol | None = None,
) -> ReviewGraphState:
    """Execute the sequential LangGraph review workflow for a Python submission."""
    active_settings = settings if settings is not None else Settings()
    compiled = build_review_workflow(settings=active_settings, llm_client=llm_client)
    return compiled.invoke(
        {
            "code_input": code_input,
            "settings": active_settings,
        }
    )
