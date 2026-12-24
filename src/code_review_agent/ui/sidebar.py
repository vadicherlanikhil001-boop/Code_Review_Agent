"""Sidebar configuration controls and safe LLM status display."""

from __future__ import annotations

import streamlit as st

from code_review_agent.config import Settings
from code_review_agent.exceptions import CodeReviewError, format_exception_detail
from code_review_agent.llm.factory import create_llm
from code_review_agent.logging_config import get_logger
from code_review_agent.schemas import ALL_AGENTS, AgentName

logger = get_logger("ui.sidebar")

_AGENT_LABELS: dict[AgentName, str] = {
    "debug": "Debug Analysis Agent",
    "security": "Security Review Agent",
    "quality": "Code Quality Agent",
    "performance": "Performance Analysis Agent",
}


def build_review_settings(
    base_settings: Settings,
    *,
    enable_debug: bool,
    enable_security: bool,
    enable_quality: bool,
    enable_performance: bool,
    enable_llm: bool,
) -> tuple[Settings | None, str | None]:
    """Build updated immutable ``Settings`` from sidebar selections.

    Preserves provider endpoints, timeouts, limits, and credentials from
    ``base_settings`` without exposing secrets.
    """
    toggles: dict[AgentName, bool] = {
        "debug": enable_debug,
        "security": enable_security,
        "quality": enable_quality,
        "performance": enable_performance,
    }
    enabled: tuple[AgentName, ...] = tuple(
        name for name in ALL_AGENTS if toggles.get(name, False)
    )
    if not enabled:
        return None, "Select at least one specialist agent before running a review."

    updated = base_settings.model_copy(
        update={
            "enabled_agents": enabled,
            "enable_llm": enable_llm,
        }
    )
    return updated, None


def check_provider_status(settings: Settings) -> tuple[str, bool | None, str]:
    """Safely check configured LLM provider availability without leaking secrets.

    Returns ``(status_label, is_available, detail_message)``.
    """
    if not settings.enable_llm:
        return "disabled", None, "LLM analysis is disabled (static-only mode)."

    try:
        provider = create_llm(settings)
        health = provider.check_availability()
    except (CodeReviewError, Exception) as exc:
        logger.warning("Sidebar LLM status check failed: %s", format_exception_detail(exc))
        return (
            "unavailable",
            False,
            "Could not verify LLM provider availability; static-only fallback remains active.",
        )

    if health.available:
        return "available", True, health.detail
    return "unavailable", False, health.detail


@st.cache_data(ttl=30, show_spinner=False)
def _cached_provider_status(
    llm_provider: str,
    ollama_base_url: str,
    ollama_model: str,
    anthropic_model: str,
    enable_llm: bool,
    ollama_timeout_seconds: float,
) -> tuple[str, bool | None, str]:
    # Never accept or pass API keys into Streamlit cache keys.
    probe_settings = Settings(
        llm_provider=llm_provider,  # type: ignore[arg-type]
        ollama_base_url=ollama_base_url,
        ollama_model=ollama_model,
        anthropic_model=anthropic_model,
        enable_llm=enable_llm,
        ollama_timeout_seconds=ollama_timeout_seconds,
    )
    return check_provider_status(probe_settings)


def _display_model_name(settings: Settings) -> str:
    if settings.llm_provider == "anthropic":
        return settings.anthropic_model
    return settings.ollama_model


def render_sidebar(base_settings: Settings) -> tuple[Settings | None, str | None]:
    """Render Streamlit sidebar controls and return validated ``Settings``."""
    with st.sidebar:
        st.header("Review Configuration")

        st.subheader("Specialist Agents")
        current_enabled = set(base_settings.enabled_agents)
        enable_debug = st.checkbox(
            _AGENT_LABELS["debug"],
            value="debug" in current_enabled,
            key="toggle_debug_agent",
        )
        enable_security = st.checkbox(
            _AGENT_LABELS["security"],
            value="security" in current_enabled,
            key="toggle_security_agent",
        )
        enable_quality = st.checkbox(
            _AGENT_LABELS["quality"],
            value="quality" in current_enabled,
            key="toggle_quality_agent",
        )
        enable_performance = st.checkbox(
            _AGENT_LABELS["performance"],
            value="performance" in current_enabled,
            key="toggle_performance_agent",
        )

        st.divider()
        st.subheader("LLM Settings")
        enable_llm = st.toggle(
            "Enable LLM Analysis",
            value=base_settings.enable_llm,
            key="toggle_enable_llm",
            help="When disabled or unavailable, the review falls back to static analysis only.",
        )

        configured_model = _display_model_name(base_settings)
        st.markdown(f"**Provider:** `{base_settings.llm_provider}`")
        st.markdown(f"**Model:** `{configured_model}`")

        if st.button("Refresh LLM Status", width="stretch", key="btn_refresh_llm"):
            _cached_provider_status.clear()

        status_label, is_available, status_detail = _cached_provider_status(
            base_settings.llm_provider,
            base_settings.ollama_base_url,
            base_settings.ollama_model,
            base_settings.anthropic_model,
            enable_llm,
            min(base_settings.ollama_timeout_seconds, 10.0),
        )

        if status_label == "disabled":
            st.info(status_detail)
        elif is_available is True:
            st.success(f"Available — {status_detail}")
        else:
            st.warning(f"Unavailable — {status_detail}")

        updated_settings, error_msg = build_review_settings(
            base_settings,
            enable_debug=enable_debug,
            enable_security=enable_security,
            enable_quality=enable_quality,
            enable_performance=enable_performance,
            enable_llm=enable_llm,
        )
        if error_msg:
            st.error(error_msg)

        st.divider()
        st.caption(
            "Language: Python only. Execution mode: sequential. "
            "Submitted code is analyzed statically and never executed."
        )

    return updated_settings, error_msg
