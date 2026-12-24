"""Streamlit UI entrypoint for the AI Code Review Agent."""

from __future__ import annotations

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import streamlit as st  # noqa: E402

from code_review_agent.config import Settings  # noqa: E402
from code_review_agent.exceptions import (  # noqa: E402
    CodeReviewError,
    ConfigurationError,
    InputValidationError,
    format_exception_detail,
)
from code_review_agent.graph import run_project_review, run_review_workflow  # noqa: E402
from code_review_agent.logging_config import configure_logging, get_logger  # noqa: E402
from code_review_agent.schemas import CodeInput  # noqa: E402
from code_review_agent.tools.project_loader import (  # noqa: E402
    ProjectLoadResult,
    load_project_from_folder,
    load_project_from_uploaded_files,
    load_project_from_zip,
)
from code_review_agent.tools.safe_file import validate_python_source  # noqa: E402
from code_review_agent.ui import (  # noqa: E402
    render_project_results,
    render_results,
    render_sidebar,
)

logger = get_logger("app")

MODE_SINGLE = "Single File / Paste"
MODE_MULTI = "Multiple Files / ZIP"
MODE_FOLDER = "Local Folder Path"


def validate_submission(
    filename: str,
    source_code: str,
    *,
    max_bytes: int,
) -> tuple[CodeInput | None, str | None]:
    """Validate Python filename and source without executing user code."""
    try:
        safe_name, _ = validate_python_source(
            source_code,
            filename=filename,
            max_bytes=max_bytes,
        )
        return CodeInput(filename=safe_name, source_code=source_code), None
    except (InputValidationError, ValueError) as exc:
        return None, str(exc)


def _load_settings() -> tuple[Settings, str | None]:
    try:
        return Settings.from_env(), None
    except ConfigurationError as exc:
        return Settings(), f"Invalid environment configuration ({exc}); using defaults."


def _execute_project_review(load_result: ProjectLoadResult, active_settings: Settings) -> None:
    """Run project-wide sequential review with a live Streamlit progress bar."""
    total = len(load_result.files)
    progress_bar = st.progress(0, text=f"Preparing review for {total} Python file(s)...")
    try:
        def _on_progress(current: int, count: int, rel_path: str) -> None:
            pct = int(((current - 1) / max(count, 1)) * 100)
            progress_bar.progress(pct, text=f"Reviewing {current}/{count}: {rel_path}")

        project_report = run_project_review(
            load_result,
            settings=active_settings,
            progress_callback=_on_progress,
        )
        progress_bar.progress(100, text=f"Completed review of {total} Python file(s).")
        st.session_state["last_project_report"] = project_report
        st.session_state.pop("last_review_state", None)
    except CodeReviewError as exc:
        progress_bar.empty()
        logger.error("Project review failed: %s", format_exception_detail(exc))
        st.error(f"Project review could not be completed: {exc.message}")
    except Exception as exc:
        progress_bar.empty()
        logger.error("Unexpected error during project review: %s", format_exception_detail(exc))
        st.error(
            "An unexpected error occurred while running the project review. "
            "Check application logs for details."
        )


def _render_single_file_mode(
    active_settings: Settings | None, sidebar_error: str | None
) -> None:
    uploaded = st.file_uploader(
        "Optional: Upload a `.py` file",
        type=["py"],
        help="Uploaded Python source will be loaded into the editor below for review.",
        key="single_file_uploader",
    )

    default_filename = "submission.py"
    editor_default = ""
    if uploaded is not None:
        default_filename = uploaded.name
        try:
            editor_default = uploaded.getvalue().decode("utf-8")
        except UnicodeDecodeError:
            st.error("Uploaded file must be valid UTF-8 encoded Python source.")
            editor_default = ""

    filename = st.text_input(
        "Filename (must end with `.py`)",
        value=default_filename,
        key="input_filename",
    )
    source_code = st.text_area(
        "Paste Python code to review",
        value=editor_default,
        height=300,
        placeholder="def example(x: int) -> int:\n    return x * 2\n",
        key="input_source_code",
    )

    review_clicked = st.button(
        "Review Code",
        type="primary",
        width="stretch",
        disabled=active_settings is None,
    )

    if review_clicked:
        if active_settings is None:
            st.error(sidebar_error or "Review configuration is invalid.")
        else:
            code_input, validation_error = validate_submission(
                filename,
                source_code,
                max_bytes=active_settings.max_source_bytes,
            )
            if validation_error or code_input is None:
                st.error(f"Input validation error: {validation_error}")
            else:
                try:
                    with st.status("Running sequential code review...", expanded=True) as status:
                        st.write("Executing static checks and enabled specialist agents...")
                        workflow_state = run_review_workflow(
                            code_input,
                            settings=active_settings,
                        )
                        st.session_state["last_review_state"] = workflow_state
                        st.session_state.pop("last_project_report", None)
                        report = workflow_state.get("report")
                        mode_label = (
                            "static-only"
                            if report is not None and report.static_only
                            else "static + LLM"
                        )
                        status.update(
                            label=f"Review complete ({mode_label}).",
                            state="complete",
                            expanded=False,
                        )
                except CodeReviewError as exc:
                    logger.error("Code review failed: %s", format_exception_detail(exc))
                    st.error(f"Review could not be completed: {exc.message}")
                except Exception as exc:
                    logger.error(
                        "Unexpected error during review: %s",
                        format_exception_detail(exc),
                    )
                    st.error(
                        "An unexpected error occurred while running the review. "
                        "Check application logs for details."
                    )


def _render_multi_file_mode(
    active_settings: Settings | None,
    sidebar_error: str | None,
    base_settings: Settings,
) -> None:
    st.caption(
        "Select multiple `.py` files at once, or upload a `.zip` archive of an entire project "
        "(read in memory, never extracted to disk)."
    )
    uploaded_files = st.file_uploader(
        "Upload multiple `.py` files or a single `.zip` project archive",
        type=["py", "zip"],
        accept_multiple_files=True,
        key="multi_file_uploader",
    )

    if uploaded_files:
        st.info(f"Selected {len(uploaded_files)} file(s) ready to scan.")

    review_clicked = st.button(
        "Review Uploaded Project",
        type="primary",
        width="stretch",
        disabled=active_settings is None,
        key="btn_review_uploaded_project",
    )
    if review_clicked:
        if active_settings is None:
            st.error(sidebar_error or "Review configuration is invalid.")
            return
        if not uploaded_files:
            st.error("Upload at least one `.py` file or a `.zip` archive first.")
            return

        try:
            if len(uploaded_files) == 1 and uploaded_files[0].name.lower().endswith(".zip"):
                zip_item = uploaded_files[0]
                load_result = load_project_from_zip(
                    zip_item.getvalue(),
                    project_name=zip_item.name,
                    max_files=base_settings.max_project_files,
                    max_file_bytes=base_settings.max_source_bytes,
                    max_total_bytes=base_settings.max_project_total_bytes,
                )
            else:
                non_zip = [
                    (f.name, f.getvalue())
                    for f in uploaded_files
                    if not f.name.lower().endswith(".zip")
                ]
                if len(non_zip) != len(uploaded_files):
                    st.warning("Mixed `.zip` and `.py` upload detected; reviewing `.py` files.")
                load_result = load_project_from_uploaded_files(
                    non_zip,
                    project_name="uploaded_files",
                    max_files=base_settings.max_project_files,
                    max_file_bytes=base_settings.max_source_bytes,
                    max_total_bytes=base_settings.max_project_total_bytes,
                )
        except InputValidationError as exc:
            st.error(f"Input validation error: {exc.message}")
            return

        if not load_result.files:
            st.error("No valid Python (`.py`) files were found in the upload.")
            return

        _execute_project_review(load_result, active_settings)


def _render_folder_mode(
    active_settings: Settings | None,
    sidebar_error: str | None,
    base_settings: Settings,
) -> None:
    st.caption(
        "Enter the path to a local Python project folder. Scans are strictly **read-only**, "
        "auto-exclude `.venv/`, `__pycache__/`, `.git/`, `node_modules/`, etc., and never "
        "execute any code."
    )
    folder_path = st.text_input(
        "Local project folder path",
        placeholder=r"C:\path\to\your\python_project",
        key="input_folder_path",
    )

    col_preview, col_run = st.columns(2)
    preview_clicked = col_preview.button(
        "Preview Files",
        width="stretch",
        key="btn_preview_folder",
    )
    review_clicked = col_run.button(
        "Review Folder",
        type="primary",
        width="stretch",
        disabled=active_settings is None,
        key="btn_review_folder",
    )

    if preview_clicked or review_clicked:
        if not folder_path.strip():
            st.error("Enter a valid folder path first.")
            return
        try:
            load_result = load_project_from_folder(
                folder_path,
                max_files=base_settings.max_project_files,
                max_file_bytes=base_settings.max_source_bytes,
                max_total_bytes=base_settings.max_project_total_bytes,
            )
        except InputValidationError as exc:
            st.error(f"Folder error: {exc.message}")
            return

        st.session_state["folder_preview"] = load_result

        if preview_clicked:
            st.success(
                f"Found **{len(load_result.files)}** Python file(s) "
                f"({len(load_result.skipped_files)} skipped) in `{load_result.project_name}`."
            )
            if load_result.files:
                with st.expander("Preview discovered `.py` files", expanded=True):
                    for item in load_result.files:
                        st.markdown(f"- `{item.filename}` ({item.line_count} lines)")

        if review_clicked:
            if active_settings is None:
                st.error(sidebar_error or "Review configuration is invalid.")
                return
            if not load_result.files:
                st.error("No eligible Python (`.py`) files were found in that folder.")
                return
            if active_settings.enable_llm and len(load_result.files) > 10:
                st.info(
                    f"Running sequential LLM review across {len(load_result.files)} files "
                    "may take several minutes on a local Ollama model. "
                    "If Ollama is offline, the scan automatically falls back to static-only."
                )
            _execute_project_review(load_result, active_settings)


def main() -> None:
    st.set_page_config(
        page_title="AI Code Review Agent",
        page_icon="🔍",
        layout="wide",
    )

    base_settings, config_warning = _load_settings()
    if not st.session_state.get("_logging_configured"):
        configure_logging(
            level=base_settings.log_level,
            log_format=base_settings.log_format,
        )
        st.session_state["_logging_configured"] = True

    st.title("AI Code Review Agent")
    st.markdown(
        "Sequential multi-agent Python code review combining deterministic static analysis "
        "(`AST`, `Ruff`, `Bandit`) with optional LLM analysis. "
        "Supports single files, multi-file/`.zip` uploads, and read-only folder scans. "
        "Submitted code is **never executed**."
    )

    if config_warning:
        st.warning(config_warning)

    active_settings, sidebar_error = render_sidebar(base_settings)

    st.subheader("Review Input")
    input_mode = st.radio(
        "Choose input mode",
        options=[MODE_SINGLE, MODE_MULTI, MODE_FOLDER],
        horizontal=True,
        key="input_mode_radio",
    )

    if input_mode == MODE_SINGLE:
        _render_single_file_mode(active_settings, sidebar_error)
    elif input_mode == MODE_MULTI:
        _render_multi_file_mode(active_settings, sidebar_error, base_settings)
    else:
        _render_folder_mode(active_settings, sidebar_error, base_settings)

    last_project = st.session_state.get("last_project_report")
    last_single = st.session_state.get("last_review_state")
    if last_project is not None:
        render_project_results(last_project)
    elif last_single is not None:
        render_results(last_single)


if __name__ == "__main__":
    main()
