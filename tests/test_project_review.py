"""Tests for folder, multi-file, and ZIP project reviews with LLM support."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from unittest.mock import patch

import pytest
from streamlit.testing.v1 import AppTest

from code_review_agent.config import Settings
from code_review_agent.exceptions import InputValidationError
from code_review_agent.graph import run_project_review
from code_review_agent.llm.base import ProviderHealth
from code_review_agent.reporting import (
    format_project_json_report,
    format_project_markdown_report,
)
from code_review_agent.schemas import LLMReviewResponse, RawLLMFinding
from code_review_agent.tools.project_loader import (
    load_project_from_folder,
    load_project_from_uploaded_files,
    load_project_from_zip,
)


class ProjectMockLLM:
    """Mock LLM tracking upfront health check count and per-file invocations."""

    def __init__(self, *, available: bool = True) -> None:
        self._available = available
        self.health_checks = 0
        self.invocations = 0

    @property
    def provider_name(self) -> str:
        return "ollama"

    @property
    def model_name(self) -> str:
        return "qwen2.5-coder:7b"

    def check_availability(self) -> ProviderHealth:
        self.health_checks += 1
        return ProviderHealth(
            available=self._available,
            provider=self.provider_name,
            model=self.model_name,
            model_available=self._available,
            detail="available" if self._available else "Ollama offline",
        )

    def invoke_structured(self, *, system_prompt: str, user_prompt: str) -> LLMReviewResponse:
        self.invocations += 1
        lower = system_prompt.lower()
        if "debug analysis specialist" in lower and "return a / b" in user_prompt:
            return LLMReviewResponse(
                summary="Found unchecked division.",
                findings=[
                    RawLLMFinding(
                        severity="medium",
                        title="Unchecked division by zero",
                        description="b is not checked before division.",
                        recommendation="Guard against b == 0.",
                        line_start=2,
                        line_end=2,
                        evidence_excerpt="return a / b",
                        evidence_detail="Direct division by b without guard.",
                        confidence="high",
                    )
                ],
            )
        return LLMReviewResponse(summary="No additional issues.", findings=[])


def _make_zip_bytes(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, content in entries.items():
            zf.writestr(name, content)
    return buf.getvalue()


def test_load_project_from_folder_filters_excluded_and_invalid(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text("import os\nx = 1\n", encoding="utf-8")
    (tmp_path / "src" / "notes.md").write_text("# readme\n", encoding="utf-8")
    (tmp_path / "empty.py").write_text("   \n", encoding="utf-8")
    (tmp_path / "big.py").write_text("x = 1\n" * 100, encoding="utf-8")
    (tmp_path / "binary.py").write_bytes(b"\xff\xfe\x00\x01")
    (tmp_path / ".venv").mkdir()
    (tmp_path / ".venv" / "lib.py").write_text("y = 2\n", encoding="utf-8")
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__pycache__" / "mod.py").write_text("z = 3\n", encoding="utf-8")
    (tmp_path / "pkg.egg-info").mkdir()
    (tmp_path / "pkg.egg-info" / "skip.py").write_text("w = 4\n", encoding="utf-8")

    result = load_project_from_folder(tmp_path, max_file_bytes=200)
    assert result.input_mode == "folder"
    assert [f.filename for f in result.files] == ["src/app.py"]
    skipped_paths = {s.path for s in result.skipped_files}
    assert ".venv/" in skipped_paths
    assert "__pycache__/" in skipped_paths
    assert "pkg.egg-info/" in skipped_paths
    assert "empty.py" in skipped_paths
    assert "big.py" in skipped_paths
    assert "binary.py" in skipped_paths


def test_load_project_from_folder_enforces_limits_and_invalid_path(tmp_path: Path) -> None:
    for idx in range(4):
        (tmp_path / f"f{idx}.py").write_text(f"x = {idx}\n", encoding="utf-8")

    limited = load_project_from_folder(tmp_path, max_files=2)
    assert len(limited.files) == 2
    assert any("max_project_files" in s.reason for s in limited.skipped_files)

    with pytest.raises(InputValidationError, match="does not exist"):
        load_project_from_folder(tmp_path / "missing_dir")

    file_not_dir = tmp_path / "f0.py"
    with pytest.raises(InputValidationError, match="not a directory"):
        load_project_from_folder(file_not_dir)


def test_load_project_from_uploaded_files_sanitizes_and_deduplicates() -> None:
    items = [
        ("src/a.py", b"x = 1\n"),
        ("src/a.py", b"x = 2\n"),
        ("../evil.py", b"y = 1\n"),
        ("readme.txt", b"hello\n"),
        ("src/b.py", b"z = 3\n"),
    ]
    result = load_project_from_uploaded_files(items)
    assert [f.filename for f in result.files] == ["src/a.py", "src/b.py"]
    assert len(result.skipped_files) == 3


def test_load_project_from_zip_protects_against_zip_slip_and_exclusions() -> None:
    data = _make_zip_bytes(
        {
            "proj/main.py": b"import os\nx = 1\n",
            "proj/.venv/ignored.py": b"y = 2\n",
            "../escape.py": b"evil = True\n",
            "/abs.py": b"evil = True\n",
            "proj/README.md": b"docs\n",
        }
    )
    result = load_project_from_zip(data, project_name="proj.zip")
    assert result.input_mode == "zip"
    assert [f.filename for f in result.files] == ["proj/main.py"]
    reasons = " ".join(s.reason for s in result.skipped_files)
    assert "unsafe archive path" in reasons.lower()
    assert "excluded directory" in reasons.lower()

    with pytest.raises(InputValidationError, match="Invalid ZIP"):
        load_project_from_zip(b"not a zip")


def test_run_project_review_with_available_llm_and_progress(tmp_path: Path) -> None:
    (tmp_path / "clean.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "div.py").write_text("def divide(a, b):\n    return a / b\n", encoding="utf-8")
    load_result = load_project_from_folder(tmp_path)

    llm = ProjectMockLLM(available=True)
    progress_events: list[tuple[int, int, str]] = []
    project_report = run_project_review(
        load_result,
        settings=Settings(enable_llm=True),
        llm_client=llm,
        progress_callback=lambda i, n, p: progress_events.append((i, n, p)),
    )

    # Health check runs once upfront, LLM reviews every file across all 4 agents
    assert llm.health_checks == 1
    assert llm.invocations == 8
    assert progress_events == [(1, 2, "clean.py"), (2, 2, "div.py")]
    assert project_report.static_only is False
    assert project_report.metrics.files_reviewed == 2
    assert project_report.metrics.files_completed_with_llm == 2
    assert project_report.metrics.total_llm_findings == 1

    md = format_project_markdown_report(project_report)
    assert "# Project Code Review Report:" in md
    assert "No arbitrary overall quality score" in md
    assert "Unchecked division by zero" in md

    parsed = json.loads(format_project_json_report(project_report))
    assert parsed["summary"]["static_only"] is False
    assert parsed["metrics"]["total_llm_findings"] == 1
    assert "score" not in parsed["metrics"]


def test_run_project_review_offline_llm_falls_back_once(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("import os\n\nx = 1\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("import sys\n\ny = 2\n", encoding="utf-8")
    load_result = load_project_from_folder(tmp_path)

    llm = ProjectMockLLM(available=False)
    project_report = run_project_review(load_result, llm_client=llm)

    assert llm.health_checks == 1
    assert llm.invocations == 0
    assert project_report.static_only is True
    assert project_report.metrics.files_static_only == 2
    assert project_report.metrics.total_static_findings == 2
    assert any("Ollama offline" in lim for lim in project_report.limitations)

    md = format_project_markdown_report(project_report)
    assert "Static-Only Fallback Active" in md


def test_run_project_review_isolates_per_file_failure_and_never_executes(tmp_path: Path) -> None:
    marker = tmp_path / "should_not_exist.txt"
    (tmp_path / "a_fail.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "b_untrusted.py").write_text(
        f"import os\nfrom pathlib import Path\nPath({str(marker)!r}).write_text('pwned')\n",
        encoding="utf-8",
    )
    load_result = load_project_from_folder(tmp_path)

    real_run = __import__(
        "code_review_agent.graph.workflow", fromlist=["run_review_workflow"]
    ).run_review_workflow

    def _flaky(code_input, **kwargs):
        if code_input.filename == "a_fail.py":
            raise RuntimeError("boom on first file")
        return real_run(code_input, **kwargs)

    with patch("code_review_agent.graph.project_runner.run_review_workflow", side_effect=_flaky):
        report = run_project_review(load_result, settings=Settings(enable_llm=False))

    assert report.metrics.files_failed == 1
    assert report.metrics.files_reviewed == 1
    assert any(f.relative_path == "a_fail.py" and f.status == "failed" for f in report.file_entries)
    assert not marker.exists()


def test_streamlit_folder_mode_smoke(tmp_path: Path) -> None:
    (tmp_path / "mod.py").write_text("import os\n\nx = 1\n", encoding="utf-8")
    app_path = Path(__file__).resolve().parent.parent / "app.py"

    fake_health = ProviderHealth(
        available=False,
        provider="ollama",
        model="qwen2.5-coder:7b",
        model_available=False,
        detail="Ollama offline (mocked)",
    )
    with patch(
        "code_review_agent.llm.ollama_provider.OllamaProvider.check_availability",
        return_value=fake_health,
    ):
        at = AppTest.from_file(str(app_path), default_timeout=30)
        at.run()
        assert not at.exception
        at.radio(key="input_mode_radio").set_value("Local Folder Path").run()
        at.text_input(key="input_folder_path").set_value(str(tmp_path)).run()
        review_btn = next(b for b in at.button if b.label == "Review Folder")
        review_btn.click().run()

        assert not at.exception
        assert "last_project_report" in at.session_state
        proj_report = at.session_state["last_project_report"]
        assert proj_report.metrics.files_reviewed == 1
        assert proj_report.metrics.total_static_findings == 1
        assert len(at.tabs) == 5
