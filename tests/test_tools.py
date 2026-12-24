"""Tests for Phase 2 static analysis tools (safe_file, ast, ruff, bandit)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from code_review_agent.exceptions import (
    InputValidationError,
    StaticAnalysisError,
    ToolTimeoutError,
)
from code_review_agent.tools.ast_tool import analyze_ast
from code_review_agent.tools.bandit_tool import parse_bandit_json, run_bandit
from code_review_agent.tools.ruff_tool import parse_ruff_json, run_ruff
from code_review_agent.tools.safe_file import extract_excerpt, temporary_python_file

# ---------------------------------------------------------------------------
# safe_file tests
# ---------------------------------------------------------------------------


def test_temporary_python_file_creates_and_cleans_up(sample_python_code: str) -> None:
    created_path: Path | None = None
    with temporary_python_file(sample_python_code, filename="example.py") as path:
        created_path = path
        assert path.exists()
        assert path.name == "example.py"
        assert path.read_text(encoding="utf-8") == sample_python_code

    assert created_path is not None
    assert not created_path.exists()
    assert not created_path.parent.exists()


def test_temporary_python_file_cleans_up_on_exception(sample_python_code: str) -> None:
    created_path: Path | None = None
    with pytest.raises(RuntimeError, match="boom"), temporary_python_file(
        sample_python_code, filename="example.py"
    ) as path:
        created_path = path
        assert path.exists()
        raise RuntimeError("boom")

    assert created_path is not None
    assert not created_path.exists()


def test_temporary_python_file_sanitizes_traversal_filename(sample_python_code: str) -> None:
    with temporary_python_file(sample_python_code, filename="../../evil/nested.py") as path:
        assert path.name == "nested.py"


@pytest.mark.parametrize(
    ("source", "filename", "max_bytes"),
    [
        ("", "empty.py", 1024),
        ("   \n\t  ", "blank.py", 1024),
        ("x = 1\n", "script.js", 1024),
        ("x = 1\n", "bad\x00.py", 1024),
        ("x = 'a'\n" * 50, "big.py", 100),
        ("x = 1\x00", "null.py", 1024),
        ("x = 1\n", "bad.py", 0),
    ],
)
def test_temporary_python_file_rejects_invalid_inputs(
    source: str, filename: str, max_bytes: int
) -> None:
    with (
        pytest.raises(InputValidationError),
        temporary_python_file(source, filename=filename, max_bytes=max_bytes),
    ):
        pass


def test_temporary_python_file_handles_os_error(sample_python_code: str) -> None:
    with (
        patch(
            "code_review_agent.tools.safe_file.tempfile.TemporaryDirectory",
            side_effect=OSError("disk full"),
        ),
        pytest.raises(StaticAnalysisError, match="disk full"),
        temporary_python_file(sample_python_code),
    ):
        pass


def test_extract_excerpt_bounds() -> None:
    code = "line1\nline2\nline3\n"
    assert extract_excerpt(code, 2, 2) == "line2"
    assert extract_excerpt(code, 1, 2) == "line1\nline2"
    assert extract_excerpt(code, None) is None
    assert extract_excerpt(code, 99) is None
    long_line = "a" * 300
    assert len(extract_excerpt(long_line, 1, max_chars=50) or "") == 50


# ---------------------------------------------------------------------------
# ast_tool tests
# ---------------------------------------------------------------------------


def test_analyze_ast_normal_code_metrics() -> None:
    code = (
        "import os\n"
        "from pathlib import Path\n"
        "\n"
        "class Worker:\n"
        "    def run(self, items: list[int]) -> int:\n"
        "        total = 0\n"
        "        for item in items:\n"
        "            if item > 0:\n"
        "                total += item\n"
        "        return total\n"
    )
    result = analyze_ast(code, filename="worker.py")
    assert result.metrics.syntax_valid is True
    assert result.metrics.line_count == 10
    assert result.metrics.non_empty_line_count == 9
    assert result.metrics.function_count == 1
    assert result.metrics.class_count == 1
    assert result.metrics.import_count == 2
    assert result.metrics.max_nesting_depth == 2
    assert result.metrics.max_loop_nesting_depth == 1
    assert result.metrics.cyclomatic_complexity_estimate >= 3
    assert result.metrics.max_function_length == 6
    assert result.findings == []


def test_analyze_ast_detects_syntax_error() -> None:
    bad_code = "def broken(:\n    return 1\n"
    result = analyze_ast(bad_code, filename="broken.py")
    assert result.metrics.syntax_valid is False
    assert result.metrics.syntax_error_line == 1
    assert len(result.findings) == 1
    finding = result.findings[0]
    assert finding.origin == "static"
    assert finding.source == "ast"
    assert finding.category == "debug"
    assert finding.severity == "high"
    assert finding.evidence.rule_id == "AST_SYNTAX_ERROR"
    assert finding.evidence.excerpt == "def broken(:"


def test_analyze_ast_detects_structural_patterns() -> None:
    code = (
        "def messy(data):\n"
        "    try:\n"
        "        for a in data:\n"
        "            for b in a:\n"
        "                if b:\n"
        "                    pass\n"
        "    except:\n"
        "        pass\n"
    )
    result = analyze_ast(code)
    rule_ids = {f.evidence.rule_id for f in result.findings}
    assert "AST_NESTED_LOOP" in rule_ids
    assert "AST_DEEP_NESTING" in rule_ids
    assert "AST_BARE_EXCEPT" in rule_ids
    assert "AST_EMPTY_EXCEPT_PASS" in rule_ids
    assert all(f.origin == "static" and f.source == "ast" for f in result.findings)


def test_analyze_ast_never_executes_submitted_code(tmp_path: Path) -> None:
    marker = tmp_path / "should_not_exist.txt"
    payload = f"from pathlib import Path\nPath({str(marker)!r}).write_text('pwned')\n"
    result = analyze_ast(payload, filename="untrusted.py")
    assert result.metrics.syntax_valid is True
    assert not marker.exists()


def test_analyze_ast_rejects_empty_and_oversized() -> None:
    with pytest.raises(InputValidationError):
        analyze_ast("   ")
    with pytest.raises(InputValidationError):
        analyze_ast("x = 1\n" * 100, max_bytes=50)


# ---------------------------------------------------------------------------
# ruff_tool tests
# ---------------------------------------------------------------------------


def test_run_ruff_live_detects_unused_import() -> None:
    code = "import os\n\nx = 1\nprint(x)\n"
    result = run_ruff(code, filename="sample.py")
    assert any(f.evidence.rule_id == "F401" for f in result.findings)
    f401 = next(f for f in result.findings if f.evidence.rule_id == "F401")
    assert f401.origin == "static"
    assert f401.source == "ruff"
    assert f401.line_start == 1
    assert f401.evidence.excerpt == "import os"


def test_run_ruff_live_clean_code(sample_python_code: str) -> None:
    result = run_ruff(sample_python_code, filename="clean.py")
    assert result.findings == []
    assert result.return_code == 0


def test_run_ruff_live_syntax_error() -> None:
    bad_code = "def broken(:\n    pass\n"
    result = run_ruff(bad_code, filename="bad.py")
    assert result.return_code in (0, 1)
    assert len(result.findings) >= 1
    assert result.findings[0].source == "ruff"


def test_parse_ruff_json_preserves_evidence() -> None:
    sample_output = json.dumps(
        [
            {
                "code": "F821",
                "message": "Undefined name `missing_var`",
                "location": {"row": 2, "column": 7},
                "end_location": {"row": 2, "column": 18},
            }
        ]
    )
    findings = parse_ruff_json(sample_output, "x = 1\nprint(missing_var)\n")
    assert len(findings) == 1
    finding = findings[0]
    assert finding.category == "debug"
    assert finding.severity == "high"
    assert finding.evidence.rule_id == "F821"
    assert finding.evidence.excerpt == "print(missing_var)"


def test_run_ruff_uses_shell_false_and_timeout(sample_python_code: str) -> None:
    completed = subprocess.CompletedProcess(args=["ruff"], returncode=0, stdout="[]", stderr="")
    with patch("code_review_agent.tools.ruff_tool.subprocess.run", return_value=completed) as mock:
        run_ruff(sample_python_code, timeout_seconds=12.5)
        assert mock.call_args.kwargs["shell"] is False
        assert mock.call_args.kwargs["timeout"] == 12.5


def test_run_ruff_handles_timeout_and_failures(sample_python_code: str) -> None:
    with (
        patch(
            "code_review_agent.tools.ruff_tool.subprocess.run",
            side_effect=subprocess.TimeoutExpired(cmd="ruff", timeout=5),
        ),
        pytest.raises(ToolTimeoutError, match="Ruff timed out"),
    ):
        run_ruff(sample_python_code, timeout_seconds=5)

    with (
        patch(
            "code_review_agent.tools.ruff_tool.subprocess.run",
            side_effect=OSError("cannot spawn"),
        ),
        pytest.raises(StaticAnalysisError, match="Failed to execute Ruff"),
    ):
        run_ruff(sample_python_code)

    bad_exit = subprocess.CompletedProcess(args=["ruff"], returncode=2, stdout="", stderr="err")
    with (
        patch("code_review_agent.tools.ruff_tool.subprocess.run", return_value=bad_exit),
        pytest.raises(StaticAnalysisError, match="unexpected status 2"),
    ):
        run_ruff(sample_python_code)

    malformed = subprocess.CompletedProcess(args=["ruff"], returncode=0, stdout="{bad", stderr="")
    with (
        patch("code_review_agent.tools.ruff_tool.subprocess.run", return_value=malformed),
        pytest.raises(StaticAnalysisError, match="Malformed JSON"),
    ):
        run_ruff(sample_python_code)

    wrong_root = subprocess.CompletedProcess(args=["ruff"], returncode=0, stdout="{}", stderr="")
    with (
        patch("code_review_agent.tools.ruff_tool.subprocess.run", return_value=wrong_root),
        pytest.raises(StaticAnalysisError, match="expected list"),
    ):
        run_ruff(sample_python_code)


def test_run_ruff_rejects_empty_and_oversized() -> None:
    with pytest.raises(InputValidationError):
        run_ruff("")
    with pytest.raises(InputValidationError):
        run_ruff("x = 1\n" * 100, max_bytes=50)


# ---------------------------------------------------------------------------
# bandit_tool tests
# ---------------------------------------------------------------------------


def test_run_bandit_live_detects_security_issue() -> None:
    risky_code = (
        "import subprocess\n"
        "\n"
        "def run_cmd(cmd: str) -> None:\n"
        "    subprocess.run(cmd, shell=True, check=False)\n"
    )
    result = run_bandit(risky_code, filename="risky.py")
    assert any(f.evidence.rule_id == "B602" for f in result.findings)
    b602 = next(f for f in result.findings if f.evidence.rule_id == "B602")
    assert b602.origin == "static"
    assert b602.source == "bandit"
    assert b602.category == "security"
    assert b602.line_start == 4
    assert "subprocess.run" in (b602.evidence.excerpt or "")


def test_run_bandit_live_clean_code(sample_python_code: str) -> None:
    result = run_bandit(sample_python_code, filename="clean.py")
    assert result.findings == []
    assert result.tool_errors == []


def test_run_bandit_live_syntax_error_handled_gracefully() -> None:
    bad_code = "def broken(:\n    pass\n"
    result = run_bandit(bad_code, filename="bad.py")
    assert result.findings == []
    assert len(result.tool_errors) >= 1


def test_parse_bandit_json_preserves_metadata_and_evidence() -> None:
    payload = json.dumps(
        {
            "results": [
                {
                    "test_id": "B307",
                    "test_name": "blacklist",
                    "issue_text": (
                        "Use of possibly insecure function - "
                        "consider using safer ast.literal_eval."
                    ),
                    "issue_severity": "MEDIUM",
                    "issue_confidence": "HIGH",
                    "line_number": 2,
                    "line_range": [2],
                    "more_info": "https://bandit.readthedocs.io/en/latest/blacklists/blacklist_calls.html",
                    "code": "2 eval(user_input)\n",
                }
            ],
            "errors": [],
        }
    )
    findings, errors = parse_bandit_json(payload, "x = 1\neval(user_input)\n")
    assert errors == []
    assert len(findings) == 1
    finding = findings[0]
    assert finding.severity == "medium"
    assert finding.confidence == "high"
    assert finding.evidence.rule_id == "B307"
    assert finding.evidence.excerpt == "eval(user_input)"
    assert "B307" in (finding.evidence.raw_reference or "")


def test_run_bandit_uses_shell_false_and_timeout(sample_python_code: str) -> None:
    completed = subprocess.CompletedProcess(
        args=["bandit"],
        returncode=0,
        stdout='{"results": [], "errors": []}',
        stderr="",
    )
    with patch(
        "code_review_agent.tools.bandit_tool.subprocess.run", return_value=completed
    ) as mock:
        run_bandit(sample_python_code, timeout_seconds=9.5)
        assert mock.call_args.kwargs["shell"] is False
        assert mock.call_args.kwargs["timeout"] == 9.5


def test_run_bandit_handles_timeout_and_failures(sample_python_code: str) -> None:
    with (
        patch(
            "code_review_agent.tools.bandit_tool.subprocess.run",
            side_effect=subprocess.TimeoutExpired(cmd="bandit", timeout=4),
        ),
        pytest.raises(ToolTimeoutError, match="Bandit timed out"),
    ):
        run_bandit(sample_python_code, timeout_seconds=4)

    with (
        patch(
            "code_review_agent.tools.bandit_tool.subprocess.run",
            side_effect=OSError("missing binary"),
        ),
        pytest.raises(StaticAnalysisError, match="Failed to execute Bandit"),
    ):
        run_bandit(sample_python_code)

    bad_exit = subprocess.CompletedProcess(args=["bandit"], returncode=2, stdout="", stderr="boom")
    with (
        patch("code_review_agent.tools.bandit_tool.subprocess.run", return_value=bad_exit),
        pytest.raises(StaticAnalysisError, match="unexpected status 2"),
    ):
        run_bandit(sample_python_code)

    empty_out = subprocess.CompletedProcess(args=["bandit"], returncode=0, stdout="", stderr="")
    with (
        patch("code_review_agent.tools.bandit_tool.subprocess.run", return_value=empty_out),
        pytest.raises(StaticAnalysisError, match="without producing JSON"),
    ):
        run_bandit(sample_python_code)

    malformed = subprocess.CompletedProcess(
        args=["bandit"], returncode=0, stdout="{oops", stderr=""
    )
    with (
        patch("code_review_agent.tools.bandit_tool.subprocess.run", return_value=malformed),
        pytest.raises(StaticAnalysisError, match="Malformed JSON"),
    ):
        run_bandit(sample_python_code)

    wrong_root = subprocess.CompletedProcess(args=["bandit"], returncode=0, stdout="[]", stderr="")
    with (
        patch("code_review_agent.tools.bandit_tool.subprocess.run", return_value=wrong_root),
        pytest.raises(StaticAnalysisError, match="expected object"),
    ):
        run_bandit(sample_python_code)


def test_run_bandit_rejects_empty_and_oversized() -> None:
    with pytest.raises(InputValidationError):
        run_bandit("  ")
    with pytest.raises(InputValidationError):
        run_bandit("x = 1\n" * 100, max_bytes=50)
