"""Subprocess wrapper for deterministic Ruff static analysis."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from code_review_agent.exceptions import StaticAnalysisError, ToolTimeoutError
from code_review_agent.logging_config import get_logger
from code_review_agent.schemas import Category, Evidence, Finding, Severity
from code_review_agent.tools.safe_file import (
    DEFAULT_MAX_SOURCE_BYTES,
    extract_excerpt,
    temporary_python_file,
)

logger = get_logger("tools.ruff")

DEFAULT_TOOL_TIMEOUT_SECONDS = 30.0
_DEBUG_PREFIXES = ("E9", "F82", "F63", "F70", "B0")
_HIGH_SEVERITY_CODES = frozenset({"E999", "invalid-syntax", "F821", "F822", "F823"})
_INFO_PREFIXES = ("I", "W", "E501")


class RuffResult(BaseModel):
    """Structured outcome of a Ruff subprocess invocation."""

    model_config = ConfigDict(extra="forbid")

    tool_name: str = "ruff"
    findings: list[Finding] = Field(default_factory=list)
    return_code: int
    raw_stdout: str = ""
    raw_stderr: str = ""


def _resolve_ruff_executable() -> str:
    exe_name = "ruff.exe" if os.name == "nt" else "ruff"
    venv_candidate = Path(sys.executable).resolve().parent / exe_name
    if venv_candidate.is_file():
        return str(venv_candidate)

    found = shutil.which("ruff")
    if found:
        return found

    raise StaticAnalysisError(
        "Ruff executable not found in the active virtual environment or PATH",
        tool_name="ruff",
    )


def _classify_ruff_rule(rule_code: str) -> tuple[Category, Severity]:
    if rule_code == "invalid-syntax":
        return "debug", "high"
    if rule_code.startswith("S"):
        return "security", "medium"
    if rule_code.startswith("PERF"):
        return "performance", "low"
    if rule_code.startswith(_DEBUG_PREFIXES):
        severity: Severity = "high" if rule_code in _HIGH_SEVERITY_CODES else "medium"
        return "debug", severity
    if rule_code.startswith(_INFO_PREFIXES):
        return "quality", "info"
    return "quality", "low"


def _parse_int(value: Any) -> int | None:
    if isinstance(value, int) and value >= 1:
        return value
    return None


def parse_ruff_json(stdout: str, source_code: str) -> list[Finding]:
    """Parse Ruff JSON output into validated static Finding objects."""
    try:
        payload = json.loads(stdout)
    except json.JSONDecodeError as exc:
        raise StaticAnalysisError(
            f"Malformed JSON output from Ruff: {exc}",
            tool_name="ruff",
            context={"stdout_preview": stdout[:200]},
        ) from exc

    if not isinstance(payload, list):
        raise StaticAnalysisError(
            f"Unexpected Ruff JSON root type: expected list, got {type(payload).__name__}",
            tool_name="ruff",
        )

    findings: list[Finding] = []
    for item in payload:
        if not isinstance(item, dict):
            raise StaticAnalysisError(
                "Malformed Ruff diagnostic entry: expected object",
                tool_name="ruff",
            )

        raw_code = item.get("code")
        rule_id = str(raw_code).strip() if raw_code else "RUFF_DIAGNOSTIC"
        message = str(item.get("message") or "").strip() or f"Ruff reported {rule_id}"

        location = item.get("location") if isinstance(item.get("location"), dict) else {}
        end_loc = item.get("end_location") if isinstance(item.get("end_location"), dict) else {}

        line_start = _parse_int(location.get("row"))
        col_start = _parse_int(location.get("column"))
        line_end = _parse_int(end_loc.get("row"))
        if line_start is not None and (line_end is None or line_end < line_start):
            line_end = line_start

        category, severity = _classify_ruff_rule(rule_id)
        excerpt = extract_excerpt(source_code, line_start, line_end)
        loc_text = (
            f"line {line_start}, column {col_start}"
            if line_start is not None and col_start is not None
            else f"line {line_start}"
            if line_start is not None
            else "unknown location"
        )
        detail = f"Ruff rule {rule_id} at {loc_text}: {message}"

        fix_info = item.get("fix")
        recommendation = (
            str(fix_info.get("message")).strip()
            if isinstance(fix_info, dict) and fix_info.get("message")
            else f"Resolve Ruff rule {rule_id}: {message}"
        )

        digest = hashlib.sha1(
            f"{rule_id}:{line_start}:{col_start}:{message}".encode()
        ).hexdigest()[:8]
        finding_id = f"ruff-{rule_id}-{line_start or 0}-{digest}"

        findings.append(
            Finding(
                id=finding_id,
                origin="static",
                source="ruff",
                category=category,
                severity=severity,
                title=f"[{rule_id}] {message}",
                description=detail,
                recommendation=recommendation,
                line_start=line_start,
                line_end=line_end,
                evidence=Evidence(
                    detail=detail,
                    excerpt=excerpt,
                    rule_id=rule_id,
                    raw_reference=f"ruff:{rule_id}@{line_start or 0}:{col_start or 0}",
                ),
                confidence="high",
            )
        )

    return findings


def run_ruff(
    source_code: str,
    *,
    filename: str = "submission.py",
    max_bytes: int = DEFAULT_MAX_SOURCE_BYTES,
    timeout_seconds: float = DEFAULT_TOOL_TIMEOUT_SECONDS,
) -> RuffResult:
    """Run Ruff on an isolated temporary Python file using ``shell=False``."""
    executable = _resolve_ruff_executable()

    with temporary_python_file(source_code, filename=filename, max_bytes=max_bytes) as temp_path:
        cmd = [
            executable,
            "check",
            "--output-format",
            "json",
            "--no-fix",
            "--exit-zero",
            str(temp_path),
        ]
        logger.debug("Executing Ruff static check on temporary file %s", temp_path.name)
        try:
            proc = subprocess.run(
                cmd,
                shell=False,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise ToolTimeoutError(
                f"Ruff timed out after {timeout_seconds} seconds",
                tool_name="ruff",
                context={"timeout_seconds": timeout_seconds},
            ) from exc
        except OSError as exc:
            raise StaticAnalysisError(
                f"Failed to execute Ruff: {exc}",
                tool_name="ruff",
            ) from exc

    stdout = proc.stdout or ""
    stderr = proc.stderr or ""

    # Ruff exits 0 with --exit-zero, or 1 if diagnostics are found without it.
    if proc.returncode not in (0, 1):
        raise StaticAnalysisError(
            f"Ruff exited with unexpected status {proc.returncode}",
            tool_name="ruff",
            context={"return_code": proc.returncode, "stderr": stderr.strip()[:300]},
        )

    if not stdout.strip():
        if proc.returncode != 0:
            raise StaticAnalysisError(
                "Ruff failed without producing JSON output",
                tool_name="ruff",
                context={"return_code": proc.returncode, "stderr": stderr.strip()[:300]},
            )
        return RuffResult(
            findings=[],
            return_code=proc.returncode,
            raw_stdout="",
            raw_stderr=stderr,
        )

    findings = parse_ruff_json(stdout, source_code)
    logger.info("Ruff analysis complete: %d finding(s)", len(findings))
    return RuffResult(
        findings=findings,
        return_code=proc.returncode,
        raw_stdout=stdout,
        raw_stderr=stderr,
    )
