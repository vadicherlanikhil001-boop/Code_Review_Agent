"""Subprocess wrapper for deterministic Bandit security analysis."""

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
from code_review_agent.schemas import ConfidenceLevel, Evidence, Finding, Severity
from code_review_agent.tools.safe_file import (
    DEFAULT_MAX_SOURCE_BYTES,
    extract_excerpt,
    temporary_python_file,
)

logger = get_logger("tools.bandit")

DEFAULT_TOOL_TIMEOUT_SECONDS = 30.0
_SEVERITY_MAP: dict[str, Severity] = {
    "HIGH": "high",
    "MEDIUM": "medium",
    "LOW": "low",
}
_CONFIDENCE_MAP: dict[str, ConfidenceLevel] = {
    "HIGH": "high",
    "MEDIUM": "medium",
    "LOW": "low",
}


class BanditResult(BaseModel):
    """Structured outcome of a Bandit subprocess invocation."""

    model_config = ConfigDict(extra="forbid")

    tool_name: str = "bandit"
    findings: list[Finding] = Field(default_factory=list)
    tool_errors: list[str] = Field(default_factory=list)
    return_code: int
    raw_stdout: str = ""
    raw_stderr: str = ""


def _resolve_bandit_executable() -> str:
    exe_name = "bandit.exe" if os.name == "nt" else "bandit"
    venv_candidate = Path(sys.executable).resolve().parent / exe_name
    if venv_candidate.is_file():
        return str(venv_candidate)

    found = shutil.which("bandit")
    if found:
        return found

    raise StaticAnalysisError(
        "Bandit executable not found in the active virtual environment or PATH",
        tool_name="bandit",
    )


def _parse_int(value: Any) -> int | None:
    if isinstance(value, int) and value >= 1:
        return value
    return None


def _extract_line_bounds(item: dict[str, Any]) -> tuple[int | None, int | None]:
    line_start = _parse_int(item.get("line_number"))
    line_range = item.get("line_range")
    if isinstance(line_range, list):
        valid_lines = [val for val in line_range if isinstance(val, int) and val >= 1]
        if valid_lines:
            start = line_start if line_start is not None else min(valid_lines)
            end = max(max(valid_lines), start)
            return start, end
    return line_start, line_start


def parse_bandit_json(stdout: str, source_code: str) -> tuple[list[Finding], list[str]]:
    """Parse Bandit JSON output into validated static Finding objects and tool errors."""
    try:
        payload = json.loads(stdout)
    except json.JSONDecodeError as exc:
        raise StaticAnalysisError(
            f"Malformed JSON output from Bandit: {exc}",
            tool_name="bandit",
            context={"stdout_preview": stdout[:200]},
        ) from exc

    if not isinstance(payload, dict):
        raise StaticAnalysisError(
            f"Unexpected Bandit JSON root type: expected object, got {type(payload).__name__}",
            tool_name="bandit",
        )

    raw_results = payload.get("results", [])
    if not isinstance(raw_results, list):
        raise StaticAnalysisError(
            "Malformed Bandit JSON: 'results' must be a list",
            tool_name="bandit",
        )

    raw_errors = payload.get("errors", [])
    tool_errors: list[str] = []
    if isinstance(raw_errors, list):
        for err in raw_errors:
            if isinstance(err, dict):
                reason = str(err.get("reason") or err).strip()
                if reason:
                    tool_errors.append(reason)
            elif err:
                tool_errors.append(str(err).strip())

    findings: list[Finding] = []
    for item in raw_results:
        if not isinstance(item, dict):
            raise StaticAnalysisError(
                "Malformed Bandit result entry: expected object",
                tool_name="bandit",
            )

        rule_id = str(item.get("test_id") or "BANDIT_ISSUE").strip()
        test_name = str(item.get("test_name") or "").strip()
        issue_text = str(item.get("issue_text") or "").strip() or f"Bandit reported {rule_id}"
        raw_severity = str(item.get("issue_severity") or "").upper()
        raw_confidence = str(item.get("issue_confidence") or "").upper()
        more_info = str(item.get("more_info") or "").strip()

        severity: Severity = _SEVERITY_MAP.get(raw_severity, "info")
        confidence: ConfidenceLevel | None = _CONFIDENCE_MAP.get(raw_confidence)
        line_start, line_end = _extract_line_bounds(item)

        excerpt = extract_excerpt(source_code, line_start, line_end)
        if not excerpt:
            bandit_code = str(item.get("code") or "").strip()
            excerpt = bandit_code[:240] or None

        loc_text = f"line {line_start}" if line_start is not None else "unknown location"
        detail = (
            f"Bandit rule {rule_id} ({raw_severity or 'UNKNOWN'} severity, "
            f"{raw_confidence or 'UNKNOWN'} confidence) at {loc_text}: {issue_text}"
        )
        raw_ref_parts = [f"bandit:{rule_id}"]
        if test_name:
            raw_ref_parts.append(f"({test_name})")
        if more_info:
            raw_ref_parts.append(f"| {more_info}")
        raw_reference = " ".join(raw_ref_parts)

        recommendation = (
            f"Review and remediate Bandit rule {rule_id}: {issue_text}"
            + (f" Reference: {more_info}" if more_info else "")
        )

        digest = hashlib.sha1(f"{rule_id}:{line_start}:{issue_text}".encode()).hexdigest()[:8]
        finding_id = f"bandit-{rule_id}-{line_start or 0}-{digest}"

        findings.append(
            Finding(
                id=finding_id,
                origin="static",
                source="bandit",
                category="security",
                severity=severity,
                title=f"[{rule_id}] {test_name or issue_text}",
                description=detail,
                recommendation=recommendation,
                line_start=line_start,
                line_end=line_end,
                evidence=Evidence(
                    detail=detail,
                    excerpt=excerpt,
                    rule_id=rule_id,
                    raw_reference=raw_reference,
                ),
                confidence=confidence,
            )
        )

    return findings, tool_errors


def run_bandit(
    source_code: str,
    *,
    filename: str = "submission.py",
    max_bytes: int = DEFAULT_MAX_SOURCE_BYTES,
    timeout_seconds: float = DEFAULT_TOOL_TIMEOUT_SECONDS,
) -> BanditResult:
    """Run Bandit on an isolated temporary Python file using ``shell=False``."""
    executable = _resolve_bandit_executable()

    with temporary_python_file(source_code, filename=filename, max_bytes=max_bytes) as temp_path:
        cmd = [executable, "-f", "json", "-q", str(temp_path)]
        logger.debug("Executing Bandit security scan on temporary file %s", temp_path.name)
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
                f"Bandit timed out after {timeout_seconds} seconds",
                tool_name="bandit",
                context={"timeout_seconds": timeout_seconds},
            ) from exc
        except OSError as exc:
            raise StaticAnalysisError(
                f"Failed to execute Bandit: {exc}",
                tool_name="bandit",
            ) from exc

    stdout = proc.stdout or ""
    stderr = proc.stderr or ""

    # Bandit returns 0 (clean), 1 (issues found), or >=2 (execution error).
    if proc.returncode not in (0, 1):
        raise StaticAnalysisError(
            f"Bandit exited with unexpected status {proc.returncode}",
            tool_name="bandit",
            context={"return_code": proc.returncode, "stderr": stderr.strip()[:300]},
        )

    if not stdout.strip():
        raise StaticAnalysisError(
            "Bandit exited without producing JSON output",
            tool_name="bandit",
            context={"return_code": proc.returncode, "stderr": stderr.strip()[:300]},
        )

    findings, tool_errors = parse_bandit_json(stdout, source_code)
    logger.info(
        "Bandit analysis complete: %d finding(s), %d tool error(s)",
        len(findings),
        len(tool_errors),
    )
    return BanditResult(
        findings=findings,
        tool_errors=tool_errors,
        return_code=proc.returncode,
        raw_stdout=stdout,
        raw_stderr=stderr,
    )
