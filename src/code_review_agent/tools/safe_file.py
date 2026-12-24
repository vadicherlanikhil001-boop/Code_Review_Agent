"""Safe temporary file management for static analysis of Python source code.

User-submitted code is written as UTF-8 bytes inside an isolated temporary
directory for read-only inspection by static analysis tools (Ruff, Bandit).
Submitted code is never executed or imported.
"""

from __future__ import annotations

import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from code_review_agent.exceptions import InputValidationError, StaticAnalysisError
from code_review_agent.logging_config import get_logger

logger = get_logger("tools.safe_file")

DEFAULT_MAX_SOURCE_BYTES = 200_000


def validate_python_source(
    source_code: str,
    *,
    filename: str = "submission.py",
    max_bytes: int = DEFAULT_MAX_SOURCE_BYTES,
) -> tuple[str, bytes]:
    """Validate Python source metadata, content, and byte size.

    Returns a sanitized basename ending in ``.py`` and UTF-8 encoded bytes.
    """
    if max_bytes <= 0:
        raise InputValidationError(
            "max_bytes must be a positive integer",
            context={"max_bytes": max_bytes},
        )

    if not isinstance(filename, str):
        raise InputValidationError("filename must be a string")

    raw_name = filename.strip().replace("\\", "/")
    if "\x00" in raw_name:
        raise InputValidationError("filename must not contain null bytes")
    safe_name = Path(raw_name).name
    if not safe_name or safe_name in {".", ".."} or not safe_name.lower().endswith(".py"):
        raise InputValidationError(
            "Only valid Python (.py) filenames are supported",
            context={"filename": filename},
        )

    if not isinstance(source_code, str):
        raise InputValidationError("source_code must be a string")
    if "\x00" in source_code:
        raise InputValidationError("source_code must not contain null bytes")
    if not source_code.strip():
        raise InputValidationError("source_code must not be empty or whitespace only")

    try:
        encoded = source_code.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise InputValidationError(
            "source_code must be valid UTF-8 text",
            context={"error": str(exc)},
        ) from exc

    if len(encoded) > max_bytes:
        raise InputValidationError(
            f"source_code size ({len(encoded)} bytes) exceeds limit ({max_bytes} bytes)",
            context={"actual_bytes": len(encoded), "max_bytes": max_bytes},
        )

    return safe_name, encoded


@contextmanager
def temporary_python_file(
    source_code: str,
    *,
    filename: str = "submission.py",
    max_bytes: int = DEFAULT_MAX_SOURCE_BYTES,
) -> Iterator[Path]:
    """Write validated Python source to an isolated temp directory and clean it up.

    The yielded file path exists only inside the context manager block and is
    intended solely for deterministic static-analysis tools.
    """
    safe_name, encoded = validate_python_source(
        source_code,
        filename=filename,
        max_bytes=max_bytes,
    )

    try:
        temp_dir_ctx = tempfile.TemporaryDirectory(prefix="code_review_")
    except OSError as exc:
        raise StaticAnalysisError(
            f"Failed to create temporary directory: {exc}",
            tool_name="safe_file",
        ) from exc

    with temp_dir_ctx as temp_dir:
        target_path = Path(temp_dir) / safe_name
        try:
            target_path.write_bytes(encoded)
        except OSError as exc:
            raise StaticAnalysisError(
                f"Failed to write temporary Python file: {exc}",
                tool_name="safe_file",
            ) from exc

        logger.debug(
            "Created temporary Python file for static analysis (%d bytes)",
            len(encoded),
        )
        yield target_path


def extract_excerpt(
    source_code: str,
    line_start: int | None,
    line_end: int | None = None,
    *,
    max_chars: int = 240,
) -> str | None:
    """Return stripped source line(s) for evidence without raising on bad indices."""
    if line_start is None or line_start < 1:
        return None
    lines = source_code.splitlines()
    if line_start > len(lines):
        return None

    end = line_start if line_end is None else max(line_start, line_end)
    end = min(end, len(lines))
    snippet = "\n".join(line.rstrip() for line in lines[line_start - 1 : end]).strip()
    if not snippet:
        return None
    if len(snippet) > max_chars:
        return snippet[: max_chars - 3].rstrip() + "..."
    return snippet
