"""Safe, read-only loader for Python project folders, multi-file uploads, and ZIPs.

Reads UTF-8 Python source text only. Never executes code, never writes into the
scanned folder, and protects against path traversal, symlink escapes, zip-slip,
and oversized/binary payloads.
"""

from __future__ import annotations

import io
import os
import stat
import zipfile
from collections.abc import Sequence
from pathlib import Path, PurePosixPath

from pydantic import BaseModel, ConfigDict, Field

from code_review_agent.exceptions import InputValidationError
from code_review_agent.logging_config import get_logger
from code_review_agent.schemas import CodeInput, ProjectInputMode, SkippedFile
from code_review_agent.tools.safe_file import DEFAULT_MAX_SOURCE_BYTES, validate_python_source

logger = get_logger("tools.project_loader")

DEFAULT_MAX_PROJECT_FILES = 100
DEFAULT_MAX_PROJECT_TOTAL_BYTES = 5_000_000

DEFAULT_EXCLUDED_DIRS: frozenset[str] = frozenset(
    {
        ".venv",
        "venv",
        "env",
        "__pycache__",
        ".git",
        ".hg",
        ".svn",
        "node_modules",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        ".tox",
        "dist",
        "build",
        "htmlcov",
    }
)


class ProjectLoadResult(BaseModel):
    """Collected Python source inputs and transparent list of skipped entries."""

    model_config = ConfigDict(extra="forbid")

    project_name: str
    input_mode: ProjectInputMode
    files: list[CodeInput] = Field(default_factory=list)
    skipped_files: list[SkippedFile] = Field(default_factory=list)
    total_bytes: int = Field(default=0, ge=0)


def _is_excluded_dir_name(name: str, excluded_dirs: frozenset[str]) -> bool:
    return name in excluded_dirs or name.endswith(".egg-info")


def _sanitize_relative_path(raw_path: str) -> str | None:
    """Return a clean POSIX relative path, or None if unsafe/traversal."""
    if not raw_path or "\x00" in raw_path:
        return None
    normalized = raw_path.strip().replace("\\", "/")
    if not normalized or normalized.startswith("/"):
        return None
    # Block Windows drive letters such as C:/...
    if len(normalized) >= 2 and normalized[1] == ":" and normalized[0].isalpha():
        return None
    parts = PurePosixPath(normalized).parts
    if not parts or any(part in {"", ".", ".."} for part in parts):
        return None
    return "/".join(parts)


def _try_accept_bytes(
    raw_bytes: bytes,
    *,
    rel_path: str,
    max_file_bytes: int,
    max_total_bytes: int,
    current_total: int,
    skipped: list[SkippedFile],
) -> tuple[CodeInput | None, int]:
    """Validate file bytes and return ``(CodeInput, added_bytes)`` or record skip reason."""
    if len(raw_bytes) > max_file_bytes:
        skipped.append(
            SkippedFile(
                path=rel_path,
                reason=f"Exceeds per-file limit ({len(raw_bytes)} > {max_file_bytes} bytes).",
            )
        )
        return None, 0

    if current_total + len(raw_bytes) > max_total_bytes:
        skipped.append(
            SkippedFile(
                path=rel_path,
                reason=f"Exceeds total project byte limit ({max_total_bytes} bytes).",
            )
        )
        return None, 0

    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        skipped.append(SkippedFile(path=rel_path, reason="Not valid UTF-8 text."))
        return None, 0

    try:
        validate_python_source(text, filename=rel_path, max_bytes=max_file_bytes)
    except InputValidationError as exc:
        skipped.append(SkippedFile(path=rel_path, reason=exc.message))
        return None, 0

    return CodeInput(filename=rel_path, source_code=text), len(raw_bytes)


def load_project_from_folder(
    folder_path: str | Path,
    *,
    max_files: int = DEFAULT_MAX_PROJECT_FILES,
    max_file_bytes: int = DEFAULT_MAX_SOURCE_BYTES,
    max_total_bytes: int = DEFAULT_MAX_PROJECT_TOTAL_BYTES,
    excluded_dirs: frozenset[str] = DEFAULT_EXCLUDED_DIRS,
) -> ProjectLoadResult:
    """Safely scan a local folder recursively for Python (``.py``) files (read-only)."""
    raw_str = str(folder_path).strip().strip('"').strip("'")
    if not raw_str:
        raise InputValidationError("Folder path must not be empty.")

    root = Path(raw_str).expanduser()
    if not root.exists():
        raise InputValidationError(
            f"Folder does not exist: {raw_str}",
            context={"folder_path": raw_str},
        )
    if not root.is_dir():
        raise InputValidationError(
            f"Path is not a directory: {raw_str}",
            context={"folder_path": raw_str},
        )

    root_resolved = root.resolve()
    files: list[CodeInput] = []
    skipped: list[SkippedFile] = []
    total_bytes = 0

    for current_dir, dirnames, filenames in os.walk(root_resolved, followlinks=False):
        # Prune excluded directories in-place so os.walk never descends into them.
        kept_dirs: list[str] = []
        for dirname in sorted(dirnames):
            dir_full = Path(current_dir) / dirname
            rel_dir = dir_full.relative_to(root_resolved).as_posix()
            if _is_excluded_dir_name(dirname, excluded_dirs):
                skipped.append(SkippedFile(path=f"{rel_dir}/", reason="Excluded directory."))
                continue
            if dir_full.is_symlink():
                skipped.append(
                    SkippedFile(path=f"{rel_dir}/", reason="Symlinked directory skipped.")
                )
                continue
            kept_dirs.append(dirname)
        dirnames[:] = kept_dirs

        for filename in sorted(filenames):
            file_path = Path(current_dir) / filename
            rel_posix = file_path.relative_to(root_resolved).as_posix()

            if not filename.lower().endswith(".py"):
                continue

            if file_path.is_symlink():
                skipped.append(SkippedFile(path=rel_posix, reason="Symlink skipped."))
                continue

            try:
                resolved_file = file_path.resolve()
                resolved_file.relative_to(root_resolved)
            except (OSError, ValueError):
                skipped.append(
                    SkippedFile(path=rel_posix, reason="Path resolves outside project root.")
                )
                continue

            if len(files) >= max_files:
                skipped.append(
                    SkippedFile(
                        path=rel_posix,
                        reason=f"Reached max_project_files limit ({max_files}).",
                    )
                )
                continue

            try:
                size = resolved_file.stat().st_size
                if size > max_file_bytes:
                    skipped.append(
                        SkippedFile(
                            path=rel_posix,
                            reason=f"Exceeds per-file limit ({size} > {max_file_bytes} bytes).",
                        )
                    )
                    continue
                raw_bytes = resolved_file.read_bytes()
            except OSError as exc:
                skipped.append(SkippedFile(path=rel_posix, reason=f"Read error: {exc}"))
                continue

            code_input, added = _try_accept_bytes(
                raw_bytes,
                rel_path=rel_posix,
                max_file_bytes=max_file_bytes,
                max_total_bytes=max_total_bytes,
                current_total=total_bytes,
                skipped=skipped,
            )
            if code_input is not None:
                files.append(code_input)
                total_bytes += added

    files.sort(key=lambda item: item.filename)
    logger.info(
        "Loaded %d Python file(s) from folder %s (%d skipped, %d bytes)",
        len(files),
        root_resolved.name,
        len(skipped),
        total_bytes,
    )
    return ProjectLoadResult(
        project_name=root_resolved.name or raw_str,
        input_mode="folder",
        files=files,
        skipped_files=skipped,
        total_bytes=total_bytes,
    )


def load_project_from_uploaded_files(
    uploaded_items: Sequence[tuple[str, bytes]],
    *,
    project_name: str = "uploaded_files",
    max_files: int = DEFAULT_MAX_PROJECT_FILES,
    max_file_bytes: int = DEFAULT_MAX_SOURCE_BYTES,
    max_total_bytes: int = DEFAULT_MAX_PROJECT_TOTAL_BYTES,
) -> ProjectLoadResult:
    """Load multiple uploaded ``(filename, raw_bytes)`` Python files safely."""
    files: list[CodeInput] = []
    skipped: list[SkippedFile] = []
    seen_paths: set[str] = set()
    total_bytes = 0

    for raw_name, raw_bytes in uploaded_items:
        safe_rel = _sanitize_relative_path(raw_name)
        if safe_rel is None:
            skipped.append(SkippedFile(path=raw_name, reason="Unsafe or invalid path."))
            continue
        if not safe_rel.lower().endswith(".py"):
            skipped.append(SkippedFile(path=safe_rel, reason="Non-Python file skipped."))
            continue
        if safe_rel in seen_paths:
            skipped.append(SkippedFile(path=safe_rel, reason="Duplicate filename skipped."))
            continue
        if len(files) >= max_files:
            skipped.append(
                SkippedFile(
                    path=safe_rel,
                    reason=f"Skipped because max_project_files limit ({max_files}) was reached.",
                )
            )
            continue

        code_input, added = _try_accept_bytes(
            raw_bytes,
            rel_path=safe_rel,
            max_file_bytes=max_file_bytes,
            max_total_bytes=max_total_bytes,
            current_total=total_bytes,
            skipped=skipped,
        )
        if code_input is not None:
            seen_paths.add(safe_rel)
            files.append(code_input)
            total_bytes += added

    files.sort(key=lambda item: item.filename)
    return ProjectLoadResult(
        project_name=project_name.strip() or "uploaded_files",
        input_mode="multi_file",
        files=files,
        skipped_files=skipped,
        total_bytes=total_bytes,
    )


def load_project_from_zip(
    zip_bytes: bytes,
    *,
    project_name: str = "uploaded_project.zip",
    max_files: int = DEFAULT_MAX_PROJECT_FILES,
    max_file_bytes: int = DEFAULT_MAX_SOURCE_BYTES,
    max_total_bytes: int = DEFAULT_MAX_PROJECT_TOTAL_BYTES,
    excluded_dirs: frozenset[str] = DEFAULT_EXCLUDED_DIRS,
) -> ProjectLoadResult:
    """Safely read Python files from a ZIP archive in memory (never extracts to disk)."""
    if not zip_bytes:
        raise InputValidationError("Uploaded ZIP archive is empty.")

    try:
        archive = zipfile.ZipFile(io.BytesIO(zip_bytes), mode="r")
    except zipfile.BadZipFile as exc:
        raise InputValidationError(f"Invalid ZIP archive: {exc}") from exc

    files: list[CodeInput] = []
    skipped: list[SkippedFile] = []
    seen_paths: set[str] = set()
    total_bytes = 0

    with archive:
        for info in sorted(archive.infolist(), key=lambda entry: entry.filename):
            if info.is_dir():
                continue

            safe_rel = _sanitize_relative_path(info.filename)
            if safe_rel is None:
                skipped.append(
                    SkippedFile(path=info.filename, reason="Blocked unsafe archive path.")
                )
                continue

            mode = info.external_attr >> 16
            if stat.S_ISLNK(mode):
                skipped.append(SkippedFile(path=safe_rel, reason="Archive symlink skipped."))
                continue

            parts = PurePosixPath(safe_rel).parts
            if any(_is_excluded_dir_name(part, excluded_dirs) for part in parts[:-1]):
                skipped.append(SkippedFile(path=safe_rel, reason="Inside excluded directory."))
                continue

            if not safe_rel.lower().endswith(".py"):
                continue

            if safe_rel in seen_paths:
                skipped.append(SkippedFile(path=safe_rel, reason="Duplicate archive path skipped."))
                continue

            if len(files) >= max_files:
                skipped.append(
                    SkippedFile(
                        path=safe_rel,
                        reason=f"Reached max_project_files limit ({max_files}).",
                    )
                )
                continue

            if info.file_size > max_file_bytes:
                skipped.append(
                    SkippedFile(
                        path=safe_rel,
                        reason=(
                            f"Exceeds per-file limit ({info.file_size} > {max_file_bytes} bytes)."
                        ),
                    )
                )
                continue

            # Guard against inaccurate ZIP header sizes (zip-bomb protection).
            with archive.open(info, mode="r") as stream:
                raw_bytes = stream.read(max_file_bytes + 1)

            code_input, added = _try_accept_bytes(
                raw_bytes,
                rel_path=safe_rel,
                max_file_bytes=max_file_bytes,
                max_total_bytes=max_total_bytes,
                current_total=total_bytes,
                skipped=skipped,
            )
            if code_input is not None:
                seen_paths.add(safe_rel)
                files.append(code_input)
                total_bytes += added

    files.sort(key=lambda item: item.filename)
    logger.info(
        "Loaded %d Python file(s) from ZIP %s (%d skipped, %d bytes)",
        len(files),
        project_name,
        len(skipped),
        total_bytes,
    )
    return ProjectLoadResult(
        project_name=project_name.strip() or "uploaded_project.zip",
        input_mode="zip",
        files=files,
        skipped_files=skipped,
        total_bytes=total_bytes,
    )
