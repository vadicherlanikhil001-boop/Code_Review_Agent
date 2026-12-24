"""Shared pytest fixtures for the AI Code Review Agent test suite."""

from __future__ import annotations

import pytest

from code_review_agent.schemas import CodeInput, Evidence, Finding


@pytest.fixture
def sample_python_code() -> str:
    """Clean, valid Python snippet for unit tests."""
    return (
        "def add(a: int, b: int) -> int:\n"
        '    """Return the sum of two integers."""\n'
        "    return a + b\n"
    )


@pytest.fixture
def sample_code_input(sample_python_code: str) -> CodeInput:
    return CodeInput(filename="math_utils.py", source_code=sample_python_code)


@pytest.fixture
def sample_static_finding() -> Finding:
    return Finding(
        id="ruff-F401-1",
        origin="static",
        source="ruff",
        category="quality",
        severity="low",
        title="Unused import `os`",
        description="The imported module `os` is never used.",
        recommendation="Remove the unused import.",
        line_start=1,
        line_end=1,
        evidence=Evidence(
            detail="Ruff reported F401 at line 1.",
            excerpt="import os",
            rule_id="F401",
        ),
        confidence="high",
    )


@pytest.fixture
def sample_llm_finding() -> Finding:
    return Finding(
        id="ollama-debug-1",
        origin="llm",
        source="ollama",
        category="debug",
        severity="medium",
        title="Potential ZeroDivisionError",
        description="Denominator is not checked for zero before division.",
        recommendation="Validate denominator before dividing.",
        line_start=2,
        line_end=2,
        evidence=Evidence(
            detail="Line 2 performs unchecked division by `b`.",
            excerpt="return a / b",
        ),
        confidence="medium",
    )
