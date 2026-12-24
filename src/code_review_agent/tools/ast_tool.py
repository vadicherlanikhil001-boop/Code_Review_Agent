"""Pure AST static analysis for Python source code.

Uses only Python's standard ``ast.parse()`` and AST traversal. Submitted code
is never executed, compiled for execution, or imported.
"""

from __future__ import annotations

import ast
import hashlib

from pydantic import BaseModel, ConfigDict, Field

from code_review_agent.logging_config import get_logger
from code_review_agent.schemas import Evidence, Finding
from code_review_agent.tools.safe_file import (
    DEFAULT_MAX_SOURCE_BYTES,
    extract_excerpt,
    validate_python_source,
)

logger = get_logger("tools.ast")

CONTROL_FLOW_NODES = (
    ast.If,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.With,
    ast.AsyncWith,
    ast.Try,
    ast.TryStar,
    ast.Match,
)
LOOP_NODES = (ast.For, ast.AsyncFor, ast.While)
BRANCH_NODES = (
    ast.If,
    ast.IfExp,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.ExceptHandler,
    ast.With,
    ast.AsyncWith,
    ast.Assert,
    ast.comprehension,
    ast.match_case,
)

DEFAULT_DEEP_NESTING_THRESHOLD = 4
DEFAULT_NESTED_LOOP_THRESHOLD = 2


class ASTMetrics(BaseModel):
    """Objective structural metrics derived exclusively from Python's AST."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    syntax_valid: bool
    line_count: int = Field(ge=0)
    non_empty_line_count: int = Field(ge=0)
    function_count: int = Field(default=0, ge=0)
    class_count: int = Field(default=0, ge=0)
    import_count: int = Field(default=0, ge=0)
    max_nesting_depth: int = Field(default=0, ge=0)
    max_loop_nesting_depth: int = Field(default=0, ge=0)
    branch_count: int = Field(default=0, ge=0)
    cyclomatic_complexity_estimate: int = Field(default=0, ge=0)
    max_function_length: int = Field(default=0, ge=0)
    syntax_error_line: int | None = None
    syntax_error_message: str | None = None


class ASTAnalysisResult(BaseModel):
    """Result returned by pure AST analysis."""

    model_config = ConfigDict(extra="forbid")

    metrics: ASTMetrics
    findings: list[Finding] = Field(default_factory=list)


def _make_finding_id(rule_id: str, line_start: int | None, detail: str) -> str:
    digest = hashlib.sha1(f"{rule_id}:{line_start}:{detail}".encode()).hexdigest()[:8]
    return f"ast-{rule_id}-{line_start or 0}-{digest}"


class _StructureVisitor(ast.NodeVisitor):
    """Collect objective AST metrics and evidence-backed structural findings."""

    def __init__(
        self,
        source_code: str,
        *,
        deep_nesting_threshold: int,
        nested_loop_threshold: int,
    ) -> None:
        self._source_code = source_code
        self._deep_nesting_threshold = deep_nesting_threshold
        self._nested_loop_threshold = nested_loop_threshold

        self.function_count = 0
        self.class_count = 0
        self.import_count = 0
        self.max_nesting_depth = 0
        self.max_loop_nesting_depth = 0
        self.branch_count = 0
        self.max_function_length = 0
        self.findings: list[Finding] = []

        self._nesting_depth = 0
        self._loop_depth = 0

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self.function_count += 1
        end_lineno = getattr(node, "end_lineno", None)
        if end_lineno is not None and end_lineno >= node.lineno:
            length = end_lineno - node.lineno + 1
            self.max_function_length = max(self.max_function_length, length)
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_function(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.class_count += 1
        self.generic_visit(node)

    def visit_Import(self, node: ast.Import) -> None:
        self.import_count += len(node.names)
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        self.import_count += len(node.names)
        self.generic_visit(node)

    def visit_BoolOp(self, node: ast.BoolOp) -> None:
        self.branch_count += max(0, len(node.values) - 1)
        self.generic_visit(node)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        self.branch_count += 1
        line_start = getattr(node, "lineno", None)
        line_end = getattr(node, "end_lineno", line_start)
        excerpt = extract_excerpt(self._source_code, line_start, line_start)

        if node.type is None:
            detail = (
                f"Bare `except:` clause detected at line {line_start}; "
                "catches SystemExit and KeyboardInterrupt as well as standard errors."
            )
            self.findings.append(
                Finding(
                    id=_make_finding_id("AST_BARE_EXCEPT", line_start, detail),
                    origin="static",
                    source="ast",
                    category="debug",
                    severity="medium",
                    title="Bare `except:` clause",
                    description=detail,
                    recommendation=(
                        "Catch specific exception types (for example `except ValueError:`) "
                        "or `except Exception:` when broad handling is genuinely required."
                    ),
                    line_start=line_start,
                    line_end=line_end,
                    evidence=Evidence(
                        detail=detail,
                        excerpt=excerpt,
                        rule_id="AST_BARE_EXCEPT",
                        raw_reference=f"ast:ExceptHandler@line:{line_start}",
                    ),
                    confidence="high",
                )
            )

        if len(node.body) == 1 and isinstance(node.body[0], ast.Pass):
            detail = (
                f"Exception handler at line {line_start} contains only `pass`, "
                "silently discarding raised exceptions."
            )
            self.findings.append(
                Finding(
                    id=_make_finding_id("AST_EMPTY_EXCEPT_PASS", line_start, detail),
                    origin="static",
                    source="ast",
                    category="debug",
                    severity="medium",
                    title="Exception silently swallowed with `pass`",
                    description=detail,
                    recommendation=(
                        "Log the exception, re-raise it, or handle it explicitly instead of "
                        "ignoring it silently."
                    ),
                    line_start=line_start,
                    line_end=line_end,
                    evidence=Evidence(
                        detail=detail,
                        excerpt=extract_excerpt(self._source_code, line_start, line_end),
                        rule_id="AST_EMPTY_EXCEPT_PASS",
                        raw_reference=f"ast:ExceptHandlerPass@line:{line_start}",
                    ),
                    confidence="high",
                )
            )

        self.generic_visit(node)

    def generic_visit(self, node: ast.AST) -> None:
        if isinstance(node, BRANCH_NODES) and not isinstance(node, ast.ExceptHandler):
            self.branch_count += 1

        is_control = isinstance(node, CONTROL_FLOW_NODES)
        is_loop = isinstance(node, LOOP_NODES)

        if is_control:
            self._nesting_depth += 1
            self.max_nesting_depth = max(self.max_nesting_depth, self._nesting_depth)
            if self._nesting_depth == self._deep_nesting_threshold:
                line_start = getattr(node, "lineno", None)
                line_end = getattr(node, "end_lineno", line_start)
                detail = (
                    f"Control-flow nesting reached depth {self._nesting_depth} at line "
                    f"{line_start} (threshold: {self._deep_nesting_threshold})."
                )
                self.findings.append(
                    Finding(
                        id=_make_finding_id("AST_DEEP_NESTING", line_start, detail),
                        origin="static",
                        source="ast",
                        category="quality",
                        severity="medium",
                        title=f"Deep control-flow nesting (depth {self._nesting_depth})",
                        description=detail,
                        recommendation=(
                            "Reduce nesting using early returns, guard clauses, or helper "
                            "functions to improve readability and maintainability."
                        ),
                        line_start=line_start,
                        line_end=line_end,
                        evidence=Evidence(
                            detail=detail,
                            excerpt=extract_excerpt(self._source_code, line_start, line_start),
                            rule_id="AST_DEEP_NESTING",
                            raw_reference=f"ast:NestingDepth={self._nesting_depth}@line:{line_start}",
                        ),
                        confidence="high",
                    )
                )

        if is_loop:
            self._loop_depth += 1
            self.max_loop_nesting_depth = max(self.max_loop_nesting_depth, self._loop_depth)
            if self._loop_depth >= self._nested_loop_threshold:
                line_start = getattr(node, "lineno", None)
                line_end = getattr(node, "end_lineno", line_start)
                detail = (
                    f"Loop nested at depth {self._loop_depth} at line {line_start}. "
                    "Depending on input sizes, nested loops can increase runtime complexity."
                )
                self.findings.append(
                    Finding(
                        id=_make_finding_id("AST_NESTED_LOOP", line_start, detail),
                        origin="static",
                        source="ast",
                        category="performance",
                        severity="medium",
                        title=f"Nested loop detected (depth {self._loop_depth})",
                        description=detail,
                        recommendation=(
                            "Verify input bounds and consider sets, dictionaries, or algorithmic "
                            "refactoring if the loops iterate over large collections."
                        ),
                        line_start=line_start,
                        line_end=line_end,
                        evidence=Evidence(
                            detail=detail,
                            excerpt=extract_excerpt(self._source_code, line_start, line_start),
                            rule_id="AST_NESTED_LOOP",
                            raw_reference=f"ast:LoopDepth={self._loop_depth}@line:{line_start}",
                        ),
                        confidence="medium",
                    )
                )

        try:
            super().generic_visit(node)
        finally:
            if is_loop:
                self._loop_depth -= 1
            if is_control:
                self._nesting_depth -= 1


def analyze_ast(
    source_code: str,
    *,
    filename: str = "submission.py",
    max_bytes: int = DEFAULT_MAX_SOURCE_BYTES,
    deep_nesting_threshold: int = DEFAULT_DEEP_NESTING_THRESHOLD,
    nested_loop_threshold: int = DEFAULT_NESTED_LOOP_THRESHOLD,
) -> ASTAnalysisResult:
    """Parse Python source strictly with ``ast.parse()`` and compute metrics/findings."""
    safe_name, _ = validate_python_source(source_code, filename=filename, max_bytes=max_bytes)

    lines = source_code.splitlines()
    line_count = len(lines)
    non_empty_line_count = sum(1 for line in lines if line.strip())

    try:
        tree = ast.parse(source_code, filename=safe_name)
    except SyntaxError as exc:
        err_line = exc.lineno if exc.lineno and exc.lineno >= 1 else None
        err_msg = exc.msg or "Invalid Python syntax"
        excerpt = extract_excerpt(source_code, err_line, err_line)
        offset_note = f", column {exc.offset}" if exc.offset else ""
        detail = f"Python syntax error at line {err_line}{offset_note}: {err_msg}"
        finding = Finding(
            id=_make_finding_id("AST_SYNTAX_ERROR", err_line, detail),
            origin="static",
            source="ast",
            category="debug",
            severity="high",
            title="Python syntax error",
            description=detail,
            recommendation="Fix the syntax error so Python can parse and analyze the file.",
            line_start=err_line,
            line_end=err_line,
            evidence=Evidence(
                detail=detail,
                excerpt=excerpt,
                rule_id="AST_SYNTAX_ERROR",
                raw_reference=f"ast:SyntaxError@line:{err_line}{offset_note}",
            ),
            confidence="high",
        )
        metrics = ASTMetrics(
            syntax_valid=False,
            line_count=line_count,
            non_empty_line_count=non_empty_line_count,
            syntax_error_line=err_line,
            syntax_error_message=err_msg,
        )
        logger.info("AST syntax error detected in %s at line %s", safe_name, err_line)
        return ASTAnalysisResult(metrics=metrics, findings=[finding])

    visitor = _StructureVisitor(
        source_code,
        deep_nesting_threshold=deep_nesting_threshold,
        nested_loop_threshold=nested_loop_threshold,
    )
    visitor.visit(tree)

    metrics = ASTMetrics(
        syntax_valid=True,
        line_count=line_count,
        non_empty_line_count=non_empty_line_count,
        function_count=visitor.function_count,
        class_count=visitor.class_count,
        import_count=visitor.import_count,
        max_nesting_depth=visitor.max_nesting_depth,
        max_loop_nesting_depth=visitor.max_loop_nesting_depth,
        branch_count=visitor.branch_count,
        cyclomatic_complexity_estimate=1 + visitor.branch_count,
        max_function_length=visitor.max_function_length,
    )
    logger.debug(
        "AST analysis complete for %s: lines=%d, functions=%d, findings=%d",
        safe_name,
        metrics.line_count,
        metrics.function_count,
        len(visitor.findings),
    )
    return ASTAnalysisResult(metrics=metrics, findings=visitor.findings)
