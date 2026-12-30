from __future__ import annotations

import ast
import copy
import re
import time
from dataclasses import dataclass

from backend.domain.entities import (
    CompilationCheckItem,
    CompilationRateResult,
    MutantDetail,
    MutationEvaluationResult,
)
from backend.domain.interfaces import AnalysisRepositoryInterface
from backend.infrastructure.execution.subprocess_runner import SubprocessTestRunner


_BINOP_SWAPS: dict[type[ast.operator], tuple[type[ast.operator], str, str]] = {
    ast.Add: (ast.Sub, "+", "-"),
    ast.Sub: (ast.Add, "-", "+"),
    ast.Mult: (ast.Div, "*", "/"),
    ast.Div: (ast.Mult, "/", "*"),
}

_CMPOP_SWAPS: dict[type[ast.cmpop], tuple[type[ast.cmpop], str, str]] = {
    ast.GtE: (ast.Gt, ">=", ">"),
    ast.Gt: (ast.GtE, ">", ">="),
    ast.LtE: (ast.Lt, "<=", "<"),
    ast.Lt: (ast.LtE, "<", "<="),
    ast.Eq: (ast.NotEq, "==", "!="),
    ast.NotEq: (ast.Eq, "!=", "=="),
}

_BOOLOP_SWAPS: dict[type[ast.boolop], tuple[type[ast.boolop], str, str]] = {
    ast.And: (ast.Or, "and", "or"),
    ast.Or: (ast.And, "or", "and"),
}


@dataclass(frozen=True)
class _GeneratedMutant:
    mutant_id: int
    lineno: int
    operator: str
    original: str
    mutated: str
    source_code: str


@dataclass(frozen=True)
class _MutationSite:
    site_index: int
    kind: str  # "binop", "cmpop", "boolop", "bool_const", "num_const"
    lineno: int
    operator: str
    original: str
    mutated: str
    cmp_idx: int = 0


class _MutationSiteCollector(ast.NodeVisitor):
    """Collects all deterministic AST mutation sites while skipping type annotations."""

    def __init__(self) -> None:
        self.sites: list[_MutationSite] = []
        self._counter = 0

    def _next_idx(self) -> int:
        idx = self._counter
        self._counter += 1
        return idx

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        for stmt in node.body:
            self.visit(stmt)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        for stmt in node.body:
            self.visit(stmt)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if node.value is not None:
            self.visit(node.value)

    def visit_BinOp(self, node: ast.BinOp) -> None:
        op_type = type(node.op)
        if op_type in _BINOP_SWAPS:
            _, orig_sym, mut_sym = _BINOP_SWAPS[op_type]
            self.sites.append(
                _MutationSite(
                    site_index=self._next_idx(),
                    kind="binop",
                    lineno=int(getattr(node, "lineno", 0)),
                    operator="arithmetic",
                    original=orig_sym,
                    mutated=mut_sym,
                )
            )
        self.generic_visit(node)

    def visit_Compare(self, node: ast.Compare) -> None:
        for cmp_i, op in enumerate(node.ops):
            op_type = type(op)
            if op_type in _CMPOP_SWAPS:
                _, orig_sym, mut_sym = _CMPOP_SWAPS[op_type]
                self.sites.append(
                    _MutationSite(
                        site_index=self._next_idx(),
                        kind="cmpop",
                        lineno=int(getattr(node, "lineno", 0)),
                        operator="comparison",
                        original=orig_sym,
                        mutated=mut_sym,
                        cmp_idx=cmp_i,
                    )
                )
        self.generic_visit(node)

    def visit_BoolOp(self, node: ast.BoolOp) -> None:
        op_type = type(node.op)
        if op_type in _BOOLOP_SWAPS:
            _, orig_sym, mut_sym = _BOOLOP_SWAPS[op_type]
            self.sites.append(
                _MutationSite(
                    site_index=self._next_idx(),
                    kind="boolop",
                    lineno=int(getattr(node, "lineno", 0)),
                    operator="boolean_op",
                    original=orig_sym,
                    mutated=mut_sym,
                )
            )
        self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant) -> None:
        val = node.value
        if isinstance(val, bool):
            self.sites.append(
                _MutationSite(
                    site_index=self._next_idx(),
                    kind="bool_const",
                    lineno=int(getattr(node, "lineno", 0)),
                    operator="boolean_constant",
                    original=repr(val),
                    mutated=repr(not val),
                )
            )
        elif isinstance(val, (int, float)):
            self.sites.append(
                _MutationSite(
                    site_index=self._next_idx(),
                    kind="num_const",
                    lineno=int(getattr(node, "lineno", 0)),
                    operator="numeric_constant",
                    original=repr(val),
                    mutated=repr(val + 1),
                )
            )


class _SingleSiteMutator(ast.NodeTransformer):
    """Applies exactly one targeted mutation site to a deep-copied AST."""

    def __init__(self, target_site: _MutationSite) -> None:
        self._target = target_site
        self._counter = 0

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        node.body = [self.visit(stmt) for stmt in node.body]
        return node

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
        node.body = [self.visit(stmt) for stmt in node.body]
        return node

    def visit_AnnAssign(self, node: ast.AnnAssign) -> ast.AST:
        if node.value is not None:
            node.value = self.visit(node.value)
        return node

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        op_type = type(node.op)
        if op_type in _BINOP_SWAPS:
            idx = self._counter
            self._counter += 1
            if idx == self._target.site_index:
                new_op_cls = _BINOP_SWAPS[op_type][0]
                node.op = new_op_cls()
        return self.generic_visit(node)

    def visit_Compare(self, node: ast.Compare) -> ast.AST:
        new_ops = list(node.ops)
        for cmp_i, op in enumerate(node.ops):
            op_type = type(op)
            if op_type in _CMPOP_SWAPS:
                idx = self._counter
                self._counter += 1
                if idx == self._target.site_index and cmp_i == self._target.cmp_idx:
                    new_op_cls = _CMPOP_SWAPS[op_type][0]
                    new_ops[cmp_i] = new_op_cls()
        node.ops = new_ops
        return self.generic_visit(node)

    def visit_BoolOp(self, node: ast.BoolOp) -> ast.AST:
        op_type = type(node.op)
        if op_type in _BOOLOP_SWAPS:
            idx = self._counter
            self._counter += 1
            if idx == self._target.site_index:
                new_op_cls = _BOOLOP_SWAPS[op_type][0]
                node.op = new_op_cls()
        return self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant) -> ast.AST:
        val = node.value
        if isinstance(val, bool):
            idx = self._counter
            self._counter += 1
            if idx == self._target.site_index:
                return ast.copy_location(ast.Constant(value=not val), node)
        elif isinstance(val, (int, float)):
            idx = self._counter
            self._counter += 1
            if idx == self._target.site_index:
                return ast.copy_location(ast.Constant(value=val + 1), node)
        return node


def generate_ast_mutants(source_code: str, max_mutants: int = 50) -> list[_GeneratedMutant]:
    """Deterministically generate single-fault AST mutants for Python source code."""
    tree = ast.parse(source_code)
    collector = _MutationSiteCollector()
    collector.visit(tree)

    mutants: list[_GeneratedMutant] = []
    for mutant_num, site in enumerate(collector.sites[:max_mutants], start=1):
        mutated_tree = _SingleSiteMutator(site).visit(copy.deepcopy(tree))
        ast.fix_missing_locations(mutated_tree)
        mutated_src = ast.unparse(mutated_tree)
        try:
            ast.parse(mutated_src)
        except SyntaxError:
            continue
        mutants.append(
            _GeneratedMutant(
                mutant_id=mutant_num,
                lineno=site.lineno,
                operator=site.operator,
                original=site.original,
                mutated=site.mutated,
                source_code=mutated_src,
            )
        )
    return mutants


_DEF_HEADER_RE = re.compile(r"^(?:async\s+)?def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(")


def _split_top_level_def_blocks(test_code: str) -> list[tuple[str, int, str]]:
    """Fallback block splitter when test_code has a SyntaxError in one or more tests."""
    lines = test_code.splitlines(keepends=True)
    blocks: list[tuple[str, int, str]] = []
    current_name: str | None = None
    current_lineno = 1
    current_lines: list[str] = []

    for lineno, line in enumerate(lines, start=1):
        stripped = line.lstrip()
        is_top_level = len(line) == len(stripped) and stripped != ""
        match = _DEF_HEADER_RE.match(line) if is_top_level else None
        if match:
            if current_name is not None:
                blocks.append((current_name, current_lineno, "".join(current_lines)))
            current_name = match.group(1)
            current_lineno = lineno
            current_lines = [line]
        elif current_name is not None:
            if is_top_level and not stripped.startswith("#") and not stripped.startswith("@"):
                blocks.append((current_name, current_lineno, "".join(current_lines)))
                current_name = None
                current_lines = []
            else:
                current_lines.append(line)

    if current_name is not None:
        blocks.append((current_name, current_lineno, "".join(current_lines)))
    return blocks


def compute_compilation_rate(test_code: str) -> CompilationRateResult:
    """US-5: Check each test function individually with ast.parse + compile()."""
    if not isinstance(test_code, str) or not test_code.strip():
        return CompilationRateResult(valid=False, error="Test code is empty.")

    details: list[CompilationCheckItem] = []

    try:
        tree = ast.parse(test_code)
        test_funcs = [
            node
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name.startswith("test_")
        ]
        if not test_funcs:
            test_funcs = [
                node
                for node in tree.body
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and node.name == "check"
            ]

        lines = test_code.splitlines(keepends=True)
        for fn in test_funcs:
            start = int(fn.lineno)
            end = int(getattr(fn, "end_lineno", start))
            snippet = "".join(lines[start - 1 : end])
            try:
                parsed = ast.parse(snippet)
                compile(parsed, filename=f"<test:{fn.name}>", mode="exec")
                details.append(
                    CompilationCheckItem(
                        name=fn.name,
                        lineno=start,
                        compiled=True,
                        error=None,
                    )
                )
            except SyntaxError as exc:
                details.append(
                    CompilationCheckItem(
                        name=fn.name,
                        lineno=start,
                        compiled=False,
                        error=f"SyntaxError: {exc.msg}",
                    )
                )
    except SyntaxError as whole_exc:
        blocks = _split_top_level_def_blocks(test_code)
        target_blocks = [b for b in blocks if b[0].startswith("test_")]
        if not target_blocks:
            target_blocks = [b for b in blocks if b[0] == "check"]

        if not target_blocks:
            details.append(
                CompilationCheckItem(
                    name="<module>",
                    lineno=int(whole_exc.lineno or 1),
                    compiled=False,
                    error=f"SyntaxError at line {whole_exc.lineno}: {whole_exc.msg}",
                )
            )
        else:
            for name, lineno, snippet in target_blocks:
                try:
                    parsed = ast.parse(snippet)
                    compile(parsed, filename=f"<test:{name}>", mode="exec")
                    details.append(
                        CompilationCheckItem(
                            name=name,
                            lineno=lineno,
                            compiled=True,
                            error=None,
                        )
                    )
                except SyntaxError as exc:
                    details.append(
                        CompilationCheckItem(
                            name=name,
                            lineno=lineno,
                            compiled=False,
                            error=f"SyntaxError: {exc.msg}",
                        )
                    )

    total = len(details)
    compiled = sum(1 for d in details if d.compiled)
    failed = total - compiled
    rate = round((compiled / total) * 100.0, 2) if total > 0 else 0.0

    return CompilationRateResult(
        valid=True,
        total_tests=total,
        compiled_tests=compiled,
        failed_tests=failed,
        compilation_rate=rate,
        details=details,
        error=None,
    )


class MutationEvaluationService:
    """US-5: Real Compilation Rate + Deterministic AST Mutation Testing via isolated subprocess."""

    def __init__(
        self,
        runner: SubprocessTestRunner | None = None,
        repository: AnalysisRepositoryInterface | None = None,
    ) -> None:
        self._runner = runner or SubprocessTestRunner(timeout_seconds=3.0)
        self._repository = repository

    def evaluate(
        self,
        source_code: str,
        test_code: str,
        entry_point: str | None = None,
        max_mutants: int = 50,
        dataset_name: str | None = None,
        external_id: str | None = None,
    ) -> MutationEvaluationResult:
        start_t = time.perf_counter()

        if not isinstance(source_code, str) or not source_code.strip():
            result = MutationEvaluationResult(valid=False, error="Source code is empty.")
            self._persist(source_code or "", result, dataset_name, external_id)
            return result

        if not isinstance(test_code, str) or not test_code.strip():
            result = MutationEvaluationResult(valid=False, error="Test code is empty.")
            self._persist(source_code, result, dataset_name, external_id)
            return result

        comp = compute_compilation_rate(test_code)

        try:
            ast.parse(source_code)
        except SyntaxError as exc:
            elapsed = round((time.perf_counter() - start_t) * 1000.0, 4)
            result = MutationEvaluationResult(
                valid=False,
                compilation_rate=comp.compilation_rate,
                compiled_tests=comp.compiled_tests,
                total_test_functions=comp.total_tests,
                execution_time_ms=elapsed,
                compilation_details=comp.details,
                error=f"Source code SyntaxError at line {exc.lineno}, offset {exc.offset}: {exc.msg}",
            )
            self._persist(source_code, result, dataset_name, external_id)
            return result

        try:
            ast.parse(test_code)
        except SyntaxError as exc:
            elapsed = round((time.perf_counter() - start_t) * 1000.0, 4)
            result = MutationEvaluationResult(
                valid=False,
                compilation_rate=comp.compilation_rate,
                compiled_tests=comp.compiled_tests,
                total_test_functions=comp.total_tests,
                execution_time_ms=elapsed,
                compilation_details=comp.details,
                error=f"Test code SyntaxError at line {exc.lineno}, offset {exc.offset}: {exc.msg}",
            )
            self._persist(source_code, result, dataset_name, external_id)
            return result

        # Verify baseline execution doesn't infinitely loop before mutating
        baseline = self._runner.run_tests_only(
            source_code=source_code,
            test_code=test_code,
            entry_point=entry_point,
        )
        if baseline.timed_out:
            elapsed = round((time.perf_counter() - start_t) * 1000.0, 4)
            result = MutationEvaluationResult(
                valid=False,
                timed_out=True,
                compilation_rate=comp.compilation_rate,
                compiled_tests=comp.compiled_tests,
                total_test_functions=comp.total_tests,
                execution_time_ms=elapsed,
                compilation_details=comp.details,
                error=f"Baseline execution timed out after {self._runner.timeout_seconds}s (possible infinite loop).",
            )
            self._persist(source_code, result, dataset_name, external_id)
            return result

        generated = generate_ast_mutants(source_code, max_mutants=max_mutants)
        mutant_results: list[MutantDetail] = []
        killed = 0
        survived = 0
        timeouts = 0

        for m in generated:
            m_run = self._runner.run_tests_only(
                source_code=m.source_code,
                test_code=test_code,
                entry_point=entry_point,
            )
            if m_run.timed_out:
                status = "timeout"
                timeouts += 1
            elif m_run.exit_code == 0:
                status = "survived"
                survived += 1
            else:
                status = "killed"
                killed += 1

            mutant_results.append(
                MutantDetail(
                    mutant_id=m.mutant_id,
                    lineno=m.lineno,
                    operator=m.operator,
                    original=m.original,
                    mutated=m.mutated,
                    status=status,
                    execution_time_ms=m_run.execution_time_ms,
                )
            )

        total_mutants = len(mutant_results)
        mutation_score = round((killed / total_mutants) * 100.0, 2) if total_mutants > 0 else 0.0
        total_elapsed = round((time.perf_counter() - start_t) * 1000.0, 4)

        result = MutationEvaluationResult(
            valid=True,
            timed_out=False,
            compilation_rate=comp.compilation_rate,
            compiled_tests=comp.compiled_tests,
            total_test_functions=comp.total_tests,
            total_mutants=total_mutants,
            killed_mutants=killed,
            survived_mutants=survived,
            timeout_mutants=timeouts,
            mutation_score=mutation_score,
            execution_time_ms=total_elapsed,
            mutants=mutant_results,
            compilation_details=comp.details,
            error=None,
        )
        self._persist(source_code, result, dataset_name, external_id)
        return result

    def _persist(
        self,
        source_code: str,
        result: MutationEvaluationResult,
        dataset_name: str | None,
        external_id: str | None,
    ) -> None:
        if self._repository is not None:
            self._repository.save_mutation_evaluation(
                source_code=source_code,
                result=result,
                dataset_name=dataset_name,
                external_id=external_id,
            )
