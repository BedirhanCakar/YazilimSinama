from __future__ import annotations

import ast
from typing import Any

from backend.domain.entities import CoverageEvaluationResult, FunctionCoverageItem
from backend.domain.interfaces import AnalysisRepositoryInterface
from backend.infrastructure.execution.subprocess_runner import SubprocessTestRunner


def _build_function_coverage_tree(
    source_code: str,
    executed_lines: set[int],
    missing_lines: set[int],
) -> list[FunctionCoverageItem]:
    try:
        tree = ast.parse(source_code)
    except SyntaxError:
        return []

    items: list[FunctionCoverageItem] = []

    def _visit_nodes(body: list[ast.stmt], prefix: str = "") -> None:
        for node in body:
            if isinstance(node, ast.ClassDef):
                start = int(node.lineno)
                end = int(getattr(node, "end_lineno", start))
                cls_name = f"{prefix}.{node.name}" if prefix else node.name
                cov = sorted(ln for ln in executed_lines if start <= ln <= end)
                miss = sorted(ln for ln in missing_lines if start <= ln <= end)
                total = len(cov) + len(miss)
                pct = round((len(cov) / total) * 100.0, 2) if total > 0 else 0.0
                items.append(
                    FunctionCoverageItem(
                        name=cls_name,
                        node_type="class",
                        start_line=start,
                        end_line=end,
                        total_lines=total,
                        covered_lines=len(cov),
                        missed_lines=len(miss),
                        line_coverage=pct,
                        covered_line_numbers=cov,
                        missed_line_numbers=miss,
                    )
                )
                _visit_nodes(node.body, prefix=cls_name)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                start = int(node.lineno)
                end = int(getattr(node, "end_lineno", start))
                fn_name = f"{prefix}.{node.name}" if prefix else node.name
                cov = sorted(ln for ln in executed_lines if start <= ln <= end)
                miss = sorted(ln for ln in missing_lines if start <= ln <= end)
                total = len(cov) + len(miss)
                pct = round((len(cov) / total) * 100.0, 2) if total > 0 else 0.0
                items.append(
                    FunctionCoverageItem(
                        name=fn_name,
                        node_type="method" if prefix else "function",
                        start_line=start,
                        end_line=end,
                        total_lines=total,
                        covered_lines=len(cov),
                        missed_lines=len(miss),
                        line_coverage=pct,
                        covered_line_numbers=cov,
                        missed_line_numbers=miss,
                    )
                )

    _visit_nodes(tree.body)
    return items


def _extract_target_file_coverage(cov_json: dict[str, Any]) -> dict[str, Any]:
    files = cov_json.get("files", {})
    for file_key, file_data in files.items():
        if file_key.replace("\\", "/").endswith("target_module.py"):
            return file_data
    return {}


class CoverageEvaluationService:
    """US-3 & US-4: Runs real coverage.py (branch=True) + pytest in an isolated subprocess."""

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
        dataset_name: str | None = None,
        external_id: str | None = None,
    ) -> CoverageEvaluationResult:
        if not isinstance(source_code, str) or not source_code.strip():
            result = CoverageEvaluationResult(valid=False, error="Source code is empty.")
            self._persist(source_code or "", result, dataset_name, external_id)
            return result

        if not isinstance(test_code, str) or not test_code.strip():
            result = CoverageEvaluationResult(valid=False, error="Test code is empty.")
            self._persist(source_code, result, dataset_name, external_id)
            return result

        try:
            ast.parse(source_code)
        except SyntaxError as exc:
            result = CoverageEvaluationResult(
                valid=False,
                error=f"Source code SyntaxError at line {exc.lineno}, offset {exc.offset}: {exc.msg}",
            )
            self._persist(source_code, result, dataset_name, external_id)
            return result

        try:
            ast.parse(test_code)
        except SyntaxError as exc:
            result = CoverageEvaluationResult(
                valid=False,
                error=f"Test code SyntaxError at line {exc.lineno}, offset {exc.offset}: {exc.msg}",
            )
            self._persist(source_code, result, dataset_name, external_id)
            return result

        run = self._runner.run_with_coverage(
            source_code=source_code,
            test_code=test_code,
            entry_point=entry_point,
        )

        if run.timed_out:
            result = CoverageEvaluationResult(
                valid=False,
                timed_out=True,
                execution_time_ms=run.execution_time_ms,
                stdout=run.stdout,
                stderr=run.stderr,
                error=run.error or "Test execution timed out.",
            )
            self._persist(source_code, result, dataset_name, external_id)
            return result

        if not run.ok:
            result = CoverageEvaluationResult(
                valid=False,
                execution_time_ms=run.execution_time_ms,
                stdout=run.stdout,
                stderr=run.stderr,
                error=run.error or "Isolated test execution failed.",
            )
            self._persist(source_code, result, dataset_name, external_id)
            return result

        target_data = _extract_target_file_coverage(run.coverage_json)
        executed_list = sorted(int(x) for x in target_data.get("executed_lines", []))
        missing_list = sorted(int(x) for x in target_data.get("missing_lines", []))
        summary = target_data.get("summary", {})

        covered_lines = len(executed_list)
        missed_lines = len(missing_list)
        total_lines = int(summary.get("num_statements", covered_lines + missed_lines))
        line_coverage = round((covered_lines / total_lines) * 100.0, 2) if total_lines > 0 else 0.0

        total_branches = int(summary.get("num_branches", 0))
        covered_branches = int(summary.get("covered_branches", 0))
        if total_branches > 0:
            branch_coverage = round((covered_branches / total_branches) * 100.0, 2)
        else:
            branch_coverage = 100.0 if covered_lines > 0 else 0.0

        function_tree = _build_function_coverage_tree(
            source_code=source_code,
            executed_lines=set(executed_list),
            missing_lines=set(missing_list),
        )

        result = CoverageEvaluationResult(
            valid=True,
            timed_out=False,
            total_lines=total_lines,
            covered_lines=covered_lines,
            missed_lines=missed_lines,
            covered_line_numbers=executed_list,
            missed_line_numbers=missing_list,
            line_coverage=line_coverage,
            branch_coverage=branch_coverage,
            total_branches=total_branches,
            covered_branches=covered_branches,
            function_tree=function_tree,
            total_tests=run.total,
            passed_tests=run.passed,
            failed_tests=run.failed,
            error_tests=run.errors,
            execution_time_ms=round(run.execution_time_ms, 4),
            stdout=run.stdout,
            stderr=run.stderr,
            error=run.error,
        )
        self._persist(source_code, result, dataset_name, external_id)
        return result

    def _persist(
        self,
        source_code: str,
        result: CoverageEvaluationResult,
        dataset_name: str | None,
        external_id: str | None,
    ) -> None:
        if self._repository is not None:
            self._repository.save_coverage_evaluation(
                source_code=source_code,
                result=result,
                dataset_name=dataset_name,
                external_id=external_id,
            )
