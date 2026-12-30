"""Formal White-Box Test Suite targeting internal control-flow branches of core backend services.

Each test explicitly documents and exercises specific internal if/else paths,
boundary conditions, and exception-handling branches without any mock data.
"""
from __future__ import annotations

import csv
import io
from pathlib import Path

import pytest

from backend.application.batch_evaluation_service import (
    EXPERIMENT_ROLES,
    BatchEvaluationService,
)
from backend.application.coverage_service import CoverageEvaluationService
from backend.application.graph_service import AstGraphService
from backend.application.metrics_service import RadonMetricsService
from backend.application.mutation_service import (
    MutationEvaluationService,
    compute_compilation_rate,
)
from backend.application.rl_generation_service import RLGenerationService, RLModelLoader
from backend.infrastructure.database import DatabaseManager
from backend.infrastructure.datasets.factory import DatasetReaderFactory
from backend.infrastructure.execution.subprocess_runner import SubprocessTestRunner
from backend.infrastructure.repositories import SQLiteAnalysisRepository


@pytest.fixture()
def isolated_repo(tmp_path: Path) -> SQLiteAnalysisRepository:
    db = DatabaseManager.reset_for_tests(tmp_path / "whitebox.db")
    return SQLiteAnalysisRepository(db)


def test_wb_01_ast_graph_service_branches(isolated_repo: SQLiteAnalysisRepository) -> None:
    """White-Box TC-01 (AstGraphService):
    Tests internal branches:
      1. Class definition + self.method() call resolution + recursive function self-edge.
      2. Empty/whitespace input guard branch -> valid=False.
      3. SyntaxError exception branch -> valid=False with line/offset message.
    """
    svc = AstGraphService(repository=isolated_repo)

    # Branch 1: valid class + method + recursive function
    code = """
class Calculator:
    def helper(self, x):
        return x + 1

    def compute(self, n):
        return self.helper(n)

def fact(n):
    if n <= 1:
        return 1
    return n * fact(n - 1)
"""
    res = svc.analyze(code)
    assert res.valid is True
    node_map = {n.id: n for n in res.nodes}
    assert "Calculator" in node_map and node_map["Calculator"].node_type == "class"
    assert "Calculator.compute" in node_map and node_map["Calculator.compute"].node_type == "method"
    assert "fact" in node_map and node_map["fact"].node_type == "function"
    assert any(
        e.source == "Calculator.compute" and e.target == "Calculator.helper" and e.edge_type == "calls"
        for e in res.edges
    )
    assert any(
        e.source == "fact" and e.target == "fact" and e.edge_type == "calls"
        for e in res.edges
    )

    # Branch 2: empty input guard
    empty_res = svc.analyze("   \n  ")
    assert empty_res.valid is False
    assert empty_res.error and "empty" in empty_res.error.lower()

    # Branch 3: SyntaxError exception handler
    bad_res = svc.analyze("def broken(:\n    pass")
    assert bad_res.valid is False
    assert bad_res.error and "SyntaxError" in bad_res.error


def test_wb_02_radon_metrics_service_branches(isolated_repo: SQLiteAnalysisRepository) -> None:
    """White-Box TC-02 (RadonMetricsService):
    Tests internal branches:
      1. Full 14-metric Radon calculation path (raw, Halstead, CC, MI) on valid branching code.
      2. Empty source code guard branch -> valid=False.
      3. SyntaxError guard branch -> valid=False before invoking Radon.
    """
    svc = RadonMetricsService(repository=isolated_repo)

    # Branch 1: valid code with comments, docstring, blank lines, and branches
    code = '''# module comment
def classify(x: int) -> str:
    """Classify integer sign."""
    if x > 0:
        return "pos"
    elif x < 0:
        return "neg"
    return "zero"
'''
    res = svc.analyze(code)
    assert res.valid is True
    assert res.loc > 0
    assert res.lloc > 0
    assert res.sloc > 0
    assert res.comments >= 1
    assert res.multi >= 0
    assert res.blank >= 0
    assert res.halstead_difficulty >= 0
    assert res.halstead_effort >= 0
    assert res.halstead_length > 0
    assert res.halstead_time >= 0
    assert res.halstead_vocabulary > 0
    assert res.halstead_volume > 0
    assert res.cyclomatic_complexity == 3.0
    assert 0.0 <= res.maintainability_index <= 100.0
    assert len(res.blocks) == 1 and res.blocks[0].name == "classify"

    # Branch 2: empty code guard
    assert svc.analyze("").valid is False

    # Branch 3: SyntaxError guard
    bad = svc.analyze("if True\n    print(1)")
    assert bad.valid is False
    assert bad.error and "SyntaxError" in bad.error


def test_wb_03_coverage_service_high_partial_and_timeout_branches(
    isolated_repo: SQLiteAnalysisRepository,
) -> None:
    """White-Box TC-03 (CoverageEvaluationService):
    Tests internal branches:
      1. High coverage path (100% line & branch coverage, zero missed lines).
      2. Partial coverage path (only one branch executed -> missed_lines > 0, line_coverage < 100%).
      3. Infinite loop timeout path (SubprocessTestRunner timeout=1.5s -> timed_out=True, no crash).
    """
    runner = SubprocessTestRunner(timeout_seconds=1.5)
    svc = CoverageEvaluationService(runner=runner, repository=isolated_repo)

    source = """
def sign_label(n: int) -> str:
    if n >= 0:
        return "non-negative"
    else:
        return "negative"
"""
    # Branch 1: full coverage
    full_test = """
def test_pos():
    assert sign_label(5) == "non-negative"

def test_neg():
    assert sign_label(-2) == "negative"
"""
    high = svc.evaluate(source, full_test)
    assert high.valid is True
    assert high.line_coverage == 100.0
    assert high.branch_coverage == 100.0
    assert high.missed_lines == 0
    assert high.passed_tests == 2

    # Branch 2: partial coverage (else branch never hit)
    partial_test = """
def test_only_pos():
    assert sign_label(5) == "non-negative"
"""
    partial = svc.evaluate(source, partial_test)
    assert partial.valid is True
    assert partial.missed_lines >= 1
    assert 0.0 < partial.line_coverage < 100.0
    assert partial.branch_coverage < 100.0
    assert len(partial.missed_line_numbers) == partial.missed_lines
    assert len(partial.function_tree) == 1
    assert partial.function_tree[0].missed_lines >= 1

    # Branch 3: timeout protection on infinite loop
    inf_src = "def hang():\n    while True:\n        pass\n"
    inf_test = "def test_hang():\n    hang()\n"
    timed = svc.evaluate(inf_src, inf_test)
    assert timed.valid is False
    assert timed.timed_out is True
    assert timed.error and "timed out" in timed.error.lower()


def test_wb_04_mutation_service_killed_survived_and_partial_compilation_branches(
    isolated_repo: SQLiteAnalysisRepository,
) -> None:
    """White-Box TC-04 (MutationEvaluationService):
    Tests internal branches:
      1. Both KILLED and SURVIVED mutant branches (boundary `<` -> `<=` survives when not tested at equality).
      2. Partial compilation_rate fallback block-splitter branch (2 valid + 1 broken test -> 66.67%).
      3. Broken test code branch in evaluate() -> valid=False while preserving compilation_rate.
    """
    runner = SubprocessTestRunner(timeout_seconds=2.0)
    svc = MutationEvaluationService(runner=runner, repository=isolated_repo)

    source = """
def is_below(a: int, limit: int) -> bool:
    if a < limit:
        return True
    return False
"""
    # Does not test a == limit, so `<` -> `<=` mutant survives while True/False mutants are killed
    test_code = """
def test_below():
    assert is_below(1, 5) is True
    assert is_below(10, 5) is False
"""
    res = svc.evaluate(source, test_code)
    assert res.valid is True
    assert res.compilation_rate == 100.0
    assert res.killed_mutants >= 2
    assert res.survived_mutants >= 1
    assert 0.0 < res.mutation_score < 100.0
    assert any(m.status == "killed" for m in res.mutants)
    assert any(m.status == "survived" and m.original == "<" and m.mutated == "<=" for m in res.mutants)

    # Branch 2 & 3: partial compilation rate on mixed valid/broken test code
    mixed_tests = """
def test_a():
    assert is_below(1, 5) is True

def test_syntax_err(
    assert False

def test_b():
    assert is_below(10, 5) is False
"""
    comp = compute_compilation_rate(mixed_tests)
    assert comp.valid is True
    assert comp.total_tests == 3
    assert comp.compiled_tests == 2
    assert comp.compilation_rate == 66.67

    mut_bad = svc.evaluate(source, mixed_tests)
    assert mut_bad.valid is False
    assert mut_bad.compilation_rate == 66.67
    assert mut_bad.error and "SyntaxError" in mut_bad.error


def test_wb_05_rl_generation_service_unseen_and_error_branches(
    isolated_repo: SQLiteAnalysisRepository,
) -> None:
    """White-Box TC-05 (RLGenerationService):
    Tests internal branches:
      1. Live PPO generation on unseen external dataset function (67_Phython_Code_Small_DataSet row 4: get_bigger).
      2. Empty source code guard branch -> valid=False.
      3. SyntaxError guard branch -> valid=False.
      4. Valid Python code with no function definition -> ValueError handled cleanly (valid=False).
    """
    svc = RLGenerationService(
        model_loader=RLModelLoader(),
        repository=isolated_repo,
        subprocess_timeout=3.0,
    )
    factory = DatasetReaderFactory()
    small_sample = factory.get_reader("small_dataset").read_items(offset=3, limit=1)[0]
    assert small_sample.entry_point == "get_bigger"

    # Branch 1: live PPO test generation on unseen function
    res = svc.generate(
        source_code=small_sample.source_code,
        entry_point=small_sample.entry_point,
        max_steps=15,
        include_mutation=False,
    )
    assert res.valid is True
    assert res.function_name == "get_bigger"
    assert "def test_rl_" in res.generated_test_code
    assert res.compilation_rate == 100.0
    assert res.line_coverage > 0.0
    assert len(res.step_history) > 0

    # Branch 2: empty source
    assert svc.generate("").valid is False

    # Branch 3: SyntaxError source
    bad = svc.generate("def oops(x:\n    return x")
    assert bad.valid is False
    assert bad.error and "SyntaxError" in bad.error

    # Branch 4: no function defined in module
    no_fn = svc.generate("x = 42\ny = x + 1\n")
    assert no_fn.valid is False
    assert no_fn.error and "target function" in no_fn.error.lower()


def test_wb_06_batch_service_leakage_roles_and_csv_export_branches(
    isolated_repo: SQLiteAnalysisRepository,
) -> None:
    """White-Box TC-06 (BatchEvaluationService):
    Tests internal branches:
      1. Data leakage role assignments across all 4 datasets + alias resolution for 67_Phython_Code_Small_DataSet.
      2. Synchronous batch execution + CSV export header/row structure.
      3. Unsupported export format (ValueError) and non-existent job_id (KeyError) error branches.
    """
    factory = DatasetReaderFactory()
    svc = BatchEvaluationService(factory=factory, repository=isolated_repo)

    # Branch 1: verify strict data leakage roles & alias
    assert EXPERIMENT_ROLES["testgenevallite"] == "reward_tuning"
    assert EXPERIMENT_ROLES["testgeneval"] == "main_experiment"
    assert EXPERIMENT_ROLES["humaneval"] == "external_test"
    assert EXPERIMENT_ROLES["small_dataset"] == "external_test"
    assert factory.get_reader("67_Phython_Code_Small_DataSet").name == "small_dataset"

    # Branch 2: synchronous run + CSV export
    summary = svc.run_batch_sync(
        dataset_name="67_Phython_Code_Small_DataSet",
        limit=1,
        include_mutation=False,
        max_steps=10,
    )
    assert summary.status == "completed"
    assert summary.dataset_name == "small_dataset"
    assert summary.dataset_role == "external_test"
    assert summary.total_items == 1

    csv_text, media_type, filename = svc.export_job(summary.job_id, fmt="csv")
    assert media_type == "text/csv"
    assert filename.endswith(".csv")
    rows = list(csv.DictReader(io.StringIO(csv_text)))
    assert len(rows) == 1
    assert rows[0]["dataset_name"] == "small_dataset"
    assert rows[0]["dataset_role"] == "external_test"
    assert float(rows[0]["execution_time_ms"]) > 0

    # Branch 3: error branches
    with pytest.raises(ValueError):
        svc.export_job(summary.job_id, fmt="xml")
    with pytest.raises(KeyError):
        svc.export_job(999999, fmt="csv")
