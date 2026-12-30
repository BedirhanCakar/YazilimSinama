from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class DatasetRole(str, Enum):
    """Data leakage prevention roles defined in KURALLAR.md."""

    REWARD_TUNING = "reward_tuning"
    RL_TRAINING = "rl_training"
    EXTERNAL_TEST = "external_test"


@dataclass(frozen=True)
class DatasetItem:
    """Unified schema for a code sample across all 4 real datasets."""

    dataset: str
    item_id: str
    source_code: str
    entry_point: str | None = None
    split: str = "default"
    reference_test: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DatasetSummary:
    """Metadata summary for a registered dataset."""

    name: str
    role: DatasetRole
    file_path: str
    file_exists: bool
    splits: list[str]
    total_items: int | None
    file_size_mb: float


@dataclass(frozen=True)
class GraphNode:
    """A node in the Python AST call/structure directed graph."""

    id: str
    label: str
    node_type: str  # "module", "class", "function", "method", "external_call"
    lineno: int | None = None
    args: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class GraphEdge:
    """A directed edge between two nodes in the call/structure graph."""

    source: str
    target: str
    edge_type: str  # "defines", "calls"
    lineno: int | None = None


@dataclass(frozen=True)
class GraphAnalysisResult:
    """Result of AST + NetworkX graph analysis."""

    valid: bool
    nodes: list[GraphNode] = field(default_factory=list)
    edges: list[GraphEdge] = field(default_factory=list)
    node_count: int = 0
    edge_count: int = 0
    error: str | None = None


@dataclass(frozen=True)
class FunctionComplexity:
    """Cyclomatic complexity for a single function/method/class block."""

    name: str
    block_type: str
    lineno: int
    complexity: int
    rank: str


@dataclass(frozen=True)
class CodeMetricsResult:
    """Result of Radon 14-metric static analysis."""

    valid: bool
    loc: int = 0
    lloc: int = 0
    sloc: int = 0
    comments: int = 0
    multi: int = 0
    blank: int = 0
    halstead_difficulty: float = 0.0
    halstead_effort: float = 0.0
    halstead_length: int = 0
    halstead_time: float = 0.0
    halstead_vocabulary: int = 0
    halstead_volume: float = 0.0
    cyclomatic_complexity: float = 0.0
    maintainability_index: float = 0.0
    blocks: list[FunctionComplexity] = field(default_factory=list)
    error: str | None = None


@dataclass(frozen=True)
class FunctionCoverageItem:
    """Function/class/method-level coverage entry for the coverage tree."""

    name: str
    node_type: str  # "function", "method", "class"
    start_line: int
    end_line: int
    total_lines: int
    covered_lines: int
    missed_lines: int
    line_coverage: float
    covered_line_numbers: list[int] = field(default_factory=list)
    missed_line_numbers: list[int] = field(default_factory=list)


@dataclass(frozen=True)
class CoverageEvaluationResult:
    """US-3 / US-4: Real coverage.py (branch=True) and pytest execution result."""

    valid: bool
    timed_out: bool = False
    total_lines: int = 0
    covered_lines: int = 0
    missed_lines: int = 0
    covered_line_numbers: list[int] = field(default_factory=list)
    missed_line_numbers: list[int] = field(default_factory=list)
    line_coverage: float = 0.0
    branch_coverage: float = 0.0
    total_branches: int = 0
    covered_branches: int = 0
    function_tree: list[FunctionCoverageItem] = field(default_factory=list)
    total_tests: int = 0
    passed_tests: int = 0
    failed_tests: int = 0
    error_tests: int = 0
    execution_time_ms: float = 0.0
    stdout: str = ""
    stderr: str = ""
    error: str | None = None


@dataclass(frozen=True)
class CompilationCheckItem:
    """Per-test-function compilation check result."""

    name: str
    lineno: int
    compiled: bool
    error: str | None = None


@dataclass(frozen=True)
class CompilationRateResult:
    """US-5: Real AST + compile() compilation rate across test functions."""

    valid: bool
    total_tests: int = 0
    compiled_tests: int = 0
    failed_tests: int = 0
    compilation_rate: float = 0.0
    details: list[CompilationCheckItem] = field(default_factory=list)
    error: str | None = None


@dataclass(frozen=True)
class MutantDetail:
    """Single deterministic AST mutant execution result."""

    mutant_id: int
    lineno: int
    operator: str
    original: str
    mutated: str
    status: str  # "killed", "survived", "timeout"
    execution_time_ms: float = 0.0


@dataclass(frozen=True)
class MutationEvaluationResult:
    """US-5: Real AST-based mutation testing + compilation rate result."""

    valid: bool
    timed_out: bool = False
    compilation_rate: float = 0.0
    compiled_tests: int = 0
    total_test_functions: int = 0
    total_mutants: int = 0
    killed_mutants: int = 0
    survived_mutants: int = 0
    timeout_mutants: int = 0
    mutation_score: float = 0.0
    execution_time_ms: float = 0.0
    mutants: list[MutantDetail] = field(default_factory=list)
    compilation_details: list[CompilationCheckItem] = field(default_factory=list)
    error: str | None = None


@dataclass(frozen=True)
class FullEvaluationResult:
    """Combined US-3, US-4, US-5 evaluation output in one response."""

    valid: bool
    coverage: CoverageEvaluationResult
    mutation: MutationEvaluationResult
    total_execution_time_ms: float = 0.0
    error: str | None = None


@dataclass(frozen=True)
class RLStepHistoryItem:
    """Single step trace recorded during live PPO test generation."""

    step: int
    action: int
    action_name: str
    args_repr: str
    new_lines: int
    new_arcs: int
    cumulative_line_coverage: float
    cumulative_branch_coverage: float
    reward: float


@dataclass(frozen=True)
class RLGenerationResult:
    """Result of live RL (PPO) test case generation verified via SubprocessTestRunner."""

    valid: bool
    timed_out: bool = False
    function_name: str | None = None
    generated_test_code: str = ""
    step_history: list[RLStepHistoryItem] = field(default_factory=list)
    line_coverage: float = 0.0
    branch_coverage: float = 0.0
    total_lines: int = 0
    covered_lines: int = 0
    missed_lines: int = 0
    covered_line_numbers: list[int] = field(default_factory=list)
    missed_line_numbers: list[int] = field(default_factory=list)
    total_tests: int = 0
    passed_tests: int = 0
    failed_tests: int = 0
    compilation_rate: float = 0.0
    execution_time_ms: float = 0.0
    mutation_score: float | None = None
    error: str | None = None


@dataclass(frozen=True)
class BatchRunItemResult:
    """Single item result inside a US-6 batch evaluation run."""

    external_id: str
    function_name: str | None
    status: str  # "success", "error", "timeout"
    line_coverage: float = 0.0
    branch_coverage: float = 0.0
    test_count: int = 0
    passed_tests: int = 0
    failed_tests: int = 0
    compilation_rate: float = 0.0
    mutation_score: float | None = None
    execution_time_ms: float = 0.0
    error_message: str | None = None
    generated_test_code: str = ""


@dataclass(frozen=True)
class BatchRunSummary:
    """Summary metadata & aggregated metrics for a US-6 batch evaluation job."""

    job_id: int
    dataset_name: str
    dataset_role: str
    split: str
    status: str  # "queued", "running", "completed", "failed"
    include_mutation: bool
    total_items: int
    processed_items: int
    progress_percent: float
    success_count: int
    error_count: int
    avg_line_coverage: float
    avg_branch_coverage: float
    avg_test_count: float
    avg_compilation_rate: float
    avg_mutation_score: float | None
    total_execution_time_ms: float
    avg_execution_time_ms: float
    started_at: str
    finished_at: str | None = None
    error_message: str | None = None
    items: list[BatchRunItemResult] = field(default_factory=list)


@dataclass(frozen=True)
class CodePredictionResult:
    """Optional: Code-metrics-based optimum test count & estimated defect count prediction."""

    valid: bool
    estimated_optimum_test_count: int = 0
    estimated_defect_count: float = 0.0
    halstead_defect_estimate: float = 0.0
    risk_level: str = "Low"  # "Low", "Medium", "High"
    model_used: str = ""
    factors: dict[str, float | int | str] = field(default_factory=dict)
    error: str | None = None
