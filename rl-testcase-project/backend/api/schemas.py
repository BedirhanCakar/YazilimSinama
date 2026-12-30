from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field


class AnalyzeCodeRequest(BaseModel):
    source_code: str = Field(..., description="Python source code to analyze.")
    dataset_name: str | None = Field(default=None, description="Optional dataset key.")
    external_id: str | None = Field(default=None, description="Optional sample ID.")


class DatasetSummaryResponse(BaseModel):
    name: str
    role: str
    file_path: str
    file_exists: bool
    splits: list[str]
    total_items: int | None
    file_size_mb: float


class DatasetItemResponse(BaseModel):
    dataset: str
    item_id: str
    source_code: str
    entry_point: str | None
    split: str
    reference_test: str | None
    metadata: dict[str, Any]


class GraphNodeResponse(BaseModel):
    id: str
    label: str
    node_type: str
    lineno: int | None
    args: list[str]


class GraphEdgeResponse(BaseModel):
    source: str
    target: str
    edge_type: str
    lineno: int | None


class GraphAnalysisResponse(BaseModel):
    valid: bool
    nodes: list[GraphNodeResponse]
    edges: list[GraphEdgeResponse]
    node_count: int
    edge_count: int
    error: str | None


class FunctionComplexityResponse(BaseModel):
    name: str
    block_type: str
    lineno: int
    complexity: int
    rank: str


class CodeMetricsResponse(BaseModel):
    valid: bool
    loc: int
    lloc: int
    sloc: int
    comments: int
    multi: int
    blank: int
    halstead_difficulty: float
    halstead_effort: float
    halstead_length: int
    halstead_time: float
    halstead_vocabulary: int
    halstead_volume: float
    cyclomatic_complexity: float
    maintainability_index: float
    blocks: list[FunctionComplexityResponse]
    error: str | None


class EvaluateRequest(BaseModel):
    source_code: str = Field(..., description="Target Python source code.")
    test_code: str = Field(..., description="Pytest or HumanEval test code.")
    entry_point: str | None = Field(default=None, description="Optional entry point function name.")
    max_mutants: int = Field(default=50, ge=1, le=200, description="Maximum AST mutants to execute.")
    dataset_name: str | None = Field(default=None, description="Optional dataset key.")
    external_id: str | None = Field(default=None, description="Optional sample ID.")


class FunctionCoverageResponse(BaseModel):
    name: str
    node_type: str
    start_line: int
    end_line: int
    total_lines: int
    covered_lines: int
    missed_lines: int
    line_coverage: float
    covered_line_numbers: list[int]
    missed_line_numbers: list[int]


class CoverageEvaluationResponse(BaseModel):
    valid: bool
    timed_out: bool
    total_lines: int
    covered_lines: int
    missed_lines: int
    covered_line_numbers: list[int]
    missed_line_numbers: list[int]
    line_coverage: float
    branch_coverage: float
    total_branches: int
    covered_branches: int
    function_tree: list[FunctionCoverageResponse]
    total_tests: int
    passed_tests: int
    failed_tests: int
    error_tests: int
    execution_time_ms: float
    stdout: str
    stderr: str
    error: str | None


class CompilationCheckResponse(BaseModel):
    name: str
    lineno: int
    compiled: bool
    error: str | None


class MutantDetailResponse(BaseModel):
    mutant_id: int
    lineno: int
    operator: str
    original: str
    mutated: str
    status: str
    execution_time_ms: float


class MutationEvaluationResponse(BaseModel):
    valid: bool
    timed_out: bool
    compilation_rate: float
    compiled_tests: int
    total_test_functions: int
    total_mutants: int
    killed_mutants: int
    survived_mutants: int
    timeout_mutants: int
    mutation_score: float
    execution_time_ms: float
    mutants: list[MutantDetailResponse]
    compilation_details: list[CompilationCheckResponse]
    error: str | None


class FullEvaluationResponse(BaseModel):
    valid: bool
    coverage: CoverageEvaluationResponse
    mutation: MutationEvaluationResponse
    total_execution_time_ms: float
    error: str | None


class RLGenerateRequest(BaseModel):
    source_code: str = Field(..., description="Target Python source code.")
    existing_test_code: str | None = Field(default=None, description="Optional existing pytest code.")
    entry_point: str | None = Field(default=None, description="Optional target function name.")
    max_steps: int = Field(default=20, ge=5, le=60, description="RL generation step budget.")
    include_mutation: bool = Field(default=False, description="Optionally run mutation testing.")
    dataset_name: str | None = Field(default=None, description="Optional dataset key.")
    external_id: str | None = Field(default=None, description="Optional sample ID.")


class RLStepHistoryResponse(BaseModel):
    step: int
    action: int
    action_name: str
    args_repr: str
    new_lines: int
    new_arcs: int
    cumulative_line_coverage: float
    cumulative_branch_coverage: float
    reward: float


class RLGenerationResponse(BaseModel):
    valid: bool
    timed_out: bool
    function_name: str | None
    generated_test_code: str
    step_history: list[RLStepHistoryResponse]
    line_coverage: float
    branch_coverage: float
    total_lines: int
    covered_lines: int
    missed_lines: int
    covered_line_numbers: list[int]
    missed_line_numbers: list[int]
    total_tests: int
    passed_tests: int
    failed_tests: int
    compilation_rate: float
    execution_time_ms: float
    mutation_score: float | None
    error: str | None


class RLModelInfoResponse(BaseModel):
    model_loaded: bool
    model_exists: bool
    model_path: str
    model_size_kb: float
    algorithm: str
    training_report: dict[str, Any] | None


class BatchStartRequest(BaseModel):
    dataset_name: str = Field(..., description="Dataset key: testgenevallite, testgeneval, humaneval, small_dataset.")
    split: str | None = Field(default=None, description="Optional dataset split.")
    limit: int | None = Field(default=5, ge=1, le=500, description="Max samples to evaluate (null for default full).")
    include_mutation: bool = Field(default=False, description="Run real AST mutation testing per sample.")
    max_steps: int = Field(default=15, ge=5, le=40, description="PPO step budget per sample.")


class BatchRunItemResponse(BaseModel):
    external_id: str
    function_name: str | None
    status: str
    line_coverage: float
    branch_coverage: float
    test_count: int
    passed_tests: int
    failed_tests: int
    compilation_rate: float
    mutation_score: float | None
    execution_time_ms: float
    error_message: str | None
    generated_test_code: str


class BatchRunSummaryResponse(BaseModel):
    job_id: int
    dataset_name: str
    dataset_role: str
    split: str
    status: str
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
    finished_at: str | None
    error_message: str | None
    items: list[BatchRunItemResponse] = Field(default_factory=list)


class CodePredictionRequest(BaseModel):
    source_code: str = Field(..., description="Python source code to predict test count & defect risk.")


class CodePredictionResponse(BaseModel):
    valid: bool
    estimated_optimum_test_count: int
    estimated_defect_count: float
    halstead_defect_estimate: float
    risk_level: str
    model_used: str
    factors: dict[str, Any]
    error: str | None
