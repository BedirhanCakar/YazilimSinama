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
