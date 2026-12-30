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
