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
