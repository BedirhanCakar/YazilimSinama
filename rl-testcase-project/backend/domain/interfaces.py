from __future__ import annotations

from abc import ABC, abstractmethod

from backend.domain.entities import (
    CodeMetricsResult,
    CoverageEvaluationResult,
    DatasetItem,
    DatasetRole,
    DatasetSummary,
    GraphAnalysisResult,
    MutationEvaluationResult,
    RLGenerationResult,
)


class DatasetReaderStrategy(ABC):
    """Strategy interface for reading a specific dataset format into DatasetItem records."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Canonical dataset key."""

    @property
    @abstractmethod
    def role(self) -> DatasetRole:
        """Data leakage prevention role."""

    @abstractmethod
    def get_summary(self) -> DatasetSummary:
        """Return real metadata about the dataset on disk."""

    @abstractmethod
    def read_items(
        self,
        split: str | None = None,
        offset: int = 0,
        limit: int = 20,
    ) -> list[DatasetItem]:
        """Read a slice of DatasetItem records without fabricating data."""

    @abstractmethod
    def get_item_by_id(
        self,
        item_id: str,
        split: str | None = None,
    ) -> DatasetItem | None:
        """Fetch a single item by its external identifier."""


class GraphAnalyzerInterface(ABC):
    """Contract for US-1 AST + NetworkX graph analysis."""

    @abstractmethod
    def analyze(self, source_code: str) -> GraphAnalysisResult:
        """Analyze Python source code and return a directed call/structure graph."""


class MetricsAnalyzerInterface(ABC):
    """Contract for US-2 Radon 14-metric calculation."""

    @abstractmethod
    def analyze(self, source_code: str) -> CodeMetricsResult:
        """Compute all 14 real Radon metrics for Python source code."""


class AnalysisRepositoryInterface(ABC):
    """Repository contract for persisting datasets and analysis runs in SQLite."""

    @abstractmethod
    def upsert_dataset(self, name: str, role: str, file_path: str) -> int:
        """Insert or update dataset metadata and return its primary key."""

    @abstractmethod
    def save_graph_analysis(
        self,
        source_code: str,
        result: GraphAnalysisResult,
        dataset_name: str | None = None,
        external_id: str | None = None,
    ) -> int:
        """Persist a graph analysis run and return its run_id."""

    @abstractmethod
    def save_metrics_analysis(
        self,
        source_code: str,
        result: CodeMetricsResult,
        dataset_name: str | None = None,
        external_id: str | None = None,
    ) -> int:
        """Persist a metrics analysis run and return its run_id."""

    @abstractmethod
    def save_coverage_evaluation(
        self,
        source_code: str,
        result: CoverageEvaluationResult,
        dataset_name: str | None = None,
        external_id: str | None = None,
    ) -> int:
        """Persist a coverage evaluation run and return its run_id."""

    @abstractmethod
    def save_mutation_evaluation(
        self,
        source_code: str,
        result: MutationEvaluationResult,
        dataset_name: str | None = None,
        external_id: str | None = None,
    ) -> int:
        """Persist a mutation evaluation run and return its run_id."""

    @abstractmethod
    def save_rl_generation(
        self,
        source_code: str,
        result: RLGenerationResult,
        dataset_name: str | None = None,
        external_id: str | None = None,
    ) -> int:
        """Persist a live RL test generation run and return its run_id."""
