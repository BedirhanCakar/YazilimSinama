from __future__ import annotations

from backend.domain.entities import DatasetItem, DatasetSummary
from backend.domain.interfaces import AnalysisRepositoryInterface
from backend.infrastructure.datasets.factory import DatasetReaderFactory


class DatasetService:
    """Application service exposing real datasets through the Factory."""

    def __init__(
        self,
        factory: DatasetReaderFactory,
        repository: AnalysisRepositoryInterface | None = None,
    ) -> None:
        self._factory = factory
        self._repository = repository

    def list_datasets(self) -> list[DatasetSummary]:
        summaries: list[DatasetSummary] = []
        for reader in self._factory.get_all_readers():
            summary = reader.get_summary()
            if self._repository is not None:
                self._repository.upsert_dataset(
                    name=summary.name,
                    role=summary.role.value,
                    file_path=summary.file_path,
                )
            summaries.append(summary)
        return summaries

    def get_samples(
        self,
        dataset_name: str,
        split: str | None = None,
        offset: int = 0,
        limit: int = 20,
    ) -> list[DatasetItem]:
        reader = self._factory.get_reader(dataset_name)
        return reader.read_items(split=split, offset=offset, limit=limit)

    def get_sample_by_id(
        self,
        dataset_name: str,
        item_id: str,
        split: str | None = None,
    ) -> DatasetItem | None:
        reader = self._factory.get_reader(dataset_name)
        return reader.get_item_by_id(item_id=item_id, split=split)
