from __future__ import annotations

from pathlib import Path
from typing import Iterator

import ijson

from backend.domain.entities import DatasetItem, DatasetRole, DatasetSummary
from backend.infrastructure.datasets.base import BaseDatasetReader


class TestGenEvalReader(BaseDatasetReader):
    """Streaming JSON reader for TestGenEval and TestGenEvalLite via ijson.

    Avoids loading multi-gigabyte JSON files into memory while returning exact
    real records from disk.
    """

    EAGER_COUNT_MAX_MB = 50.0

    def __init__(
        self,
        file_path: Path,
        dataset_name: str,
        dataset_role: DatasetRole,
        default_splits: list[str],
    ) -> None:
        super().__init__(file_path)
        self._name = dataset_name
        self._role = dataset_role
        self._default_splits = default_splits
        self._cached_count: int | None = None

    @property
    def name(self) -> str:
        return self._name

    @property
    def role(self) -> DatasetRole:
        return self._role

    def _iter_split_records(self, split: str) -> Iterator[dict]:
        if not self._file_path.exists():
            return
        with self._file_path.open("rb") as f:
            yield from ijson.items(f, f"{split}.item")

    def _to_item(self, record: dict, split: str) -> DatasetItem:
        item_id = str(record.get("id") or record.get("instance_id") or "")
        return DatasetItem(
            dataset=self.name,
            item_id=item_id,
            source_code=str(record.get("code_src", "")),
            entry_point=record.get("code_file"),
            split=split,
            reference_test=record.get("test_src"),
            metadata={
                "repo": record.get("repo"),
                "base_commit": record.get("base_commit"),
                "version": record.get("version"),
                "instance_id": record.get("instance_id"),
                "test_file": record.get("test_file"),
            },
        )

    def _count_small_file(self) -> int | None:
        if not self._file_path.exists():
            return 0
        if self._file_size_mb() > self.EAGER_COUNT_MAX_MB:
            return None
        if self._cached_count is None:
            total = 0
            for sp in self._default_splits:
                for _ in self._iter_split_records(sp):
                    total += 1
            self._cached_count = total
        return self._cached_count

    def get_summary(self) -> DatasetSummary:
        exists = self._file_path.exists()
        return DatasetSummary(
            name=self.name,
            role=self.role,
            file_path=str(self._file_path),
            file_exists=exists,
            splits=list(self._default_splits) if exists else [],
            total_items=self._count_small_file() if exists else 0,
            file_size_mb=self._file_size_mb(),
        )

    def read_items(
        self,
        split: str | None = None,
        offset: int = 0,
        limit: int = 20,
    ) -> list[DatasetItem]:
        target_split = split or (self._default_splits[0] if self._default_splits else "test")
        if target_split not in self._default_splits:
            raise ValueError(
                f"Invalid split '{target_split}' for dataset '{self.name}'. "
                f"Available splits: {self._default_splits}"
            )
        start = max(0, offset)
        end = start + max(0, limit)
        items: list[DatasetItem] = []
        for idx, record in enumerate(self._iter_split_records(target_split)):
            if idx < start:
                continue
            if idx >= end:
                break
            items.append(self._to_item(record, target_split))
        return items

    def get_item_by_id(
        self,
        item_id: str,
        split: str | None = None,
    ) -> DatasetItem | None:
        splits_to_check = [split] if split else self._default_splits
        for sp in splits_to_check:
            if sp not in self._default_splits:
                continue
            for record in self._iter_split_records(sp):
                rec_id = str(record.get("id") or record.get("instance_id") or "")
                if rec_id == item_id:
                    return self._to_item(record, sp)
        return None
