from __future__ import annotations

import json
from pathlib import Path

from backend.domain.entities import DatasetItem, DatasetRole, DatasetSummary
from backend.infrastructure.datasets.base import BaseDatasetReader


class HumanEvalReader(BaseDatasetReader):
    """Reads real records from data/humaneval.json (External Test)."""

    def __init__(self, file_path: Path) -> None:
        super().__init__(file_path)
        self._cache: list[dict] | None = None

    @property
    def name(self) -> str:
        return "humaneval"

    @property
    def role(self) -> DatasetRole:
        return DatasetRole.EXTERNAL_TEST

    def _load_raw(self) -> list[dict]:
        if self._cache is None:
            if not self._file_path.exists():
                return []
            with self._file_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                self._cache = data.get("test", [])
            elif isinstance(data, list):
                self._cache = data
            else:
                self._cache = []
        return self._cache

    def _to_item(self, row: dict) -> DatasetItem:
        prompt = row.get("prompt", "")
        canonical = row.get("canonical_solution", "")
        full_code = f"{prompt}{canonical}"
        return DatasetItem(
            dataset=self.name,
            item_id=str(row.get("task_id", "")),
            source_code=full_code,
            entry_point=row.get("entry_point"),
            split="test",
            reference_test=row.get("test"),
            metadata={
                "has_prompt": bool(prompt),
                "has_canonical_solution": bool(canonical),
            },
        )

    def get_summary(self) -> DatasetSummary:
        exists = self._file_path.exists()
        rows = self._load_raw() if exists else []
        return DatasetSummary(
            name=self.name,
            role=self.role,
            file_path=str(self._file_path),
            file_exists=exists,
            splits=["test"] if exists else [],
            total_items=len(rows) if exists else 0,
            file_size_mb=self._file_size_mb(),
        )

    def read_items(
        self,
        split: str | None = None,
        offset: int = 0,
        limit: int = 20,
    ) -> list[DatasetItem]:
        rows = self._load_raw()
        sliced = rows[max(0, offset) : max(0, offset) + max(0, limit)]
        return [self._to_item(r) for r in sliced]

    def get_item_by_id(
        self,
        item_id: str,
        split: str | None = None,
    ) -> DatasetItem | None:
        for row in self._load_raw():
            if str(row.get("task_id", "")) == item_id:
                return self._to_item(row)
        return None
