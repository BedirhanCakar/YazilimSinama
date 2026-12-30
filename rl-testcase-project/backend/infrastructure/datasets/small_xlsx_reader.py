from __future__ import annotations

from pathlib import Path

from openpyxl import load_workbook

from backend.domain.entities import DatasetItem, DatasetRole, DatasetSummary
from backend.infrastructure.datasets.base import BaseDatasetReader


class SmallXlsxReader(BaseDatasetReader):
    """Reads real Python functions from data/67_Phython_Code_Small_DataSet.xlsx.

    Verified workbook structure: single sheet ('Sayfa1'), column A, no header row,
    where each non-empty row contains a Python function definition.
    """

    def __init__(self, file_path: Path) -> None:
        super().__init__(file_path)
        self._cache: list[tuple[int, str, str]] | None = None

    @property
    def name(self) -> str:
        return "small_dataset"

    @property
    def role(self) -> DatasetRole:
        return DatasetRole.EXTERNAL_TEST

    def _load_rows(self) -> list[tuple[int, str, str]]:
        if self._cache is None:
            if not self._file_path.exists():
                return []
            wb = load_workbook(filename=self._file_path, read_only=True, data_only=True)
            try:
                sheet = wb.active
                sheet_name = sheet.title
                rows: list[tuple[int, str, str]] = []
                for idx, row in enumerate(sheet.iter_rows(min_col=1, max_col=1, values_only=True), start=1):
                    cell_val = row[0]
                    if cell_val is None:
                        continue
                    code_text = str(cell_val)
                    if code_text.strip():
                        rows.append((idx, sheet_name, code_text))
                self._cache = rows
            finally:
                wb.close()
        return self._cache

    def _to_item(self, row_idx: int, sheet_name: str, code_text: str) -> DatasetItem:
        entry_point = self._extract_first_function_name(code_text)
        return DatasetItem(
            dataset=self.name,
            item_id=f"small_py_{row_idx}",
            source_code=code_text,
            entry_point=entry_point,
            split="default",
            reference_test=None,
            metadata={
                "sheet_name": sheet_name,
                "excel_row": row_idx,
                "column": "A",
            },
        )

    def get_summary(self) -> DatasetSummary:
        exists = self._file_path.exists()
        rows = self._load_rows() if exists else []
        return DatasetSummary(
            name=self.name,
            role=self.role,
            file_path=str(self._file_path),
            file_exists=exists,
            splits=["default"] if exists else [],
            total_items=len(rows) if exists else 0,
            file_size_mb=self._file_size_mb(),
        )

    def read_items(
        self,
        split: str | None = None,
        offset: int = 0,
        limit: int = 20,
    ) -> list[DatasetItem]:
        rows = self._load_rows()
        sliced = rows[max(0, offset) : max(0, offset) + max(0, limit)]
        return [self._to_item(idx, sheet, code) for idx, sheet, code in sliced]

    def get_item_by_id(
        self,
        item_id: str,
        split: str | None = None,
    ) -> DatasetItem | None:
        for idx, sheet, code in self._load_rows():
            if f"small_py_{idx}" == item_id:
                return self._to_item(idx, sheet, code)
        return None
