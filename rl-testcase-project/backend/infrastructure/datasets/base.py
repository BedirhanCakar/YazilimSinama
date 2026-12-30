from __future__ import annotations

import ast
from pathlib import Path

from backend.domain.interfaces import DatasetReaderStrategy


class BaseDatasetReader(DatasetReaderStrategy):
    """Shared utilities for file-backed dataset readers."""

    def __init__(self, file_path: Path) -> None:
        self._file_path = Path(file_path)

    @property
    def file_path(self) -> Path:
        return self._file_path

    def _file_size_mb(self) -> float:
        if not self._file_path.exists():
            return 0.0
        return round(self._file_path.stat().st_size / (1024 * 1024), 4)

    @staticmethod
    def _extract_first_function_name(source_code: str) -> str | None:
        try:
            tree = ast.parse(source_code)
        except SyntaxError:
            return None
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                return node.name
        return None
