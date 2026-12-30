from __future__ import annotations

from pathlib import Path

from backend.domain.entities import DatasetRole
from backend.domain.interfaces import DatasetReaderStrategy
from backend.infrastructure.datasets.humaneval_reader import HumanEvalReader
from backend.infrastructure.datasets.small_xlsx_reader import SmallXlsxReader
from backend.infrastructure.datasets.testgeneval_reader import TestGenEvalReader


DEFAULT_DATA_DIR = Path(__file__).resolve().parents[3] / "data"


class DatasetReaderFactory:
    """Factory creating unified DatasetReaderStrategy instances for all 4 real datasets."""

    def __init__(self, data_dir: Path | str | None = None) -> None:
        self._data_dir = Path(data_dir) if data_dir else DEFAULT_DATA_DIR
        self._readers: dict[str, DatasetReaderStrategy] = {
            "humaneval": HumanEvalReader(self._data_dir / "humaneval.json"),
            "small_dataset": SmallXlsxReader(
                self._data_dir / "67_Phython_Code_Small_DataSet.xlsx"
            ),
            "testgenevallite": TestGenEvalReader(
                file_path=self._data_dir / "testgenevallite.json",
                dataset_name="testgenevallite",
                dataset_role=DatasetRole.REWARD_TUNING,
                default_splits=["test", "dev"],
            ),
            "testgeneval": TestGenEvalReader(
                file_path=self._data_dir / "testgeneval.json",
                dataset_name="testgeneval",
                dataset_role=DatasetRole.RL_TRAINING,
                default_splits=["test", "dev", "train"],
            ),
        }

    def available_datasets(self) -> list[str]:
        return list(self._readers.keys())

    def get_reader(self, dataset_name: str) -> DatasetReaderStrategy:
        key = dataset_name.strip().lower()
        aliases = {
            "67_phython_code_small_dataset": "small_dataset",
            "67_phython_code_small_dataset.xlsx": "small_dataset",
        }
        key = aliases.get(key, key)
        if key not in self._readers:
            raise ValueError(
                f"Unknown dataset '{dataset_name}'. "
                f"Supported datasets: {self.available_datasets()}"
            )
        return self._readers[key]

    def get_all_readers(self) -> list[DatasetReaderStrategy]:
        return list(self._readers.values())
