from __future__ import annotations

import contextlib
import sqlite3
import threading
from pathlib import Path
from typing import Iterator


DEFAULT_DB_PATH = Path(__file__).resolve().parents[1] / "app.db"


SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS datasets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    role TEXT NOT NULL,
    file_path TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS code_samples (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_id INTEGER NOT NULL,
    external_id TEXT NOT NULL,
    entry_point TEXT,
    code_hash TEXT NOT NULL,
    source_code TEXT NOT NULL,
    FOREIGN KEY (dataset_id) REFERENCES datasets(id) ON DELETE CASCADE,
    UNIQUE(dataset_id, external_id)
);

CREATE TABLE IF NOT EXISTS analysis_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sample_id INTEGER,
    analysis_type TEXT NOT NULL,
    code_hash TEXT NOT NULL,
    status TEXT NOT NULL,
    error_message TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (sample_id) REFERENCES code_samples(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS graph_results (
    run_id INTEGER PRIMARY KEY,
    node_count INTEGER NOT NULL,
    edge_count INTEGER NOT NULL,
    graph_json TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES analysis_runs(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS metric_results (
    run_id INTEGER PRIMARY KEY,
    loc INTEGER NOT NULL,
    lloc INTEGER NOT NULL,
    sloc INTEGER NOT NULL,
    comments INTEGER NOT NULL,
    multi INTEGER NOT NULL,
    blank INTEGER NOT NULL,
    halstead_difficulty REAL NOT NULL,
    halstead_effort REAL NOT NULL,
    halstead_length INTEGER NOT NULL,
    halstead_time REAL NOT NULL,
    halstead_vocabulary INTEGER NOT NULL,
    halstead_volume REAL NOT NULL,
    cyclomatic_complexity REAL NOT NULL,
    maintainability_index REAL NOT NULL,
    FOREIGN KEY (run_id) REFERENCES analysis_runs(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS coverage_results (
    run_id INTEGER PRIMARY KEY,
    total_lines INTEGER NOT NULL,
    covered_lines INTEGER NOT NULL,
    missed_lines INTEGER NOT NULL,
    line_coverage REAL NOT NULL,
    branch_coverage REAL NOT NULL,
    total_branches INTEGER NOT NULL,
    covered_branches INTEGER NOT NULL,
    total_tests INTEGER NOT NULL,
    passed_tests INTEGER NOT NULL,
    failed_tests INTEGER NOT NULL,
    error_tests INTEGER NOT NULL,
    execution_time_ms REAL NOT NULL,
    covered_lines_json TEXT NOT NULL,
    missed_lines_json TEXT NOT NULL,
    function_tree_json TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES analysis_runs(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS mutation_results (
    run_id INTEGER PRIMARY KEY,
    compilation_rate REAL NOT NULL,
    compiled_tests INTEGER NOT NULL,
    total_test_functions INTEGER NOT NULL,
    total_mutants INTEGER NOT NULL,
    killed_mutants INTEGER NOT NULL,
    survived_mutants INTEGER NOT NULL,
    timeout_mutants INTEGER NOT NULL,
    mutation_score REAL NOT NULL,
    execution_time_ms REAL NOT NULL,
    mutants_json TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES analysis_runs(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS rl_generation_runs (
    run_id INTEGER PRIMARY KEY,
    function_name TEXT,
    generated_test_code TEXT NOT NULL,
    line_coverage REAL NOT NULL,
    branch_coverage REAL NOT NULL,
    total_tests INTEGER NOT NULL,
    passed_tests INTEGER NOT NULL,
    failed_tests INTEGER NOT NULL,
    compilation_rate REAL NOT NULL,
    mutation_score REAL,
    execution_time_ms REAL NOT NULL,
    step_history_json TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES analysis_runs(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS batch_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_id INTEGER NOT NULL,
    dataset_role TEXT NOT NULL,
    split TEXT NOT NULL,
    status TEXT NOT NULL,
    include_mutation INTEGER NOT NULL DEFAULT 0,
    total_items INTEGER NOT NULL DEFAULT 0,
    processed_items INTEGER NOT NULL DEFAULT 0,
    success_count INTEGER NOT NULL DEFAULT 0,
    error_count INTEGER NOT NULL DEFAULT 0,
    avg_line_coverage REAL NOT NULL DEFAULT 0.0,
    avg_branch_coverage REAL NOT NULL DEFAULT 0.0,
    avg_test_count REAL NOT NULL DEFAULT 0.0,
    avg_compilation_rate REAL NOT NULL DEFAULT 0.0,
    avg_mutation_score REAL,
    total_execution_time_ms REAL NOT NULL DEFAULT 0.0,
    avg_execution_time_ms REAL NOT NULL DEFAULT 0.0,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    error_message TEXT,
    FOREIGN KEY (dataset_id) REFERENCES datasets(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS batch_run_items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    batch_run_id INTEGER NOT NULL,
    external_id TEXT NOT NULL,
    function_name TEXT,
    status TEXT NOT NULL,
    line_coverage REAL NOT NULL DEFAULT 0.0,
    branch_coverage REAL NOT NULL DEFAULT 0.0,
    test_count INTEGER NOT NULL DEFAULT 0,
    passed_tests INTEGER NOT NULL DEFAULT 0,
    failed_tests INTEGER NOT NULL DEFAULT 0,
    compilation_rate REAL NOT NULL DEFAULT 0.0,
    mutation_score REAL,
    execution_time_ms REAL NOT NULL DEFAULT 0.0,
    error_message TEXT,
    generated_test_code TEXT,
    FOREIGN KEY (batch_run_id) REFERENCES batch_runs(id) ON DELETE CASCADE
);
"""


class DatabaseManager:
    """Thread-safe Singleton managing normalized (3NF) SQLite connections."""

    _instance: DatabaseManager | None = None
    _lock = threading.Lock()

    def __new__(cls, db_path: Path | str | None = None) -> DatabaseManager:
        with cls._lock:
            if cls._instance is None:
                instance = super().__new__(cls)
                instance._db_path = Path(db_path) if db_path else DEFAULT_DB_PATH
                instance._initialized = False
                cls._instance = instance
            elif db_path is not None and Path(db_path) != cls._instance._db_path:
                cls._instance._db_path = Path(db_path)
                cls._instance._initialized = False
        return cls._instance

    @classmethod
    def reset_for_tests(cls, db_path: Path | str) -> DatabaseManager:
        """Re-point Singleton to an isolated test database."""
        with cls._lock:
            cls._instance = None
        manager = cls(db_path=db_path)
        manager.initialize()
        return manager

    @property
    def db_path(self) -> Path:
        return self._db_path

    @contextlib.contextmanager
    def get_connection(self) -> Iterator[sqlite3.Connection]:
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def initialize(self) -> None:
        with self._lock:
            if self._initialized and self._db_path.exists():
                return
            with self.get_connection() as conn:
                conn.executescript(SCHEMA_SQL)
            self._initialized = True
