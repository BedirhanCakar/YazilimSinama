from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from datetime import datetime, timezone

from backend.domain.entities import (
    CodeMetricsResult,
    CoverageEvaluationResult,
    GraphAnalysisResult,
    MutationEvaluationResult,
    RLGenerationResult,
)
from backend.domain.interfaces import AnalysisRepositoryInterface
from backend.infrastructure.database import DatabaseManager


def _hash_code(source_code: str) -> str:
    return hashlib.sha256(source_code.encode("utf-8", errors="replace")).hexdigest()


class SQLiteAnalysisRepository(AnalysisRepositoryInterface):
    """Repository implementation persisting normalized analysis records to SQLite."""

    def __init__(self, db_manager: DatabaseManager | None = None) -> None:
        self._db = db_manager or DatabaseManager()
        self._db.initialize()

    def upsert_dataset(self, name: str, role: str, file_path: str) -> int:
        with self._db.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO datasets (name, role, file_path)
                VALUES (?, ?, ?)
                ON CONFLICT(name) DO UPDATE SET
                    role = excluded.role,
                    file_path = excluded.file_path
                """,
                (name, role, file_path),
            )
            row = conn.execute(
                "SELECT id FROM datasets WHERE name = ?",
                (name,),
            ).fetchone()
            return int(row["id"])

    def _resolve_sample_id(
        self,
        conn,
        source_code: str,
        dataset_name: str | None,
        external_id: str | None,
    ) -> int | None:
        if not dataset_name or not external_id:
            return None
        ds_row = conn.execute(
            "SELECT id FROM datasets WHERE name = ?",
            (dataset_name,),
        ).fetchone()
        if ds_row is None:
            return None
        dataset_id = int(ds_row["id"])
        code_hash = _hash_code(source_code)
        conn.execute(
            """
            INSERT INTO code_samples (dataset_id, external_id, entry_point, code_hash, source_code)
            VALUES (?, ?, NULL, ?, ?)
            ON CONFLICT(dataset_id, external_id) DO UPDATE SET
                code_hash = excluded.code_hash,
                source_code = excluded.source_code
            """,
            (dataset_id, external_id, code_hash, source_code),
        )
        sample_row = conn.execute(
            "SELECT id FROM code_samples WHERE dataset_id = ? AND external_id = ?",
            (dataset_id, external_id),
        ).fetchone()
        return int(sample_row["id"]) if sample_row else None

    def save_graph_analysis(
        self,
        source_code: str,
        result: GraphAnalysisResult,
        dataset_name: str | None = None,
        external_id: str | None = None,
    ) -> int:
        now = datetime.now(timezone.utc).isoformat()
        code_hash = _hash_code(source_code)
        status = "success" if result.valid else "error"

        with self._db.get_connection() as conn:
            sample_id = self._resolve_sample_id(conn, source_code, dataset_name, external_id)
            cur = conn.execute(
                """
                INSERT INTO analysis_runs (sample_id, analysis_type, code_hash, status, error_message, created_at)
                VALUES (?, 'graph', ?, ?, ?, ?)
                """,
                (sample_id, code_hash, status, result.error, now),
            )
            run_id = int(cur.lastrowid)

            if result.valid:
                graph_payload = json.dumps(
                    {
                        "nodes": [asdict(n) for n in result.nodes],
                        "edges": [asdict(e) for e in result.edges],
                    },
                    ensure_ascii=False,
                )
                conn.execute(
                    """
                    INSERT INTO graph_results (run_id, node_count, edge_count, graph_json)
                    VALUES (?, ?, ?, ?)
                    """,
                    (run_id, result.node_count, result.edge_count, graph_payload),
                )
            return run_id

    def save_metrics_analysis(
        self,
        source_code: str,
        result: CodeMetricsResult,
        dataset_name: str | None = None,
        external_id: str | None = None,
    ) -> int:
        now = datetime.now(timezone.utc).isoformat()
        code_hash = _hash_code(source_code)
        status = "success" if result.valid else "error"

        with self._db.get_connection() as conn:
            sample_id = self._resolve_sample_id(conn, source_code, dataset_name, external_id)
            cur = conn.execute(
                """
                INSERT INTO analysis_runs (sample_id, analysis_type, code_hash, status, error_message, created_at)
                VALUES (?, 'metrics', ?, ?, ?, ?)
                """,
                (sample_id, code_hash, status, result.error, now),
            )
            run_id = int(cur.lastrowid)

            if result.valid:
                conn.execute(
                    """
                    INSERT INTO metric_results (
                        run_id, loc, lloc, sloc, comments, multi, blank,
                        halstead_difficulty, halstead_effort, halstead_length,
                        halstead_time, halstead_vocabulary, halstead_volume,
                        cyclomatic_complexity, maintainability_index
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        run_id,
                        result.loc,
                        result.lloc,
                        result.sloc,
                        result.comments,
                        result.multi,
                        result.blank,
                        result.halstead_difficulty,
                        result.halstead_effort,
                        result.halstead_length,
                        result.halstead_time,
                        result.halstead_vocabulary,
                        result.halstead_volume,
                        result.cyclomatic_complexity,
                        result.maintainability_index,
                    ),
                )
            return run_id

    def save_coverage_evaluation(
        self,
        source_code: str,
        result: CoverageEvaluationResult,
        dataset_name: str | None = None,
        external_id: str | None = None,
    ) -> int:
        now = datetime.now(timezone.utc).isoformat()
        code_hash = _hash_code(source_code)
        status = "timeout" if result.timed_out else ("success" if result.valid else "error")

        with self._db.get_connection() as conn:
            sample_id = self._resolve_sample_id(conn, source_code, dataset_name, external_id)
            cur = conn.execute(
                """
                INSERT INTO analysis_runs (sample_id, analysis_type, code_hash, status, error_message, created_at)
                VALUES (?, 'coverage', ?, ?, ?, ?)
                """,
                (sample_id, code_hash, status, result.error, now),
            )
            run_id = int(cur.lastrowid)

            if result.valid:
                conn.execute(
                    """
                    INSERT INTO coverage_results (
                        run_id, total_lines, covered_lines, missed_lines,
                        line_coverage, branch_coverage, total_branches, covered_branches,
                        total_tests, passed_tests, failed_tests, error_tests,
                        execution_time_ms, covered_lines_json, missed_lines_json, function_tree_json
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        run_id,
                        result.total_lines,
                        result.covered_lines,
                        result.missed_lines,
                        result.line_coverage,
                        result.branch_coverage,
                        result.total_branches,
                        result.covered_branches,
                        result.total_tests,
                        result.passed_tests,
                        result.failed_tests,
                        result.error_tests,
                        result.execution_time_ms,
                        json.dumps(result.covered_line_numbers),
                        json.dumps(result.missed_line_numbers),
                        json.dumps([asdict(f) for f in result.function_tree], ensure_ascii=False),
                    ),
                )
            return run_id

    def save_mutation_evaluation(
        self,
        source_code: str,
        result: MutationEvaluationResult,
        dataset_name: str | None = None,
        external_id: str | None = None,
    ) -> int:
        now = datetime.now(timezone.utc).isoformat()
        code_hash = _hash_code(source_code)
        status = "timeout" if result.timed_out else ("success" if result.valid else "error")

        with self._db.get_connection() as conn:
            sample_id = self._resolve_sample_id(conn, source_code, dataset_name, external_id)
            cur = conn.execute(
                """
                INSERT INTO analysis_runs (sample_id, analysis_type, code_hash, status, error_message, created_at)
                VALUES (?, 'mutation', ?, ?, ?, ?)
                """,
                (sample_id, code_hash, status, result.error, now),
            )
            run_id = int(cur.lastrowid)

            if result.valid:
                conn.execute(
                    """
                    INSERT INTO mutation_results (
                        run_id, compilation_rate, compiled_tests, total_test_functions,
                        total_mutants, killed_mutants, survived_mutants, timeout_mutants,
                        mutation_score, execution_time_ms, mutants_json
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        run_id,
                        result.compilation_rate,
                        result.compiled_tests,
                        result.total_test_functions,
                        result.total_mutants,
                        result.killed_mutants,
                        result.survived_mutants,
                        result.timeout_mutants,
                        result.mutation_score,
                        result.execution_time_ms,
                        json.dumps([asdict(m) for m in result.mutants], ensure_ascii=False),
                    ),
                )
            return run_id

    def save_rl_generation(
        self,
        source_code: str,
        result: RLGenerationResult,
        dataset_name: str | None = None,
        external_id: str | None = None,
    ) -> int:
        now = datetime.now(timezone.utc).isoformat()
        code_hash = _hash_code(source_code)
        status = "timeout" if result.timed_out else ("success" if result.valid else "error")

        with self._db.get_connection() as conn:
            sample_id = self._resolve_sample_id(conn, source_code, dataset_name, external_id)
            cur = conn.execute(
                """
                INSERT INTO analysis_runs (sample_id, analysis_type, code_hash, status, error_message, created_at)
                VALUES (?, 'rl_generation', ?, ?, ?, ?)
                """,
                (sample_id, code_hash, status, result.error, now),
            )
            run_id = int(cur.lastrowid)

            if result.valid:
                conn.execute(
                    """
                    INSERT INTO rl_generation_runs (
                        run_id, function_name, generated_test_code,
                        line_coverage, branch_coverage, total_tests,
                        passed_tests, failed_tests, compilation_rate,
                        mutation_score, execution_time_ms, step_history_json
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        run_id,
                        result.function_name,
                        result.generated_test_code,
                        result.line_coverage,
                        result.branch_coverage,
                        result.total_tests,
                        result.passed_tests,
                        result.failed_tests,
                        result.compilation_rate,
                        result.mutation_score,
                        result.execution_time_ms,
                        json.dumps([asdict(s) for s in result.step_history], ensure_ascii=False),
                    ),
                )
            return run_id
