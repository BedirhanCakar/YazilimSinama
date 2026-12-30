from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from datetime import datetime, timezone

from backend.domain.entities import (
    BatchRunItemResult,
    BatchRunSummary,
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

    # ------------------------------------------------------------------
    # US-6: Batch Runs & Items (3NF)
    # ------------------------------------------------------------------

    def create_batch_run(
        self,
        dataset_name: str,
        dataset_role: str,
        file_path: str,
        split: str,
        include_mutation: bool,
        total_items: int,
    ) -> int:
        dataset_id = self.upsert_dataset(dataset_name, dataset_role, file_path)
        now = datetime.now(timezone.utc).isoformat()
        with self._db.get_connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO batch_runs (
                    dataset_id, dataset_role, split, status, include_mutation,
                    total_items, started_at
                )
                VALUES (?, ?, ?, 'queued', ?, ?, ?)
                """,
                (dataset_id, dataset_role, split, 1 if include_mutation else 0, total_items, now),
            )
            return int(cur.lastrowid)

    def update_batch_run_status(
        self,
        job_id: int,
        status: str,
        total_items: int | None = None,
        error_message: str | None = None,
    ) -> None:
        finished_at = (
            datetime.now(timezone.utc).isoformat()
            if status in ("completed", "failed")
            else None
        )
        with self._db.get_connection() as conn:
            if total_items is not None:
                conn.execute(
                    """
                    UPDATE batch_runs
                    SET status = ?, total_items = ?, error_message = ?, finished_at = COALESCE(?, finished_at)
                    WHERE id = ?
                    """,
                    (status, total_items, error_message, finished_at, job_id),
                )
            else:
                conn.execute(
                    """
                    UPDATE batch_runs
                    SET status = ?, error_message = ?, finished_at = COALESCE(?, finished_at)
                    WHERE id = ?
                    """,
                    (status, error_message, finished_at, job_id),
                )

    def add_batch_run_item(self, job_id: int, item: BatchRunItemResult) -> None:
        with self._db.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO batch_run_items (
                    batch_run_id, external_id, function_name, status,
                    line_coverage, branch_coverage, test_count, passed_tests, failed_tests,
                    compilation_rate, mutation_score, execution_time_ms,
                    error_message, generated_test_code
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    item.external_id,
                    item.function_name,
                    item.status,
                    item.line_coverage,
                    item.branch_coverage,
                    item.test_count,
                    item.passed_tests,
                    item.failed_tests,
                    item.compilation_rate,
                    item.mutation_score,
                    item.execution_time_ms,
                    item.error_message,
                    item.generated_test_code,
                ),
            )

            agg = conn.execute(
                """
                SELECT
                    COUNT(*) AS processed,
                    SUM(CASE WHEN status = 'success' THEN 1 ELSE 0 END) AS succ,
                    SUM(CASE WHEN status != 'success' THEN 1 ELSE 0 END) AS errs,
                    AVG(CASE WHEN status = 'success' THEN line_coverage END) AS avg_lc,
                    AVG(CASE WHEN status = 'success' THEN branch_coverage END) AS avg_bc,
                    AVG(CASE WHEN status = 'success' THEN test_count END) AS avg_tc,
                    AVG(CASE WHEN status = 'success' THEN compilation_rate END) AS avg_cr,
                    AVG(CASE WHEN status = 'success' AND mutation_score IS NOT NULL THEN mutation_score END) AS avg_ms,
                    SUM(execution_time_ms) AS tot_time,
                    AVG(execution_time_ms) AS avg_time
                FROM batch_run_items
                WHERE batch_run_id = ?
                """,
                (job_id,),
            ).fetchone()

            conn.execute(
                """
                UPDATE batch_runs
                SET processed_items = ?,
                    success_count = ?,
                    error_count = ?,
                    avg_line_coverage = ?,
                    avg_branch_coverage = ?,
                    avg_test_count = ?,
                    avg_compilation_rate = ?,
                    avg_mutation_score = ?,
                    total_execution_time_ms = ?,
                    avg_execution_time_ms = ?
                WHERE id = ?
                """,
                (
                    int(agg["processed"] or 0),
                    int(agg["succ"] or 0),
                    int(agg["errs"] or 0),
                    round(float(agg["avg_lc"] or 0.0), 2),
                    round(float(agg["avg_bc"] or 0.0), 2),
                    round(float(agg["avg_tc"] or 0.0), 2),
                    round(float(agg["avg_cr"] or 0.0), 2),
                    round(float(agg["avg_ms"]), 2) if agg["avg_ms"] is not None else None,
                    round(float(agg["tot_time"] or 0.0), 4),
                    round(float(agg["avg_time"] or 0.0), 4),
                    job_id,
                ),
            )

    @staticmethod
    def _row_to_batch_summary(
        row,
        items: list[BatchRunItemResult] | None = None,
    ) -> BatchRunSummary:
        total = int(row["total_items"])
        processed = int(row["processed_items"])
        progress = round((processed / total) * 100.0, 2) if total > 0 else (
            100.0 if row["status"] == "completed" else 0.0
        )
        return BatchRunSummary(
            job_id=int(row["id"]),
            dataset_name=str(row["dataset_name"]),
            dataset_role=str(row["dataset_role"]),
            split=str(row["split"]),
            status=str(row["status"]),
            include_mutation=bool(row["include_mutation"]),
            total_items=total,
            processed_items=processed,
            progress_percent=min(100.0, progress),
            success_count=int(row["success_count"]),
            error_count=int(row["error_count"]),
            avg_line_coverage=float(row["avg_line_coverage"]),
            avg_branch_coverage=float(row["avg_branch_coverage"]),
            avg_test_count=float(row["avg_test_count"]),
            avg_compilation_rate=float(row["avg_compilation_rate"]),
            avg_mutation_score=(
                float(row["avg_mutation_score"])
                if row["avg_mutation_score"] is not None
                else None
            ),
            total_execution_time_ms=float(row["total_execution_time_ms"]),
            avg_execution_time_ms=float(row["avg_execution_time_ms"]),
            started_at=str(row["started_at"]),
            finished_at=str(row["finished_at"]) if row["finished_at"] else None,
            error_message=str(row["error_message"]) if row["error_message"] else None,
            items=items or [],
        )

    def list_batch_runs(self, limit: int = 50) -> list[BatchRunSummary]:
        with self._db.get_connection() as conn:
            rows = conn.execute(
                """
                SELECT b.*, d.name AS dataset_name
                FROM batch_runs b
                JOIN datasets d ON d.id = b.dataset_id
                ORDER BY b.id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [self._row_to_batch_summary(r) for r in rows]

    def get_batch_run(
        self,
        job_id: int,
        include_items: bool = True,
    ) -> BatchRunSummary | None:
        with self._db.get_connection() as conn:
            row = conn.execute(
                """
                SELECT b.*, d.name AS dataset_name
                FROM batch_runs b
                JOIN datasets d ON d.id = b.dataset_id
                WHERE b.id = ?
                """,
                (job_id,),
            ).fetchone()
            if row is None:
                return None

            items: list[BatchRunItemResult] = []
            if include_items:
                item_rows = conn.execute(
                    """
                    SELECT *
                    FROM batch_run_items
                    WHERE batch_run_id = ?
                    ORDER BY id ASC
                    """,
                    (job_id,),
                ).fetchall()
                items = [
                    BatchRunItemResult(
                        external_id=str(ir["external_id"]),
                        function_name=ir["function_name"],
                        status=str(ir["status"]),
                        line_coverage=float(ir["line_coverage"]),
                        branch_coverage=float(ir["branch_coverage"]),
                        test_count=int(ir["test_count"]),
                        passed_tests=int(ir["passed_tests"]),
                        failed_tests=int(ir["failed_tests"]),
                        compilation_rate=float(ir["compilation_rate"]),
                        mutation_score=(
                            float(ir["mutation_score"])
                            if ir["mutation_score"] is not None
                            else None
                        ),
                        execution_time_ms=float(ir["execution_time_ms"]),
                        error_message=ir["error_message"],
                        generated_test_code=str(ir["generated_test_code"] or ""),
                    )
                    for ir in item_rows
                ]
            return self._row_to_batch_summary(row, items=items)

    def get_latest_completed_by_dataset(self) -> list[BatchRunSummary]:
        with self._db.get_connection() as conn:
            rows = conn.execute(
                """
                SELECT b.*, d.name AS dataset_name
                FROM batch_runs b
                JOIN datasets d ON d.id = b.dataset_id
                WHERE b.id IN (
                    SELECT MAX(id)
                    FROM batch_runs
                    WHERE status = 'completed'
                    GROUP BY dataset_id
                )
                ORDER BY d.name ASC
                """
            ).fetchall()
            return [self._row_to_batch_summary(r) for r in rows]
