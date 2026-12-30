from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from datetime import datetime, timezone

from backend.domain.entities import CodeMetricsResult, GraphAnalysisResult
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
