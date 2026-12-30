from __future__ import annotations

import csv
import io
import json
import threading
import time
from dataclasses import asdict

from backend.application.rl_generation_service import RLGenerationService, RLModelLoader
from backend.domain.entities import BatchRunItemResult, BatchRunSummary
from backend.infrastructure.datasets.factory import DatasetReaderFactory
from backend.infrastructure.repositories import SQLiteAnalysisRepository
from backend.infrastructure.rl.function_extractor import extract_functions_from_reader


EXPERIMENT_ROLES: dict[str, str] = {
    "testgenevallite": "reward_tuning",
    "testgeneval": "main_experiment",
    "humaneval": "external_test",
    "small_dataset": "external_test",
}


class BatchEvaluationService:
    """US-6: Asynchronous batch RL evaluation across all 4 datasets with SQLite reporting & CSV/JSON export."""

    def __init__(
        self,
        factory: DatasetReaderFactory,
        repository: SQLiteAnalysisRepository,
        rl_service: RLGenerationService | None = None,
    ) -> None:
        self._factory = factory
        self._repository = repository
        self._rl_service = rl_service or RLGenerationService(
            model_loader=RLModelLoader(),
            repository=None,
            subprocess_timeout=3.0,
        )

    def _collect_targets(
        self,
        dataset_name: str,
        split: str | None,
        limit: int | None,
    ) -> tuple[str, str, str, list[tuple[str, str, str | None]]]:
        """Return (canonical_name, role, resolved_split, [(external_id, source_code, entry_point)])."""
        reader = self._factory.get_reader(dataset_name)
        canonical = reader.name
        role = EXPERIMENT_ROLES.get(canonical, reader.role.value)
        summary = reader.get_summary()
        resolved_split = split or (summary.splits[0] if summary.splits else "test")

        targets: list[tuple[str, str, str | None]] = []

        if canonical in ("testgenevallite", "testgeneval"):
            target_count = limit if limit is not None else 50
            max_records = max(60, target_count * 6)
            extracted = extract_functions_from_reader(
                reader=reader,
                split=resolved_split,
                max_records=max_records,
                max_functions=target_count,
                min_lines=4,
            )
            for fn in extracted:
                targets.append((f"{fn.item_id}::{fn.function_name}", fn.source_code, fn.function_name))
        else:
            effective_limit = limit if limit is not None else (summary.total_items or 200)
            items = reader.read_items(split=resolved_split, offset=0, limit=effective_limit)
            for item in items:
                targets.append((item.item_id, item.source_code, item.entry_point))

        return canonical, role, resolved_split, targets

    def _execute_job(
        self,
        job_id: int,
        canonical: str,
        targets: list[tuple[str, str, str | None]],
        include_mutation: bool,
        max_steps: int,
    ) -> None:
        self._repository.update_batch_run_status(job_id, "running", total_items=len(targets))
        try:
            for external_id, source_code, entry_point in targets:
                item_start = time.perf_counter()
                try:
                    rl_res = self._rl_service.generate(
                        source_code=source_code,
                        entry_point=entry_point,
                        max_steps=max_steps,
                        include_mutation=include_mutation,
                        dataset_name=canonical,
                        external_id=external_id,
                    )
                    status = (
                        "timeout"
                        if rl_res.timed_out
                        else ("success" if rl_res.valid else "error")
                    )
                    item_record = BatchRunItemResult(
                        external_id=external_id,
                        function_name=rl_res.function_name or entry_point,
                        status=status,
                        line_coverage=rl_res.line_coverage,
                        branch_coverage=rl_res.branch_coverage,
                        test_count=rl_res.total_tests,
                        passed_tests=rl_res.passed_tests,
                        failed_tests=rl_res.failed_tests,
                        compilation_rate=rl_res.compilation_rate,
                        mutation_score=rl_res.mutation_score,
                        execution_time_ms=rl_res.execution_time_ms,
                        error_message=rl_res.error,
                        generated_test_code=rl_res.generated_test_code,
                    )
                except Exception as exc:  # pragma: no cover - defensive isolation per item
                    elapsed = round((time.perf_counter() - item_start) * 1000.0, 4)
                    item_record = BatchRunItemResult(
                        external_id=external_id,
                        function_name=entry_point,
                        status="error",
                        execution_time_ms=elapsed,
                        error_message=f"{type(exc).__name__}: {exc}",
                    )
                self._repository.add_batch_run_item(job_id, item_record)

            self._repository.update_batch_run_status(job_id, "completed")
        except Exception as exc:  # pragma: no cover
            self._repository.update_batch_run_status(
                job_id,
                "failed",
                error_message=f"{type(exc).__name__}: {exc}",
            )

    def start_batch(
        self,
        dataset_name: str,
        split: str | None = None,
        limit: int | None = 5,
        include_mutation: bool = False,
        max_steps: int = 15,
    ) -> BatchRunSummary:
        """Start an asynchronous background batch evaluation job and return its initial summary."""
        canonical, role, resolved_split, targets = self._collect_targets(
            dataset_name=dataset_name,
            split=split,
            limit=limit,
        )
        reader = self._factory.get_reader(canonical)
        summary = reader.get_summary()

        job_id = self._repository.create_batch_run(
            dataset_name=canonical,
            dataset_role=role,
            file_path=summary.file_path,
            split=resolved_split,
            include_mutation=include_mutation,
            total_items=len(targets),
        )

        worker_thread = threading.Thread(
            target=self._execute_job,
            args=(job_id, canonical, targets, include_mutation, max_steps),
            daemon=True,
        )
        worker_thread.start()

        created = self._repository.get_batch_run(job_id, include_items=False)
        assert created is not None
        return created

    def run_batch_sync(
        self,
        dataset_name: str,
        split: str | None = None,
        limit: int | None = 5,
        include_mutation: bool = False,
        max_steps: int = 15,
    ) -> BatchRunSummary:
        """Synchronous batch runner for CLI benchmarking (run_benchmark.py)."""
        canonical, role, resolved_split, targets = self._collect_targets(
            dataset_name=dataset_name,
            split=split,
            limit=limit,
        )
        reader = self._factory.get_reader(canonical)
        summary = reader.get_summary()

        job_id = self._repository.create_batch_run(
            dataset_name=canonical,
            dataset_role=role,
            file_path=summary.file_path,
            split=resolved_split,
            include_mutation=include_mutation,
            total_items=len(targets),
        )
        self._execute_job(job_id, canonical, targets, include_mutation, max_steps)
        completed = self._repository.get_batch_run(job_id, include_items=True)
        assert completed is not None
        return completed

    def list_jobs(self, limit: int = 50) -> list[BatchRunSummary]:
        return self._repository.list_batch_runs(limit=limit)

    def get_job(self, job_id: int) -> BatchRunSummary | None:
        return self._repository.get_batch_run(job_id, include_items=True)

    def get_comparison(self) -> list[BatchRunSummary]:
        return self._repository.get_latest_completed_by_dataset()

    def export_job(self, job_id: int, fmt: str = "csv") -> tuple[str, str, str]:
        """Return (content_text, media_type, filename) for CSV or JSON export."""
        job = self._repository.get_batch_run(job_id, include_items=True)
        if job is None:
            raise KeyError(f"Batch job {job_id} not found.")

        fmt_low = fmt.strip().lower()
        if fmt_low == "json":
            payload = asdict(job)
            return (
                json.dumps(payload, indent=2, ensure_ascii=False),
                "application/json",
                f"batch_report_{job.dataset_name}_job_{job.job_id}.json",
            )

        if fmt_low == "csv":
            buf = io.StringIO()
            writer = csv.writer(buf)
            writer.writerow(
                [
                    "job_id",
                    "dataset_name",
                    "dataset_role",
                    "split",
                    "external_id",
                    "function_name",
                    "status",
                    "line_coverage",
                    "branch_coverage",
                    "test_count",
                    "passed_tests",
                    "failed_tests",
                    "compilation_rate",
                    "mutation_score",
                    "execution_time_ms",
                    "error_message",
                ]
            )
            for item in job.items:
                writer.writerow(
                    [
                        job.job_id,
                        job.dataset_name,
                        job.dataset_role,
                        job.split,
                        item.external_id,
                        item.function_name or "",
                        item.status,
                        item.line_coverage,
                        item.branch_coverage,
                        item.test_count,
                        item.passed_tests,
                        item.failed_tests,
                        item.compilation_rate,
                        "" if item.mutation_score is None else item.mutation_score,
                        item.execution_time_ms,
                        item.error_message or "",
                    ]
                )
            return (
                buf.getvalue(),
                "text/csv",
                f"batch_report_{job.dataset_name}_job_{job.job_id}.csv",
            )

        raise ValueError(f"Unsupported export format '{fmt}'. Use 'csv' or 'json'.")
