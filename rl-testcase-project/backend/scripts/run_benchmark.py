"""CLI benchmark runner populating SQLite with real batch reports across all 4 datasets."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.application.batch_evaluation_service import BatchEvaluationService
from backend.infrastructure.database import DatabaseManager
from backend.infrastructure.datasets.factory import DatasetReaderFactory
from backend.infrastructure.repositories import SQLiteAnalysisRepository


ALL_DATASETS = ["testgenevallite", "testgeneval", "humaneval", "small_dataset"]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run real RL batch evaluation across all 4 datasets and store reports in SQLite."
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=ALL_DATASETS,
        help="Dataset names to benchmark (default: all 4).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Max samples per dataset (use 0 for all).",
    )
    parser.add_argument(
        "--include-mutation",
        action="store_true",
        help="Also compute real AST mutation score for each sample.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=15,
        help="PPO episode step budget per sample.",
    )
    args = parser.parse_args()

    limit_val = None if args.limit == 0 else args.limit
    db = DatabaseManager()
    db.initialize()
    repo = SQLiteAnalysisRepository(db)
    service = BatchEvaluationService(factory=DatasetReaderFactory(), repository=repo)

    print(
        f"Running benchmark on {args.datasets} (limit={limit_val}, "
        f"include_mutation={args.include_mutation}, max_steps={args.max_steps})...\n",
        flush=True,
    )

    for ds_name in args.datasets:
        print(f"--- Benchmarking dataset: {ds_name} ---", flush=True)
        summary = service.run_batch_sync(
            dataset_name=ds_name,
            limit=limit_val,
            include_mutation=args.include_mutation,
            max_steps=args.max_steps,
        )
        print(
            f"  job_id={summary.job_id} role={summary.dataset_role} status={summary.status} "
            f"items={summary.success_count}/{summary.total_items} "
            f"avg_line_cov={summary.avg_line_coverage}% "
            f"avg_branch_cov={summary.avg_branch_coverage}% "
            f"avg_tests={summary.avg_test_count} "
            f"avg_comp={summary.avg_compilation_rate}% "
            f"avg_mut={summary.avg_mutation_score} "
            f"total_time={summary.total_execution_time_ms:.1f}ms\n",
            flush=True,
        )


if __name__ == "__main__":
    main()
