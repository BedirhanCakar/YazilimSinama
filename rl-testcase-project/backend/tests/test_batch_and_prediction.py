from __future__ import annotations

import csv
import io
import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.infrastructure.database import DatabaseManager
from backend.main import create_app


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    db_file = tmp_path / "test_batch.db"
    DatabaseManager.reset_for_tests(db_file)
    app = create_app()
    with TestClient(app) as test_client:
        yield test_client


def _wait_for_job(client: TestClient, job_id: int, timeout_s: float = 90.0) -> dict:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        resp = client.get(f"/api/batch/jobs/{job_id}")
        assert resp.status_code == 200
        data = resp.json()
        if data["status"] in ("completed", "failed"):
            return data
        time.sleep(0.25)
    raise TimeoutError(f"Batch job {job_id} did not finish within {timeout_s}s.")


def test_batch_all_four_datasets_comparison_and_csv_json_export(client: TestClient) -> None:
    datasets = ["testgenevallite", "testgeneval", "humaneval", "small_dataset"]
    completed_jobs: dict[str, dict] = {}

    for ds in datasets:
        start_resp = client.post(
            "/api/batch/start",
            json={
                "dataset_name": ds,
                "limit": 2,
                "include_mutation": False,
                "max_steps": 10,
            },
        )
        assert start_resp.status_code == 200
        job = start_resp.json()
        assert job["job_id"] > 0
        final_job = _wait_for_job(client, job["job_id"])
        assert final_job["status"] == "completed"
        assert final_job["processed_items"] == final_job["total_items"]
        assert final_job["total_items"] == 2
        assert final_job["progress_percent"] == 100.0
        assert len(final_job["items"]) == 2
        completed_jobs[ds] = final_job

    # Verify /api/batch/jobs lists all 4 runs
    jobs_resp = client.get("/api/batch/jobs")
    assert jobs_resp.status_code == 200
    assert len(jobs_resp.json()) == 4

    # Verify /api/batch/comparison returns all 4 datasets side by side with proper roles
    comp_resp = client.get("/api/batch/comparison")
    assert comp_resp.status_code == 200
    comp_data = comp_resp.json()
    by_ds = {row["dataset_name"]: row for row in comp_data}
    assert set(by_ds.keys()) == set(datasets)
    assert by_ds["testgenevallite"]["dataset_role"] == "reward_tuning"
    assert by_ds["testgeneval"]["dataset_role"] == "main_experiment"
    assert by_ds["humaneval"]["dataset_role"] == "external_test"
    assert by_ds["small_dataset"]["dataset_role"] == "external_test"

    # Verify CSV export
    he_job_id = completed_jobs["humaneval"]["job_id"]
    csv_resp = client.get(f"/api/batch/jobs/{he_job_id}/export?format=csv")
    assert csv_resp.status_code == 200
    assert "text/csv" in csv_resp.headers["content-type"]
    rows = list(csv.DictReader(io.StringIO(csv_resp.text)))
    assert len(rows) == 2
    assert rows[0]["dataset_name"] == "humaneval"
    assert rows[0]["dataset_role"] == "external_test"
    assert float(rows[0]["execution_time_ms"]) > 0

    # Verify JSON export
    json_resp = client.get(f"/api/batch/jobs/{he_job_id}/export?format=json")
    assert json_resp.status_code == 200
    exported_json = json_resp.json()
    assert exported_json["job_id"] == he_job_id
    assert len(exported_json["items"]) == 2

    # Verify SQLite persistence
    with DatabaseManager().get_connection() as conn:
        run_cnt = conn.execute("SELECT COUNT(*) AS c FROM batch_runs").fetchone()["c"]
        item_cnt = conn.execute("SELECT COUNT(*) AS c FROM batch_run_items").fetchone()["c"]
        assert run_cnt == 4
        assert item_cnt == 8

    print(
        "\n[4-DATASET COMPARISON]",
        json.dumps(
            [
                {
                    "dataset": r["dataset_name"],
                    "role": r["dataset_role"],
                    "success": f"{r['success_count']}/{r['total_items']}",
                    "avg_line_cov": r["avg_line_coverage"],
                    "avg_branch_cov": r["avg_branch_coverage"],
                    "avg_tests": r["avg_test_count"],
                    "avg_comp": r["avg_compilation_rate"],
                    "avg_time_ms": r["avg_execution_time_ms"],
                }
                for r in comp_data
            ],
            indent=2,
            ensure_ascii=False,
        ),
    )


def test_predict_endpoint_on_humaneval_small_xlsx_and_broken_code(client: TestClient) -> None:
    he_sample = client.get("/api/datasets/humaneval/samples?offset=0&limit=1").json()[0]
    small_sample = client.get("/api/datasets/small_dataset/samples?offset=4&limit=1").json()[0]

    for label, code in [
        ("HumanEval/0", he_sample["source_code"]),
        (small_sample["item_id"], small_sample["source_code"]),
    ]:
        resp = client.post("/api/analyze/predict", json={"source_code": code})
        assert resp.status_code == 200
        pred = resp.json()
        assert pred["valid"] is True
        assert pred["estimated_optimum_test_count"] >= 1
        assert pred["estimated_defect_count"] >= 0.0
        assert pred["halstead_defect_estimate"] >= 0.0
        assert pred["risk_level"] in ("Low", "Medium", "High")
        assert pred["factors"]["loc"] > 0
        assert pred["factors"]["cyclomatic_complexity"] >= 1
        print(f"\n[PREDICT {label}]", json.dumps(pred, indent=2, ensure_ascii=False))

    # Broken syntax must not crash
    bad_resp = client.post(
        "/api/analyze/predict",
        json={"source_code": "def broken(a:\n    return a +"},
    )
    assert bad_resp.status_code == 200
    bad = bad_resp.json()
    assert bad["valid"] is False
    assert bad["error"] and "SyntaxError" in bad["error"]
