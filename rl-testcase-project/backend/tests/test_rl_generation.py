from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.infrastructure.database import DatabaseManager
from backend.main import create_app


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    db_file = tmp_path / "test_rl.db"
    DatabaseManager.reset_for_tests(db_file)
    app = create_app()
    with TestClient(app) as test_client:
        yield test_client


def test_rl_model_info_shows_trained_model_and_no_leakage(client: TestClient) -> None:
    resp = client.get("/api/rl/model-info")
    assert resp.status_code == 200
    info = resp.json()
    assert info["model_exists"] is True
    assert info["model_size_kb"] > 0
    report = info["training_report"]
    assert report is not None
    policy = report["data_leakage_policy"]
    assert policy["reward_tuning_dataset"] == "testgenevallite"
    assert policy["training_dataset"] == "testgeneval"
    assert "humaneval" in policy["excluded_external_test_datasets"]
    print("\n[RL MODEL INFO]", json.dumps(info, indent=2, ensure_ascii=False))


def test_rl_generate_on_unseen_humaneval_0(client: TestClient) -> None:
    client.get("/api/datasets")
    sample = client.get("/api/datasets/humaneval/samples?offset=0&limit=1").json()[0]
    assert sample["item_id"] == "HumanEval/0"

    resp = client.post(
        "/api/rl/generate",
        json={
            "source_code": sample["source_code"],
            "entry_point": sample["entry_point"],
            "max_steps": 20,
            "include_mutation": False,
            "dataset_name": "humaneval",
            "external_id": sample["item_id"],
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["valid"] is True
    assert data["function_name"] == "has_close_elements"
    assert "def test_rl_" in data["generated_test_code"]
    assert data["compilation_rate"] == 100.0
    assert data["total_tests"] >= 1
    assert data["passed_tests"] >= 1
    assert data["line_coverage"] > 0
    assert len(data["step_history"]) > 0
    assert data["execution_time_ms"] > 0

    with DatabaseManager().get_connection() as conn:
        cnt = conn.execute("SELECT COUNT(*) AS c FROM rl_generation_runs").fetchone()["c"]
        assert cnt == 1

    print("\n[RL GENERATED FOR HUMANEVAL/0]\n" + data["generated_test_code"])
    print(
        f"[HUMANEVAL/0 RL METRICS] line_cov={data['line_coverage']}% "
        f"branch_cov={data['branch_coverage']}% tests={data['passed_tests']}/{data['total_tests']} "
        f"comp={data['compilation_rate']}% time={data['execution_time_ms']}ms"
    )


def test_rl_generate_on_unseen_small_xlsx_sample(client: TestClient) -> None:
    client.get("/api/datasets")
    # Row 2 in 67_Phython_Code_Small_DataSet.xlsx: odd_even(number: int) -> str
    sample = client.get("/api/datasets/small_dataset/samples?offset=1&limit=1").json()[0]
    assert sample["item_id"] == "small_py_2"
    assert sample["entry_point"] == "odd_even"

    resp = client.post(
        "/api/rl/generate",
        json={
            "source_code": sample["source_code"],
            "entry_point": sample["entry_point"],
            "max_steps": 15,
            "include_mutation": True,
            "dataset_name": "small_dataset",
            "external_id": sample["item_id"],
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["valid"] is True
    assert data["function_name"] == "odd_even"
    assert "def test_rl_" in data["generated_test_code"]
    assert data["compilation_rate"] == 100.0
    assert data["total_tests"] >= 1
    assert data["passed_tests"] >= 1
    assert data["line_coverage"] > 0
    assert data["mutation_score"] is not None

    print("\n[RL GENERATED FOR SMALL_XLSX/2 (odd_even)]\n" + data["generated_test_code"])
    print(
        f"[SMALL_XLSX/2 RL METRICS] line_cov={data['line_coverage']}% "
        f"branch_cov={data['branch_coverage']}% tests={data['passed_tests']}/{data['total_tests']} "
        f"comp={data['compilation_rate']}% mut={data['mutation_score']}% time={data['execution_time_ms']}ms"
    )


def test_rl_generate_broken_code_does_not_crash(client: TestClient) -> None:
    broken_code = "def broken_fn(a:\n    return a +"
    resp = client.post(
        "/api/rl/generate",
        json={"source_code": broken_code, "max_steps": 10},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["valid"] is False
    assert data["error"] and "SyntaxError" in data["error"]
