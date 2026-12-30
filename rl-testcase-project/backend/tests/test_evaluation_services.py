from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.application.mutation_service import compute_compilation_rate
from backend.infrastructure.database import DatabaseManager
from backend.main import create_app


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    db_file = tmp_path / "test_eval.db"
    DatabaseManager.reset_for_tests(db_file)
    app = create_app()
    with TestClient(app) as test_client:
        yield test_client


def test_humaneval_0_full_evaluation_real_coverage_and_mutation(client: TestClient) -> None:
    # Seed datasets table and fetch real HumanEval/0 sample
    client.get("/api/datasets")
    sample_resp = client.get("/api/datasets/humaneval/samples?offset=0&limit=1")
    assert sample_resp.status_code == 200
    sample = sample_resp.json()[0]
    assert sample["item_id"] == "HumanEval/0"
    assert sample["entry_point"] == "has_close_elements"
    assert sample["reference_test"]

    resp = client.post(
        "/api/evaluate/full",
        json={
            "source_code": sample["source_code"],
            "test_code": sample["reference_test"],
            "entry_point": sample["entry_point"],
            "dataset_name": "humaneval",
            "external_id": sample["item_id"],
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["valid"] is True
    assert data["total_execution_time_ms"] > 0

    cov = data["coverage"]
    assert cov["valid"] is True
    assert cov["timed_out"] is False
    assert cov["total_lines"] > 0
    assert cov["covered_lines"] > 0
    assert cov["line_coverage"] == 100.0
    assert cov["branch_coverage"] > 0
    assert len(cov["covered_line_numbers"]) == cov["covered_lines"]
    assert cov["total_tests"] == 1
    assert cov["passed_tests"] == 1
    assert cov["failed_tests"] == 0
    assert cov["execution_time_ms"] > 0
    assert any(fn["name"] == "has_close_elements" for fn in cov["function_tree"])

    mut = data["mutation"]
    assert mut["valid"] is True
    assert mut["timed_out"] is False
    assert mut["compilation_rate"] == 100.0
    assert mut["compiled_tests"] == 1
    assert mut["total_test_functions"] == 1
    assert mut["total_mutants"] > 0
    assert mut["killed_mutants"] > 0
    assert mut["mutation_score"] > 0
    assert mut["execution_time_ms"] > 0
    assert len(mut["mutants"]) == mut["total_mutants"]

    # Verify SQLite 3NF persistence
    with DatabaseManager().get_connection() as conn:
        cov_rows = conn.execute("SELECT COUNT(*) AS c FROM coverage_results").fetchone()["c"]
        mut_rows = conn.execute("SELECT COUNT(*) AS c FROM mutation_results").fetchone()["c"]
        assert cov_rows == 1
        assert mut_rows == 1

    print("\n[HUMANEVAL/0 COVERAGE]", json.dumps(cov, indent=2, ensure_ascii=False))
    print("\n[HUMANEVAL/0 MUTATION]", json.dumps(mut, indent=2, ensure_ascii=False))


def test_partial_compilation_rate_calculation() -> None:
    mixed_tests = """
def test_ok_1():
    assert 1 + 1 == 2

def test_broken(
    assert True

def test_ok_2():
    assert 2 * 2 == 4
"""
    res = compute_compilation_rate(mixed_tests)
    assert res.valid is True
    assert res.total_tests == 3
    assert res.compiled_tests == 2
    assert res.failed_tests == 1
    assert res.compilation_rate == 66.67


def test_infinite_loop_triggers_timeout_without_crashing(client: TestClient) -> None:
    infinite_code = """
def spin_forever():
    while True:
        pass
"""
    test_code = """
def test_spin():
    spin_forever()
"""
    cov_resp = client.post(
        "/api/evaluate/coverage",
        json={"source_code": infinite_code, "test_code": test_code},
    )
    assert cov_resp.status_code == 200
    cov = cov_resp.json()
    assert cov["valid"] is False
    assert cov["timed_out"] is True
    assert cov["error"] and "timed out" in cov["error"].lower()

    mut_resp = client.post(
        "/api/evaluate/mutation",
        json={"source_code": infinite_code, "test_code": test_code},
    )
    assert mut_resp.status_code == 200
    mut = mut_resp.json()
    assert mut["valid"] is False
    assert mut["timed_out"] is True
    assert mut["error"] and "timed out" in mut["error"].lower()


def test_broken_syntax_returns_clean_error_without_crashing(client: TestClient) -> None:
    broken_source = "def bad_fn(x:\n    return x +"
    valid_test = "def test_x():\n    assert True\n"

    cov_resp = client.post(
        "/api/evaluate/coverage",
        json={"source_code": broken_source, "test_code": valid_test},
    )
    assert cov_resp.status_code == 200
    assert cov_resp.json()["valid"] is False
    assert "SyntaxError" in (cov_resp.json()["error"] or "")

    mut_resp = client.post(
        "/api/evaluate/mutation",
        json={"source_code": broken_source, "test_code": valid_test},
    )
    assert mut_resp.status_code == 200
    assert mut_resp.json()["valid"] is False
    assert "SyntaxError" in (mut_resp.json()["error"] or "")
