from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.infrastructure.database import DatabaseManager
from backend.infrastructure.datasets.factory import DatasetReaderFactory
from backend.main import create_app


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    db_file = tmp_path / "test_app.db"
    DatabaseManager.reset_for_tests(db_file)
    app = create_app()
    with TestClient(app) as test_client:
        yield test_client


def test_datasets_endpoint_lists_all_four_real_datasets(client: TestClient) -> None:
    resp = client.get("/api/datasets")
    assert resp.status_code == 200
    data = resp.json()
    by_name = {d["name"]: d for d in data}

    assert set(by_name.keys()) == {
        "humaneval",
        "small_dataset",
        "testgenevallite",
        "testgeneval",
    }
    assert by_name["humaneval"]["file_exists"] is True
    assert by_name["humaneval"]["total_items"] == 164
    assert by_name["humaneval"]["role"] == "external_test"

    assert by_name["small_dataset"]["file_exists"] is True
    assert by_name["small_dataset"]["total_items"] == 67
    assert by_name["small_dataset"]["role"] == "external_test"

    assert by_name["testgenevallite"]["file_exists"] is True
    assert by_name["testgenevallite"]["total_items"] == 175
    assert by_name["testgenevallite"]["role"] == "reward_tuning"

    assert by_name["testgeneval"]["file_exists"] is True
    assert by_name["testgeneval"]["role"] == "rl_training"

    print("\n[DATASETS SUMMARY]", json.dumps(data, indent=2, ensure_ascii=False))


def test_factory_reads_all_four_datasets_unified_schema() -> None:
    factory = DatasetReaderFactory()
    for name in ("humaneval", "small_dataset", "testgenevallite", "testgeneval"):
        reader = factory.get_reader(name)
        items = reader.read_items(offset=0, limit=1)
        assert len(items) == 1
        item = items[0]
        assert item.dataset == name
        assert item.item_id
        assert item.source_code.strip()


def test_graph_and_metrics_with_real_humaneval_sample(client: TestClient) -> None:
    # Ensure datasets table is seeded
    client.get("/api/datasets")

    samples_resp = client.get("/api/datasets/humaneval/samples?offset=0&limit=1")
    assert samples_resp.status_code == 200
    sample = samples_resp.json()[0]
    assert sample["item_id"] == "HumanEval/0"
    assert sample["entry_point"] == "has_close_elements"

    # US-1: Graph
    graph_resp = client.post(
        "/api/analyze/graph",
        json={
            "source_code": sample["source_code"],
            "dataset_name": "humaneval",
            "external_id": sample["item_id"],
        },
    )
    assert graph_resp.status_code == 200
    graph_data = graph_resp.json()
    assert graph_data["valid"] is True
    assert graph_data["node_count"] == len(graph_data["nodes"])
    assert graph_data["edge_count"] == len(graph_data["edges"])
    node_ids = {n["id"] for n in graph_data["nodes"]}
    assert "has_close_elements" in node_ids
    assert "enumerate" in node_ids
    assert "abs" in node_ids

    # US-2: Metrics (14 Radon metrics)
    metrics_resp = client.post(
        "/api/analyze/metrics",
        json={
            "source_code": sample["source_code"],
            "dataset_name": "humaneval",
            "external_id": sample["item_id"],
        },
    )
    assert metrics_resp.status_code == 200
    m = metrics_resp.json()
    assert m["valid"] is True
    assert m["loc"] > 0
    assert m["lloc"] > 0
    assert m["sloc"] > 0
    assert m["halstead_volume"] > 0
    assert m["halstead_vocabulary"] > 0
    assert m["halstead_length"] > 0
    assert m["cyclomatic_complexity"] >= 1
    assert 0 <= m["maintainability_index"] <= 100

    print("\n[HUMANEVAL/0 GRAPH]", json.dumps(graph_data, indent=2, ensure_ascii=False))
    print("\n[HUMANEVAL/0 METRICS]", json.dumps(m, indent=2, ensure_ascii=False))


def test_graph_and_metrics_with_real_small_xlsx_sample(client: TestClient) -> None:
    client.get("/api/datasets")

    samples_resp = client.get("/api/datasets/small_dataset/samples?offset=0&limit=1")
    assert samples_resp.status_code == 200
    sample = samples_resp.json()[0]
    assert sample["item_id"] == "small_py_1"
    assert sample["entry_point"] == "permutation"

    # US-1: Graph (recursive function permutation calls itself + len + range + result.append)
    graph_resp = client.post(
        "/api/analyze/graph",
        json={
            "source_code": sample["source_code"],
            "dataset_name": "small_dataset",
            "external_id": sample["item_id"],
        },
    )
    assert graph_resp.status_code == 200
    graph_data = graph_resp.json()
    assert graph_data["valid"] is True
    node_ids = {n["id"] for n in graph_data["nodes"]}
    assert "permutation" in node_ids
    # Recursive edge permutation -> permutation
    assert any(
        e["source"] == "permutation" and e["target"] == "permutation" and e["edge_type"] == "calls"
        for e in graph_data["edges"]
    )

    # US-2: Metrics
    metrics_resp = client.post(
        "/api/analyze/metrics",
        json={
            "source_code": sample["source_code"],
            "dataset_name": "small_dataset",
            "external_id": sample["item_id"],
        },
    )
    assert metrics_resp.status_code == 200
    m = metrics_resp.json()
    assert m["valid"] is True
    assert m["loc"] > 0
    assert m["lloc"] > 0
    assert m["sloc"] > 0
    assert m["halstead_volume"] > 0
    assert m["cyclomatic_complexity"] >= 1
    assert 0 <= m["maintainability_index"] <= 100

    # Verify SQLite 3NF persistence
    with DatabaseManager().get_connection() as conn:
        runs = conn.execute("SELECT COUNT(*) AS c FROM analysis_runs").fetchone()["c"]
        graphs = conn.execute("SELECT COUNT(*) AS c FROM graph_results").fetchone()["c"]
        metrics = conn.execute("SELECT COUNT(*) AS c FROM metric_results").fetchone()["c"]
        assert runs == 2
        assert graphs == 1
        assert metrics == 1

    print("\n[SMALL_XLSX/1 (permutation) GRAPH]", json.dumps(graph_data, indent=2, ensure_ascii=False))
    print("\n[SMALL_XLSX/1 (permutation) METRICS]", json.dumps(m, indent=2, ensure_ascii=False))


def test_broken_code_does_not_crash_endpoints(client: TestClient) -> None:
    broken_code = "def broken_func(x:\n    return x +"

    graph_resp = client.post("/api/analyze/graph", json={"source_code": broken_code})
    assert graph_resp.status_code == 200
    g = graph_resp.json()
    assert g["valid"] is False
    assert g["error"] and "SyntaxError" in g["error"]

    metrics_resp = client.post("/api/analyze/metrics", json={"source_code": broken_code})
    assert metrics_resp.status_code == 200
    m = metrics_resp.json()
    assert m["valid"] is False
    assert m["error"] and "SyntaxError" in m["error"]
