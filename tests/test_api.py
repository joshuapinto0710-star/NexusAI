import logging
from types import SimpleNamespace

from fastapi.testclient import TestClient

import api.main as api_main


def test_root_and_health():
    with TestClient(api_main.app) as client:
        assert client.get("/").status_code == 200
        health = client.get("/health")
        assert health.status_code == 200
        assert "search_provider" in health.json()


def test_research_validation():
    with TestClient(api_main.app) as client:
        response = client.post("/research", json={"query": "x"})
        assert response.status_code == 422


def test_research_endpoint(monkeypatch):
    def fake_run(query, research_id=None, max_iterations=None):
        return {
            "research_id": research_id,
            "query": query,
            "status": "completed",
            "sources": [],
            "analysis": None,
            "verification": None,
            "report": None,
            "research_iteration": 1,
            "trace": [],
            "error": None,
            "started_at": "2026-01-01T00:00:00Z",
        }

    monkeypatch.setattr(api_main, "run_research", fake_run)
    with TestClient(api_main.app) as client:
        response = client.post("/research", json={"query": "climate evidence"})
        assert response.status_code == 200
        research_id = response.json()["research_id"]
        retrieved = client.get(f"/research/{research_id}")
        assert retrieved.status_code == 200


def test_failed_research_is_stored_and_retrievable(monkeypatch):
    def fake_failed(query, research_id=None, max_iterations=None):
        return {
            "research_id": research_id,
            "query": query,
            "status": "failed",
            "sources": [],
            "analysis": None,
            "verification": None,
            "report": None,
            "research_iteration": 1,
            "trace": [],
            "error": "Bearer gsk_TEST_ONLY_NOT_A_REAL_CREDENTIAL_0123456789",
            "started_at": "2026-01-01T00:00:00Z",
        }

    monkeypatch.setattr(api_main, "run_research", fake_failed)
    with TestClient(api_main.app) as client:
        response = client.post("/research", json={"query": "climate evidence"})
        assert response.status_code == 502
        detail = response.json()["detail"]
        assert detail["status"] == "failed"
        assert "gsk_TEST_ONLY" not in detail["error"]
        retrieved = client.get(f"/research/{detail['research_id']}")
        assert retrieved.status_code == 200
        assert retrieved.json()["status"] == "failed"
        assert "gsk_TEST_ONLY" not in retrieved.json()["error"]


def test_persisted_result_survives_api_lifespan_restart(tmp_path, monkeypatch):
    database_file = tmp_path / "restart-test.sqlite3"
    monkeypatch.setattr(
        api_main,
        "settings",
        SimpleNamespace(database_file=database_file),
    )

    def fake_run(query, research_id=None, max_iterations=None):
        return {
            "research_id": research_id,
            "query": query,
            "status": "completed",
            "sources": [],
            "analysis": None,
            "verification": None,
            "report": None,
            "research_iteration": 1,
            "trace": [],
            "error": None,
            "started_at": "2026-01-01T00:00:00Z",
        }

    monkeypatch.setattr(api_main, "run_research", fake_run)
    with TestClient(api_main.app) as client:
        created = client.post("/research", json={"query": "persist this result"})
        assert created.status_code == 200
        research_id = created.json()["research_id"]

    with TestClient(api_main.app) as restarted_client:
        loaded = restarted_client.get(f"/research/{research_id}")
        assert loaded.status_code == 200
        assert loaded.json()["query"] == "persist this result"


def test_unhandled_provider_exception_is_safe_in_logs_and_response(
    caplog,
    monkeypatch,
):
    secret = "gsk_TEST_ONLY_NOT_A_REAL_CREDENTIAL_0123456789"

    def failing_run(*args, **kwargs):
        raise RuntimeError(f"Bearer {secret} query=private-search-term")

    monkeypatch.setattr(api_main, "run_research", failing_run)
    caplog.set_level(logging.ERROR)
    with TestClient(api_main.app) as client:
        response = client.post("/research", json={"query": "research question"})

    assert response.status_code == 500
    assert secret not in response.text
    assert "private-search-term" not in response.text
    assert secret not in caplog.text
    assert "private-search-term" not in caplog.text
    assert "category=unknown" in caplog.text
