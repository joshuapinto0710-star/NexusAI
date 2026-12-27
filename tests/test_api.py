import logging
from types import SimpleNamespace

from fastapi.testclient import TestClient

import api.main as api_main
from graph.state import AnalysisOutput, Claim, ReportOutput, VerificationOutput


def test_root_and_health():
    with TestClient(api_main.app) as client:
        assert client.get("/").status_code == 200
        health = client.get("/health")
        assert health.status_code == 200
        assert "search_provider" in health.json()
        assert health.json()["llm_provider"] == "gemini"
        assert "groq_configured" not in health.json()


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


def test_api_derives_compatible_status_for_historical_verification_results():
    base = {
        "research_id": "historical-id",
        "query": "fixture query",
        "status": "completed",
        "sources": [],
        "analysis": None,
        "report": None,
        "research_iteration": 1,
        "trace": [],
        "error": None,
    }
    partial = api_main._response(
        {
            **base,
            "verification": VerificationOutput(
                execution_status="not_adjudicated",
                claims=[
                    Claim(
                        claim="Claim not assessed.",
                        status="insufficient_evidence",
                        adjudication_status="not_adjudicated",
                    )
                ],
            ),
        }
    )
    unresolved = api_main._response(
        {
            **base,
            "verification": VerificationOutput(
                execution_status="completed",
                claims=[
                    Claim(
                        claim="Claim remains unresolved.",
                        status="insufficient_evidence",
                    )
                ],
            ),
        }
    )

    assert partial.status == "partially_completed"
    assert unresolved.status == "completed_with_unresolved_claims"


def test_unicode_analysis_and_report_survive_api_serialization(tmp_path, monkeypatch):
    text = "Retrieval\u2011augmented and keyword\u2011based search; caf\u00e9 — 0 ·"
    monkeypatch.setattr(
        api_main,
        "settings",
        SimpleNamespace(database_file=tmp_path / "unicode.sqlite3"),
    )

    def fake_run(query, research_id=None, max_iterations=None):
        return {
            "research_id": research_id,
            "query": query,
            "status": "completed",
            "sources": [],
            "analysis": AnalysisOutput(executive_summary=text),
            "verification": None,
            "report": ReportOutput(
                title="Unicode fixture",
                executive_summary=text,
                markdown=f"# Unicode fixture\n\n{text}",
            ),
            "research_iteration": 1,
            "trace": [],
            "error": None,
            "started_at": "2026-01-01T00:00:00Z",
        }

    monkeypatch.setattr(api_main, "run_research", fake_run)
    with TestClient(api_main.app) as client:
        response = client.post("/research", json={"query": "unicode fixture"})
        assert response.status_code == 200
        research_id = response.json()["research_id"]
        loaded = client.get(f"/research/{research_id}")

    assert loaded.status_code == 200
    payload = loaded.json()
    assert payload["analysis"]["executive_summary"] == text
    assert payload["report"]["executive_summary"] == text
    assert text in payload["report"]["markdown"]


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


def test_partially_completed_result_status_is_persisted_and_retrieved(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        api_main,
        "settings",
        SimpleNamespace(database_file=tmp_path / "partial.sqlite3"),
    )

    def fake_run(query, research_id=None, max_iterations=None):
        return {
            "research_id": research_id,
            "query": query,
            "status": "completed",
            "sources": [],
            "analysis": AnalysisOutput(executive_summary="Fixture analysis."),
            "verification": VerificationOutput(
                claims=[
                    Claim(
                        claim="Unadjudicated claim.",
                        status="insufficient_evidence",
                        adjudication_status="not_adjudicated",
                    )
                ],
                execution_status="not_adjudicated",
                failure_category="http_5xx",
            ),
            "report": ReportOutput(
                title=query,
                executive_summary="Partial completion fixture.",
                markdown="# Partial completion",
            ),
            "research_iteration": 1,
            "trace": [],
            "error": None,
            "started_at": "2026-01-01T00:00:00Z",
        }

    monkeypatch.setattr(api_main, "run_research", fake_run)
    with TestClient(api_main.app) as client:
        created = client.post("/research", json={"query": "partial fixture"})
        assert created.status_code == 200
        body = created.json()
        research_id = body["research_id"]
        assert body["status"] == "partially_completed"
        assert body["verification"]["execution_status"] == "not_adjudicated"
        assert body["verification"]["failure_category"] == "http_5xx"

    with TestClient(api_main.app) as client:
        loaded = client.get(f"/research/{research_id}")
        assert loaded.status_code == 200
        payload = loaded.json()
        assert payload["status"] == "partially_completed"
        assert payload["verification"]["execution_status"] == "not_adjudicated"
        assert payload["verification"]["failure_category"] == "http_5xx"
