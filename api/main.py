import json
import sqlite3
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware

from api.schemas import ResearchRequest, ResearchResponse
from graph.workflow import run_research
from src.config import get_settings
from src.logging_config import configure_logging
from src.provider_telemetry import exception_category, latest_provider_operation_id

logger = configure_logging()
settings = get_settings()
_PUBLIC_FAILURE_MESSAGE = "Research workflow failed. Consult server-side telemetry."


def _connect() -> sqlite3.Connection:
    settings.database_file.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(settings.database_file, check_same_thread=False)
    connection.row_factory = sqlite3.Row
    return connection


def _initialize_database() -> None:
    with _connect() as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS research_results (
                research_id TEXT PRIMARY KEY,
                query TEXT NOT NULL,
                status TEXT NOT NULL,
                result_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )


@asynccontextmanager
async def lifespan(app: FastAPI):
    _initialize_database()
    yield


app = FastAPI(
    title="NexusAI Research Assistant",
    version="1.0.0",
    description="Multi-agent evidence-backed research API",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8501", "http://127.0.0.1:8501"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


def _store_result(research_id: str, query: str, result: dict[str, Any]) -> None:
    with _connect() as connection:
        connection.execute(
            """
            INSERT OR REPLACE INTO research_results
            (research_id, query, status, result_json, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                research_id,
                query,
                result.get("status", "failed"),
                json.dumps(
                    result,
                    default=lambda value: (
                        value.model_dump()
                        if hasattr(value, "model_dump")
                        else str(value)
                    ),
                ),
                result.get("started_at") or "",
            ),
        )


def _load_result(research_id: str) -> dict[str, Any] | None:
    with _connect() as connection:
        row = connection.execute(
            "SELECT result_json FROM research_results WHERE research_id = ?",
            (research_id,),
        ).fetchone()
    return json.loads(row["result_json"]) if row else None


def _response(result: dict[str, Any]) -> ResearchResponse:
    status = result.get("status", "failed")
    verification = result.get("verification")
    if hasattr(verification, "model_dump"):
        verification = verification.model_dump(mode="json")
    if status == "completed" and isinstance(verification, dict):
        if verification.get("execution_status") == "not_adjudicated":
            status = "partially_completed"
        elif any(
            isinstance(claim, dict)
            and claim.get("status") in {"unsupported", "insufficient_evidence"}
            for claim in verification.get("claims", [])
        ):
            status = "completed_with_unresolved_claims"
    return ResearchResponse(
        research_id=result["research_id"],
        status=status,
        query=result["query"],
        sources=result.get("sources", []),
        analysis=result.get("analysis"),
        verification=result.get("verification"),
        report=result.get("report"),
        research_iteration=result.get("research_iteration", 0),
        trace=result.get("trace", []),
        error=_PUBLIC_FAILURE_MESSAGE if result.get("error") else None,
    )


@app.get("/")
async def root() -> dict[str, str]:
    return {"name": "NexusAI", "status": "running", "docs": "/docs"}


@app.get("/health")
async def health() -> dict[str, object]:
    return {
        "status": "healthy",
        "llm_provider": "gemini",
        "gemini_configured": bool(settings.gemini_api_key),
        "llm_configured": settings.llm_configured,
        "search_provider": settings.search_provider,
    }


@app.post("/research", response_model=ResearchResponse, status_code=200)
async def create_research(request: ResearchRequest) -> ResearchResponse:
    from uuid import uuid4

    research_id = str(uuid4())
    try:
        result = await run_in_threadpool(
            run_research,
            request.query,
            research_id,
            request.max_iterations,
        )
    except Exception as exc:  # noqa: BLE001 - API boundary returns a safe failure
        logger.error(
            "Unhandled research workflow error category=%s operation_id=%s",
            exception_category(exc),
            latest_provider_operation_id(include_last=True) or "unavailable",
        )
        raise HTTPException(
            status_code=500, detail="Research execution failed."
        ) from None
    result = dict(result)
    if result.get("error"):
        result["error"] = _PUBLIC_FAILURE_MESSAGE
    _store_result(research_id, request.query, result)
    if result.get("status") == "failed":
        raise HTTPException(
            status_code=502,
            detail={
                "research_id": research_id,
                "status": "failed",
                "error": _PUBLIC_FAILURE_MESSAGE,
            },
        )
    return _response(result)


@app.get("/research/{research_id}", response_model=ResearchResponse)
async def get_research(research_id: str) -> ResearchResponse:
    result = await run_in_threadpool(_load_result, research_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Research result not found.")
    return _response(result)
