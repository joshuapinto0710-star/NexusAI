from datetime import UTC, datetime
from uuid import uuid4

from langgraph.graph import END, START, StateGraph

from agents.analysis_agent import analyze
from agents.report_agent import generate_report
from agents.research_agent import research_search
from agents.supervisor import supervise
from agents.verification_agent import verify
from graph.state import ResearchState
from src.config import get_settings
from src.logging_config import configure_logging
from src.provider_telemetry import (
    ProviderName,
    ProviderOperationName,
    ProviderStage,
    exception_category,
    latest_provider_operation_id,
    provider_telemetry_scope,
)
from tools.retrieval import (
    canonicalize_url,
    merge_sources,
    normalize_query,
    rank_sources,
)
from tools.retrieval_diagnostics import set_final_workflow_ranks

logger = configure_logging()

_PUBLIC_FAILURE_TEMPLATE = (
    "{stage} stage failed ({category}; operation_id={operation_id})."
)


def _trace(state: ResearchState, agent: str, event: str) -> list[dict[str, str]]:
    return [
        {
            "timestamp": datetime.now(UTC).isoformat(),
            "agent": agent,
            "event": event,
        }
    ]


def _failure_details(
    stage: ProviderStage,
    exc: Exception,
    *,
    provider: ProviderName | None = None,
    operation: ProviderOperationName | None = None,
    category_override: str | None = None,
) -> str:
    operation_id = "not_applicable"
    if operation is not None:
        operation_id = (
            latest_provider_operation_id(
                provider=provider,
                operation=operation,
                stage=stage,
            )
            or "unavailable"
        )
    category = category_override or exception_category(exc)
    logger.error(
        "%s stage failed category=%s operation_id=%s",
        stage,
        category,
        operation_id,
    )
    return _PUBLIC_FAILURE_TEMPLATE.format(
        stage=stage,
        category=category,
        operation_id=operation_id,
    )


def supervisor_node(state: ResearchState) -> dict:
    try:
        queries, rationale = supervise(state["query"])
        return {
            "status": "researching",
            "search_queries": queries,
            "trace": _trace(state, "supervisor", rationale),
        }
    except Exception as exc:  # noqa: BLE001 - preserve agent failures in graph state
        return {
            "status": "failed",
            "error": _failure_details(
                "supervisor",
                exc,
                operation="structured_llm_invocation",
            ),
            "trace": _trace(state, "supervisor", "failed"),
        }


def route_stage(state: ResearchState) -> str:
    if state.get("status") == "failed":
        return "failure"
    return "continue"


def route_research(state: ResearchState) -> str:
    if state.get("status") == "failed":
        return "failure"
    if (
        state.get("research_iteration", 0) > 1
        and state.get("last_iteration_added_sources", 0) == 0
        and state.get("analysis") is not None
        and state.get("verification") is not None
    ):
        return "report"
    return "analysis"


def research_node(state: ResearchState) -> dict:
    try:
        iteration = state.get("research_iteration", 0) + 1
        verification = state.get("verification")
        if iteration == 1:
            candidates = [
                state["query"],
                *state.get("search_queries", []),
            ]
        elif verification is not None:
            candidates = list(verification.additional_queries)
        else:
            candidates = [state["query"]]

        executed_keys = set(state.get("executed_query_keys", []))
        executed_queries = list(state.get("executed_queries", []))
        pending_queries: list[str] = []
        new_keys: list[str] = []
        for candidate in candidates:
            readable = " ".join(candidate.split())
            key = normalize_query(readable)
            if not readable or not key or key in executed_keys:
                continue
            executed_keys.add(key)
            new_keys.append(key)
            executed_queries.append(readable)
            pending_queries.append(readable)

        if not pending_queries:
            return {
                "executed_queries": executed_queries,
                "executed_query_keys": list(executed_keys),
                "sources": merge_sources(state.get("sources", [])),
                "retrieval_diagnostics": state.get("retrieval_diagnostics", []),
                "last_iteration_added_sources": 0,
                "research_iteration": iteration,
                "stop_reason": "No unexecuted research queries remained.",
                "status": "analyzing",
                "trace": _trace(
                    state,
                    "research",
                    "No unexecuted research queries remained",
                ),
            }

        retrieval_diagnostics = list(state.get("retrieval_diagnostics", []))
        diagnostics_summary = dict(state.get("retrieval_diagnostics_summary", {}))
        retrieved = research_search(
            state["query"],
            pending_queries,
            execute_original_query=False,
            retrieval_diagnostics=retrieval_diagnostics,
            diagnostics_summary=diagnostics_summary,
            iteration=iteration,
        )
        merged_before = merge_sources(state.get("sources", []))
        before_keys = {canonicalize_url(source.url) for source in merged_before}
        combined = merge_sources([*merged_before, *retrieved])
        new_sources = sum(
            canonicalize_url(source.url) not in before_keys for source in combined
        )
        sources = rank_sources(combined, state["query"])
        stop_reason = None
        if (
            iteration > 1
            and new_sources == 0
            and state.get("analysis") is not None
            and state.get("verification") is not None
        ):
            stop_reason = (
                "Follow-up search returned no new sources; retained the previous "
                "analysis and verification."
            )
        try:
            set_final_workflow_ranks(retrieval_diagnostics, sources)
        except Exception:  # noqa: BLE001 - diagnostic failure must not change result
            retrieval_diagnostics = []
        return {
            "sources": sources,
            "retrieval_diagnostics": retrieval_diagnostics,
            "retrieval_diagnostics_summary": diagnostics_summary,
            "executed_queries": executed_queries,
            "executed_query_keys": list(executed_keys),
            "last_iteration_added_sources": new_sources,
            "research_iteration": iteration,
            "stop_reason": stop_reason,
            "status": "analyzing",
            "trace": _trace(
                state,
                "research",
                f"Retrieved {new_sources} new sources",
            ),
        }
    except Exception as exc:  # noqa: BLE001 - preserve research failures in graph state
        return {
            "status": "failed",
            "error": _failure_details(
                "research",
                exc,
                operation="web_search",
            ),
            "sources": [],
            "trace": _trace(state, "research", "search failed"),
        }


def analysis_node(state: ResearchState) -> dict:
    try:
        analysis = analyze(state["query"], state.get("sources", []))
        return {
            "analysis": analysis,
            "status": "verifying",
            "trace": _trace(state, "analysis", "Analysis completed"),
        }
    except Exception as exc:  # noqa: BLE001 - preserve agent failures in graph state
        return {
            "status": "failed",
            "error": _failure_details(
                "analysis",
                exc,
                operation="structured_llm_invocation",
            ),
            "trace": _trace(state, "analysis", "failed"),
        }


def verification_node(state: ResearchState) -> dict:
    try:
        verification = verify(
            state["query"],
            state.get("analysis"),
            state.get("sources", []),
        )
        stop_reason = None
        iteration = state.get("research_iteration", 0)
        maximum = max(
            1,
            min(
                5,
                state.get(
                    "max_research_iterations",
                    get_settings().max_research_iterations,
                ),
            ),
        )
        executed_keys = set(state.get("executed_query_keys", []))
        useful_queries = [
            query
            for query in verification.additional_queries
            if normalize_query(query) and normalize_query(query) not in executed_keys
        ]
        diagnostics = verification.follow_up_query_diagnostics.model_copy(
            update={
                "rejected_already_executed": sum(
                    bool(normalize_query(query))
                    and normalize_query(query) in executed_keys
                    for query in verification.additional_queries
                ),
                "iteration_limit_prevented_research": bool(
                    iteration >= maximum
                    and verification.needs_additional_research
                    and useful_queries
                ),
            }
        )
        if diagnostics != verification.follow_up_query_diagnostics:
            verification = verification.model_copy(
                update={"follow_up_query_diagnostics": diagnostics}
            )
        if verification.execution_status == "not_adjudicated":
            stop_reason = (
                "Verification was not adjudicated; follow-up research was not evaluated"
            )
        elif iteration >= maximum:
            stop_reason = "Maximum research iteration limit reached"
        elif not verification.needs_additional_research:
            stop_reason = "Verification requires no additional research"
        elif not useful_queries:
            stop_reason = "No new useful additional queries remain"
        elif state.get("last_iteration_added_sources", 0) == 0:
            stop_reason = (
                "Previous iteration found no new sources; continuing with a new query"
            )

        adjudicated = verification.execution_status != "not_adjudicated"
        workflow_status = (
            "verification_complete" if adjudicated else "verification_not_adjudicated"
        )
        trace_message = (
            "Verification completed"
            if adjudicated
            else "Verification was not adjudicated"
        )
        return {
            "verification": verification,
            "stop_reason": stop_reason,
            "status": workflow_status,
            "trace": _trace(state, "verification", trace_message),
        }
    except Exception as exc:  # noqa: BLE001 - preserve agent failures in graph state
        return {
            "status": "failed",
            "error": _failure_details(
                "verification",
                exc,
                operation="structured_llm_invocation",
            ),
            "trace": _trace(state, "verification", "failed"),
        }


def report_node(state: ResearchState) -> dict:
    if state.get("status") == "failed":
        return {
            "status": "failed",
            "error": state.get("error"),
            "trace": _trace(
                state,
                "report",
                "Skipped because upstream workflow failed",
            ),
        }
    if state.get("analysis") is None or state.get("verification") is None:
        error = "Required upstream analysis or verification stage did not complete."
        return {
            "status": "failed",
            "error": error,
            "trace": _trace(
                state,
                "report",
                "Required upstream stage missing",
            ),
        }
    try:
        report_args = (
            state["query"],
            state.get("sources", []),
            state.get("analysis"),
            state.get("verification"),
        )
        if (
            state.get("research_iteration", 0) > 1
            and state.get("last_iteration_added_sources", 0) == 0
            and state.get("stop_reason")
        ):
            report = generate_report(*report_args, stop_reason=state["stop_reason"])
        else:
            report = generate_report(*report_args)
        return {
            "report": report,
            "status": (
                "partially_completed"
                if state["verification"].execution_status == "not_adjudicated"
                else "completed_with_unresolved_claims"
                if any(
                    claim.status in {"unsupported", "insufficient_evidence"}
                    for claim in state["verification"].claims
                )
                else "completed"
            ),
            "trace": _trace(state, "report", "Report completed"),
        }
    except Exception as exc:  # noqa: BLE001 - preserve agent failures in graph state
        return {
            "status": "failed",
            "error": _failure_details(
                "report",
                exc,
                category_override="local_report_error",
            ),
            "trace": _trace(state, "report", "failed"),
        }


def route_verification(state: ResearchState) -> str:
    if state.get("status") == "failed":
        return "failure"
    verification = state.get("verification")
    iteration = state.get("research_iteration", 0)
    maximum = max(
        1,
        min(
            5,
            state.get(
                "max_research_iterations",
                get_settings().max_research_iterations,
            ),
        ),
    )
    if (
        verification
        and verification.execution_status != "not_adjudicated"
        and verification.needs_additional_research
        and iteration < maximum
    ):
        executed_keys = set(state.get("executed_query_keys", []))
        useful_queries = [
            query
            for query in verification.additional_queries
            if normalize_query(query) and normalize_query(query) not in executed_keys
        ]
        if useful_queries:
            return "research"
    return "report"


def route_report(state: ResearchState) -> str:
    if state.get("status") == "failed":
        return "failure"
    return "end"


def failure_node(state: ResearchState) -> dict:
    error = state.get("error") or "Research workflow failed."
    return {
        "status": "failed",
        "error": error,
        "trace": _trace(
            state,
            "workflow",
            "Terminal failure state preserved",
        ),
    }


def build_workflow():
    graph = StateGraph(ResearchState)
    graph.add_node("supervisor", supervisor_node)
    graph.add_node("research", research_node)
    graph.add_node("analysis", analysis_node)
    graph.add_node("verification", verification_node)
    graph.add_node("report", report_node)
    graph.add_node("failure", failure_node)
    graph.add_edge(START, "supervisor")
    graph.add_conditional_edges(
        "supervisor",
        route_stage,
        {"continue": "research", "failure": "failure"},
    )
    graph.add_conditional_edges(
        "research",
        route_research,
        {"analysis": "analysis", "report": "report", "failure": "failure"},
    )
    graph.add_conditional_edges(
        "analysis",
        route_stage,
        {"continue": "verification", "failure": "failure"},
    )
    graph.add_conditional_edges(
        "verification",
        route_verification,
        {"research": "research", "report": "report", "failure": "failure"},
    )
    graph.add_conditional_edges(
        "report",
        route_report,
        {"end": END, "failure": "failure"},
    )
    graph.add_edge("failure", END)
    return graph.compile()


workflow = build_workflow()


def _run_research_without_telemetry(
    query: str,
    research_id: str | None = None,
    max_iterations: int | None = None,
) -> dict:
    identifier = research_id or str(uuid4())
    settings = get_settings()
    initial: ResearchState = {
        "research_id": identifier,
        "query": query,
        "status": "queued",
        "search_queries": [],
        "executed_queries": [],
        "executed_query_keys": [],
        "sources": [],
        "last_iteration_added_sources": 0,
        "stop_reason": None,
        "analysis": None,
        "verification": None,
        "report": None,
        "research_iteration": 0,
        "max_research_iterations": max(
            1,
            min(5, max_iterations or settings.max_research_iterations),
        ),
        "trace": [],
        "error": None,
        "started_at": datetime.now(UTC).isoformat(),
    }
    return workflow.invoke(initial)


def run_research(
    query: str,
    research_id: str | None = None,
    max_iterations: int | None = None,
) -> dict:
    with provider_telemetry_scope() as telemetry:
        result = _run_research_without_telemetry(
            query,
            research_id=research_id,
            max_iterations=max_iterations,
        )
        result["provider_telemetry"] = telemetry.snapshot()
        return result
