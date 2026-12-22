import logging

from src.config import get_settings
from src.llm import create_llm
from src.provider_telemetry import latest_provider_operation_id
from tools.retrieval import normalize_query, rank_sources
from tools.retrieval_diagnostics import (
    record_query_diagnostics,
    set_retained_after_limit,
    update_query_summary,
)
from tools.search import SearchTool, Source

logger = logging.getLogger("nexusai")


def research_search(
    query: str,
    additional_queries: list[str] | None = None,
    *,
    execute_original_query: bool = True,
    retrieval_diagnostics: list[dict] | None = None,
    diagnostics_summary: dict | None = None,
    iteration: int = 1,
) -> list[Source]:
    settings = get_settings()
    if settings.groq_api_key:
        create_llm()
    tool = SearchTool()
    found: list[Source] = []
    queries = (
        [query, *(additional_queries or [])]
        if execute_original_query
        else list(additional_queries or [])
    )
    seen: set[str] = set()
    total_queries = (diagnostics_summary or {}).get("total_queries_observed", 0)
    diagnostic_start = len(retrieval_diagnostics or [])
    for search_query in queries:
        key = normalize_query(search_query)
        if not key or key in seen:
            continue
        seen.add(key)
        total_queries += 1
        candidates = tool.search(search_query)
        found.extend(candidates)
        if retrieval_diagnostics is not None:
            try:
                ranked = rank_sources(candidates, query)
                record_query_diagnostics(
                    retrieval_diagnostics,
                    query=search_query,
                    rank_query=query,
                    iteration=iteration,
                    provider=settings.search_provider,
                    operation_id=latest_provider_operation_id(),
                    candidates=candidates,
                    ranked=ranked,
                    retained_urls=set(),
                    upstream_result_limit=settings.search_max_results,
                )
            except Exception as exc:  # noqa: BLE001 - diagnostics are best effort
                logger.debug(
                    "Retrieval diagnostic skipped category=%s", type(exc).__name__
                )
                continue
    ranked_results = rank_sources(found, query)
    selected = ranked_results[: settings.search_max_results]
    if retrieval_diagnostics is not None:
        try:
            set_retained_after_limit(retrieval_diagnostics[diagnostic_start:], selected)
            if diagnostics_summary is not None:
                update_query_summary(
                    diagnostics_summary,
                    total_queries,
                    len(retrieval_diagnostics),
                )
        except Exception as exc:  # noqa: BLE001 - diagnostics are best effort
            logger.debug("Retrieval diagnostic skipped category=%s", type(exc).__name__)
    return selected
