"""Bounded, best-effort local retrieval diagnostics."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from typing import Any

from tools.retrieval import canonicalize_url
from tools.search import Source

MAX_QUERY_RECORDS = 20
MAX_CANDIDATES_PER_QUERY = 50


def _lexical_score(source: Source, query: str) -> tuple[int, int, str]:
    terms = {term.lower() for term in query.split() if len(term) > 2}
    text = f"{source.title} {source.snippet}".lower()
    return (
        sum(term in text for term in terms),
        len(source.snippet),
        canonicalize_url(source.url).lower(),
    )


def record_query_diagnostics(
    records: list[dict[str, Any]],
    *,
    query: str,
    rank_query: str,
    iteration: int,
    provider: str,
    operation_id: str | None,
    candidates: list[Source],
    ranked: list[Source],
    retained_urls: set[str],
    upstream_result_limit: int | None = None,
) -> None:
    """Append one bounded record; callers must isolate failures from retrieval."""
    if len(records) >= MAX_QUERY_RECORDS:
        return
    normalized = " ".join(query.lower().split())
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
    query_id = f"q_{iteration}_{digest[:16]}"
    kept = candidates[:MAX_CANDIDATES_PER_QUERY]
    first_by_url: dict[str, int] = {}
    for index, source in enumerate(kept, 1):
        first_by_url.setdefault(canonicalize_url(source.url), index)
    ranked_urls = {
        canonicalize_url(source.url): index for index, source in enumerate(ranked, 1)
    }
    earlier_queries: dict[str, str] = {}
    for prior in records:
        for item in prior.get("candidates", []):
            earlier_queries.setdefault(item["canonical_url"], prior["query_id"])
    records.append(
        {
            "query_id": query_id,
            "query_sha256": digest,
            "query_text": query,
            "iteration": iteration,
            "provider": provider,
            "provider_operation_id": operation_id,
            "observed_at": datetime.now(UTC).isoformat(),
            "candidate_count_before_dedup": len(candidates),
            "observed_candidate_count": len(candidates),
            "candidate_set_complete": False,
            "provider_or_parser_result_limit": upstream_result_limit,
            "provider_total_candidate_count": None,
            "candidate_details_omitted": max(0, len(candidates) - len(kept)),
            "candidates": [
                {
                    "provider_rank": index,
                    "provider_url": source.url,
                    "canonical_url": canonicalize_url(source.url),
                    "duplicate_of_provider_rank": (
                        first_by_url[canonicalize_url(source.url)]
                        if first_by_url[canonicalize_url(source.url)] != index
                        else None
                    ),
                    "first_seen_query_id": earlier_queries.get(
                        canonicalize_url(source.url), query_id
                    ),
                    "duplicate_of_query_id": earlier_queries.get(
                        canonicalize_url(source.url)
                    ),
                    "lexical_overlap_score": _lexical_score(source, rank_query)[0],
                    "snippet_length": len(source.snippet),
                    "per_query_rank": ranked_urls.get(canonicalize_url(source.url)),
                    "retained_after_limit": canonicalize_url(source.url)
                    in retained_urls,
                    "final_workflow_rank": None,
                }
                for index, source in enumerate(kept, 1)
            ],
        }
    )


def update_query_summary(
    summary: dict[str, int], total_queries: int, retained: int
) -> None:
    summary["total_queries_observed"] = total_queries
    summary["query_records_retained"] = retained
    summary["query_records_omitted"] = max(0, total_queries - retained)


def set_final_workflow_ranks(
    records: list[dict[str, Any]], sources: list[Source]
) -> None:
    ranks = {canonicalize_url(source.url): i for i, source in enumerate(sources, 1)}
    for record in records:
        for candidate in record["candidates"]:
            candidate["final_workflow_rank"] = ranks.get(candidate["canonical_url"])


def set_retained_after_limit(
    records: list[dict[str, Any]], sources: list[Source]
) -> None:
    retained = {canonicalize_url(source.url) for source in sources}
    for record in records:
        for candidate in record["candidates"]:
            candidate["retained_after_limit"] = candidate["canonical_url"] in retained
