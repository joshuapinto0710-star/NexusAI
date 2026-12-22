import json
from types import SimpleNamespace

from agents import research_agent
from tools.retrieval import canonicalize_url, rank_sources
from tools.retrieval_diagnostics import (
    MAX_CANDIDATES_PER_QUERY,
    MAX_QUERY_RECORDS,
    record_query_diagnostics,
    set_final_workflow_ranks,
    set_retained_after_limit,
    update_query_summary,
)
from tools.search import Source


def _source(url, title="Climate", snippet="warming evidence"):
    return Source(url=url, title=title, snippet=snippet, provider="fixture")


def test_candidate_accounting_canonical_dedup_and_ranks():
    candidates = [
        _source("https://Example.org/a/?utm_source=x", "warming evidence"),
        _source("https://example.org/a", "warming evidence extended"),
        _source("https://example.org/b", "unrelated", "short"),
    ]
    ranked = rank_sources(candidates, "warming evidence")
    records = []
    record_query_diagnostics(
        records,
        query="specific search",
        rank_query="warming evidence",
        iteration=1,
        provider="duckduckgo",
        operation_id="operation-1",
        candidates=candidates,
        ranked=ranked,
        retained_urls={canonicalize_url(x.url) for x in ranked[:2]},
    )
    record = records[0]
    assert record["candidate_count_before_dedup"] == 3
    assert record["provider_operation_id"] == "operation-1"
    assert record["candidates"][0]["canonical_url"] == "https://example.org/a"
    assert record["candidates"][1]["duplicate_of_provider_rank"] == 1
    assert record["candidates"][0]["lexical_overlap_score"] == 2
    assert record["candidates"][0]["per_query_rank"] == 1
    set_final_workflow_ranks(records, ranked)
    assert record["candidates"][0]["final_workflow_rank"] == 1
    set_retained_after_limit(records, ranked[:1])
    assert record["candidates"][2]["retained_after_limit"] is False


def test_diagnostics_are_bounded():
    records = []
    many = [_source(f"https://example.org/{i}") for i in range(80)]
    for i in range(MAX_QUERY_RECORDS + 3):
        record_query_diagnostics(
            records,
            query=f"q{i}",
            rank_query="Climate",
            iteration=1,
            provider="duckduckgo",
            operation_id=None,
            candidates=many,
            ranked=many,
            retained_urls=set(),
        )
    assert len(records) == MAX_QUERY_RECORDS
    assert len(records[0]["candidates"]) == MAX_CANDIDATES_PER_QUERY
    assert records[0]["candidate_details_omitted"] == 30


def test_multiple_iterations_keep_prior_retention_and_record_lineage():
    records = []
    first = [_source("https://example.org/shared?utm_source=first")]
    record_query_diagnostics(
        records,
        query="first query",
        rank_query="Climate warming",
        iteration=1,
        provider="duckduckgo",
        operation_id="op-1",
        candidates=first,
        ranked=first,
        retained_urls=set(),
        upstream_result_limit=10,
    )
    set_retained_after_limit(records, first)
    second = [_source("https://example.org/shared")]
    record_query_diagnostics(
        records,
        query="second query",
        rank_query="Climate warming",
        iteration=2,
        provider="duckduckgo",
        operation_id="op-2",
        candidates=second,
        ranked=second,
        retained_urls=set(),
        upstream_result_limit=10,
    )
    set_retained_after_limit(records[1:], [])
    assert records[0]["candidates"][0]["retained_after_limit"] is True
    assert records[1]["candidates"][0]["retained_after_limit"] is False
    assert (
        records[1]["candidates"][0]["duplicate_of_query_id"] == records[0]["query_id"]
    )
    assert records[1]["candidates"][0]["first_seen_query_id"] == records[0]["query_id"]


def test_upstream_limit_and_unknown_complete_candidate_set_are_explicit():
    records = []
    candidates = [_source(f"https://example.org/{i}") for i in range(10)]
    record_query_diagnostics(
        records,
        query="q",
        rank_query="Climate",
        iteration=1,
        provider="duckduckgo",
        operation_id="op",
        candidates=candidates,
        ranked=candidates,
        retained_urls={x.url for x in candidates},
        upstream_result_limit=10,
    )
    assert records[0]["observed_candidate_count"] == 10
    assert records[0]["provider_or_parser_result_limit"] == 10
    assert records[0]["candidate_set_complete"] is False
    assert records[0]["provider_total_candidate_count"] is None


def test_query_cap_summary_and_serialization():
    summary = {}
    update_query_summary(summary, total_queries=27, retained=20)
    records = [{"query_id": f"q{i}"} for i in range(20)]
    serialized = json.loads(json.dumps({"summary": summary, "records": records}))
    assert serialized["summary"] == {
        "total_queries_observed": 27,
        "query_records_retained": 20,
        "query_records_omitted": 7,
    }


def test_query_summary_counts_actual_retained_records_after_record_failure():
    summary = {}
    update_query_summary(summary, total_queries=24, retained=17)
    assert summary == {
        "total_queries_observed": 24,
        "query_records_retained": 17,
        "query_records_omitted": 7,
    }


def test_diagnostic_failure_does_not_change_search_results(monkeypatch):
    sources = [_source("https://example.org/a"), _source("https://example.org/b")]

    class FakeTool:
        def search(self, query):
            return sources

    monkeypatch.setattr(research_agent, "SearchTool", FakeTool)
    monkeypatch.setattr(
        research_agent,
        "get_settings",
        lambda: SimpleNamespace(
            groq_api_key=None, search_max_results=1, search_provider="duckduckgo"
        ),
    )
    monkeypatch.setattr(
        research_agent,
        "record_query_diagnostics",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            RuntimeError("diagnostics unavailable")
        ),
    )
    actual = research_agent.research_search(
        "Climate warming",
        retrieval_diagnostics=[],
    )
    expected = rank_sources(sources, "Climate warming")[:1]
    assert actual == expected


def test_no_diagnostic_argument_preserves_legacy_search_behavior(monkeypatch):
    sources = [_source("https://example.org/a"), _source("https://example.org/b")]

    class FakeTool:
        def search(self, query):
            return sources

    monkeypatch.setattr(research_agent, "SearchTool", FakeTool)
    monkeypatch.setattr(
        research_agent,
        "get_settings",
        lambda: SimpleNamespace(
            groq_api_key=None, search_max_results=1, search_provider="duckduckgo"
        ),
    )
    assert (
        research_agent.research_search("Climate warming")
        == rank_sources(sources, "Climate warming")[:1]
    )
