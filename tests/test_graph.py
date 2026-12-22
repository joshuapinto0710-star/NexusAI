from graph.state import AnalysisOutput, Finding, ReportOutput, VerificationOutput
from graph.workflow import (
    analysis_node,
    report_node,
    research_node,
    route_verification,
    run_research,
    supervisor_node,
    verification_node,
)
from tools.retrieval import normalize_query
from tools.search import Source


def test_conditional_route_requests_research_within_limit():
    state = {
        "verification": VerificationOutput(
            needs_additional_research=True,
            additional_queries=["official evidence"],
        ),
        "research_iteration": 1,
        "last_iteration_added_sources": 1,
        "max_research_iterations": 2,
        "status": "verification_complete",
    }
    assert route_verification(state) == "research"


def test_conditional_route_stops_at_iteration_limit():
    state = {
        "verification": VerificationOutput(needs_additional_research=True),
        "research_iteration": 2,
        "max_research_iterations": 2,
        "status": "verification_complete",
    }
    assert route_verification(state) == "report"


def test_failed_state_routes_to_failure():
    assert route_verification({"status": "failed"}) == "failure"


def test_supervisor_failure_uses_safe_category_without_secret(caplog, monkeypatch):
    secret = "gsk_TEST_ONLY_NOT_A_REAL_CREDENTIAL_0123456789"
    monkeypatch.setattr(
        "graph.workflow.supervise",
        lambda query: (_ for _ in ()).throw(
            RuntimeError(f"Bearer {secret} private query")
        ),
    )
    result = supervisor_node({"query": "test"})
    assert result["status"] == "failed"
    assert "(unknown;" in result["error"]
    assert secret not in result["error"]
    assert secret not in caplog.text


def test_research_failure_preserves_error(monkeypatch):
    monkeypatch.setattr(
        "graph.workflow.research_search",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("search exploded")),
    )
    result = research_node({"query": "test", "sources": []})
    assert result["status"] == "failed"
    assert "research stage failed" in result["error"]
    assert "search exploded" not in result["error"]


def test_analysis_failure_preserves_error(monkeypatch):
    monkeypatch.setattr(
        "graph.workflow.analyze",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            RuntimeError("analysis exploded")
        ),
    )
    result = analysis_node({"query": "test", "sources": []})
    assert result["status"] == "failed"
    assert "analysis stage failed" in result["error"]
    assert "analysis exploded" not in result["error"]


def test_verification_failure_preserves_error(monkeypatch):
    monkeypatch.setattr(
        "graph.workflow.verify",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            RuntimeError("verification exploded")
        ),
    )
    result = verification_node({"query": "test", "sources": []})
    assert result["status"] == "failed"
    assert "verification stage failed" in result["error"]
    assert "verification exploded" not in result["error"]


def test_report_failure_preserves_error(monkeypatch):
    monkeypatch.setattr(
        "graph.workflow.generate_report",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("report exploded")),
    )
    result = report_node(
        {
            "query": "test",
            "sources": [],
            "analysis": object(),
            "verification": VerificationOutput(),
        }
    )
    assert result["status"] == "failed"
    assert "report stage failed" in result["error"]
    assert "report exploded" not in result["error"]


def test_report_does_not_complete_upstream_failed_state():
    result = report_node(
        {
            "status": "failed",
            "error": "original research failure",
        }
    )
    assert result["status"] == "failed"


def test_verification_additional_query_reaches_next_research(monkeypatch):
    captured = {}

    def fake_search(
        query,
        additional_queries=None,
        *,
        execute_original_query=True,
        retrieval_diagnostics=None,
        diagnostics_summary=None,
        iteration=1,
    ):
        captured["query"] = query
        captured["additional"] = additional_queries
        return [
            Source(
                url="https://example.org/new-source",
                title="New evidence",
                snippet="Specific evidence",
                provider="test",
            )
        ]

    monkeypatch.setattr("graph.workflow.research_search", fake_search)
    verification = VerificationOutput(
        needs_additional_research=True,
        additional_queries=["official evidence for battery storage"],
    )
    result = research_node(
        {
            "query": "Battery storage reliability",
            "search_queries": [],
            "executed_queries": ["Battery storage reliability"],
            "executed_query_keys": ["battery storage reliability"],
            "sources": [],
            "verification": verification,
            "research_iteration": 1,
        }
    )
    assert "official evidence for battery storage" in captured["additional"]
    assert result["last_iteration_added_sources"] == 1


def test_duplicate_queries_are_not_repeated(monkeypatch):
    calls = []

    def fake_search(
        query,
        additional_queries=None,
        *,
        execute_original_query=True,
        retrieval_diagnostics=None,
        diagnostics_summary=None,
        iteration=1,
    ):
        calls.extend(additional_queries or [])
        return []

    monkeypatch.setattr("graph.workflow.research_search", fake_search)
    state = {
        "query": "Battery storage",
        "search_queries": ["battery storage", "Battery Storage"],
        "executed_queries": [],
        "executed_query_keys": [],
        "sources": [],
        "research_iteration": 0,
    }
    research_node(state)
    assert len(calls) == 1
    assert calls == ["Battery storage"]


def test_sources_across_iterations_are_deduplicated(monkeypatch):
    def fake_search(
        query,
        additional_queries=None,
        *,
        execute_original_query=True,
        retrieval_diagnostics=None,
        diagnostics_summary=None,
        iteration=1,
    ):
        return [
            Source(
                url="https://example.org/report/?utm_source=test#section",
                title="A report",
                snippet="Useful evidence",
                provider="test",
            )
        ]

    monkeypatch.setattr("graph.workflow.research_search", fake_search)
    existing = Source(
        url="https://example.org/report",
        title="A report",
        snippet="Useful evidence",
        provider="duckduckgo",
    )
    result = research_node(
        {
            "query": "report",
            "search_queries": ["report evidence"],
            "sources": [existing],
            "executed_query_keys": [],
            "executed_queries": [],
            "research_iteration": 0,
        }
    )
    assert len(result["sources"]) == 1
    assert result["last_iteration_added_sources"] == 0


def test_research_stops_when_iteration_adds_no_sources():
    state = {
        "status": "verification_complete",
        "verification": VerificationOutput(
            needs_additional_research=True,
            additional_queries=["new evidence"],
        ),
        "research_iteration": 1,
        "last_iteration_added_sources": 0,
        "executed_query_keys": ["new evidence"],
        "max_research_iterations": 3,
    }
    assert route_verification(state) == "report"


def test_research_continues_when_no_sources_but_new_query_exists():
    state = {
        "status": "verification_complete",
        "verification": VerificationOutput(
            needs_additional_research=True,
            additional_queries=["official 2026 evidence"],
        ),
        "research_iteration": 1,
        "last_iteration_added_sources": 0,
        "executed_query_keys": ["battery storage"],
        "max_research_iterations": 3,
    }
    assert route_verification(state) == "research"


def test_duplicate_additional_queries_stop_routing():
    state = {
        "status": "verification_complete",
        "verification": VerificationOutput(
            needs_additional_research=True,
            additional_queries=["Official Evidence", "official evidence"],
        ),
        "research_iteration": 1,
        "last_iteration_added_sources": 0,
        "executed_query_keys": ["official evidence"],
        "max_research_iterations": 3,
    }
    assert route_verification(state) == "report"


def test_research_continues_for_new_queries_and_new_sources():
    state = {
        "status": "verification_complete",
        "verification": VerificationOutput(
            needs_additional_research=True,
            additional_queries=["official 2026 evidence"],
        ),
        "research_iteration": 1,
        "last_iteration_added_sources": 2,
        "executed_query_keys": ["battery storage"],
        "max_research_iterations": 3,
    }
    assert route_verification(state) == "research"


def test_maximum_iteration_limit_is_respected():
    state = {
        "status": "verification_complete",
        "verification": VerificationOutput(
            needs_additional_research=True,
            additional_queries=["more evidence"],
        ),
        "research_iteration": 5,
        "last_iteration_added_sources": 2,
        "executed_query_keys": [],
        "max_research_iterations": 5,
    }
    assert route_verification(state) == "report"


def test_compiled_workflow_runs_initial_then_additional_query_only(monkeypatch):
    search_calls = []

    monkeypatch.setattr(
        "graph.workflow.supervise",
        lambda query: ([f"{query} official evidence"], "test plan"),
    )

    def fake_research_search(
        query,
        additional_queries=None,
        *,
        execute_original_query=True,
        retrieval_diagnostics=None,
        diagnostics_summary=None,
        iteration=1,
    ):
        search_calls.append(list(additional_queries or []))
        iteration = len(search_calls)
        return [
            Source(
                url=f"https://example.org/source-{iteration}",
                title=f"Source {iteration}",
                snippet=f"Evidence excerpt {iteration}",
                provider="test",
            )
        ]

    monkeypatch.setattr(
        "graph.workflow.research_search",
        fake_research_search,
    )

    from graph.state import AnalysisOutput, Finding, ReportOutput

    monkeypatch.setattr(
        "graph.workflow.analyze",
        lambda query, sources: AnalysisOutput(
            executive_summary="Test",
            key_findings=[
                Finding(
                    summary="Battery storage improves reliability.",
                    evidence=[sources[0].url],
                )
            ],
        ),
    )

    verification_calls = 0

    def fake_verify(query, analysis, sources):
        nonlocal verification_calls
        verification_calls += 1
        if verification_calls == 1:
            return VerificationOutput(
                needs_additional_research=True,
                additional_queries=["official 2026 battery storage evidence"],
                claims=[],
            )
        return VerificationOutput(
            needs_additional_research=False,
            additional_queries=[],
            claims=[],
        )

    monkeypatch.setattr("graph.workflow.verify", fake_verify)
    monkeypatch.setattr(
        "graph.workflow.generate_report",
        lambda query, sources, analysis, verification: ReportOutput(
            title=query,
            executive_summary="Test",
            sections=[],
            markdown="# Test",
            references=[source.url for source in sources],
        ),
    )

    result = run_research(
        "Battery storage reliability",
        max_iterations=3,
    )
    assert result["status"] == "completed"
    assert len(search_calls) == 2
    assert "Battery storage reliability" in search_calls[0]
    assert "Battery storage reliability official evidence" in search_calls[0]
    assert "official 2026 battery storage evidence" in search_calls[1]
    assert "Battery storage reliability" not in search_calls[1]
    assert len(result["sources"]) == 2


def test_compiled_workflow_respects_iteration_limit(monkeypatch):
    monkeypatch.setattr(
        "graph.workflow.supervise",
        lambda query: ([query], "test plan"),
    )

    call_count = 0

    def fake_research_search(
        query,
        additional_queries=None,
        *,
        execute_original_query=True,
        retrieval_diagnostics=None,
        diagnostics_summary=None,
        iteration=1,
    ):
        nonlocal call_count
        call_count += 1
        return [
            Source(
                url=f"https://example.org/limit-source-{call_count}",
                title=f"Source {call_count}",
                snippet="Evidence",
                provider="test",
            )
        ]

    monkeypatch.setattr(
        "graph.workflow.research_search",
        fake_research_search,
    )

    from graph.state import AnalysisOutput, ReportOutput

    monkeypatch.setattr(
        "graph.workflow.analyze",
        lambda query, sources: AnalysisOutput(
            executive_summary="Test",
            key_findings=[],
        ),
    )

    verification_count = 0

    def fake_verify(query, analysis, sources):
        nonlocal verification_count
        verification_count += 1
        return VerificationOutput(
            needs_additional_research=True,
            additional_queries=[f"additional evidence query {verification_count}"],
            claims=[],
        )

    monkeypatch.setattr("graph.workflow.verify", fake_verify)
    monkeypatch.setattr(
        "graph.workflow.generate_report",
        lambda query, sources, analysis, verification: ReportOutput(
            title=query,
            executive_summary="Test",
            markdown="# Test",
            references=[],
        ),
    )

    result = run_research("Battery storage", max_iterations=3)
    assert result["status"] == "completed"
    assert call_count == 3
    assert result["research_iteration"] == 3


def test_compiled_workflow_failure_routes_to_failure(monkeypatch):
    monkeypatch.setattr(
        "graph.workflow.supervise",
        lambda query: (_ for _ in ()).throw(
            RuntimeError("compiled supervisor failure")
        ),
    )
    result = run_research("Test query")
    assert result["status"] == "failed"
    assert "(unknown;" in result["error"]
    assert "compiled supervisor failure" not in result["error"]
    assert result["provider_telemetry"].collection_status == "complete"


def test_compiled_workflow_continues_after_empty_results_for_new_query(monkeypatch):
    provider_queries = []
    verification_count = 0

    monkeypatch.setattr(
        "graph.workflow.supervise",
        lambda query: (["Battery storage reliability overview"], "test plan"),
    )

    def provider_search(self, query, max_results=None):
        provider_queries.append(query)
        if query == "battery storage evidence 2026":
            return [
                Source(
                    url="https://example.org/storage",
                    title="Storage research",
                    snippet="Battery storage improves grid reliability.",
                    provider="test-search",
                )
            ]
        return []

    monkeypatch.setattr(
        "tools.search.SearchTool.search",
        provider_search,
    )
    monkeypatch.setattr(
        "graph.workflow.analyze",
        lambda query, sources: AnalysisOutput(
            executive_summary="Test",
            key_findings=[
                Finding(
                    summary="Battery storage improves grid reliability.",
                    evidence=[source.url for source in sources],
                )
            ],
        ),
    )

    def verify(query, analysis, sources):
        nonlocal verification_count
        verification_count += 1
        return VerificationOutput(
            needs_additional_research=verification_count == 1,
            additional_queries=(
                ["battery storage evidence 2026"] if verification_count == 1 else []
            ),
            claims=[],
        )

    monkeypatch.setattr("graph.workflow.verify", verify)
    monkeypatch.setattr(
        "graph.workflow.generate_report",
        lambda query, sources, analysis, verification: ReportOutput(
            title=query,
            executive_summary="Test",
            markdown="# Test",
            references=[source.url for source in sources],
        ),
    )

    result = run_research("Battery storage reliability", max_iterations=3)
    assert result["status"] == "completed"
    assert result["research_iteration"] == 2
    assert provider_queries == [
        "Battery storage reliability",
        "Battery storage reliability overview",
        "battery storage evidence 2026",
    ]
    assert result["executed_queries"] == provider_queries
    assert set(result["executed_query_keys"]) == {
        normalize_query(query) for query in provider_queries
    }


def test_compiled_workflow_does_not_repeat_duplicate_additional_query(monkeypatch):
    provider_queries = []
    verification_count = 0

    monkeypatch.setattr(
        "graph.workflow.supervise",
        lambda query: ([query], "test plan"),
    )

    def provider_search(self, query, max_results=None):
        provider_queries.append(query)
        return [
            Source(
                url="https://example.org/storage",
                title="Storage research",
                snippet="Battery storage improves grid reliability.",
                provider="test-search",
            )
        ]

    monkeypatch.setattr("tools.search.SearchTool.search", provider_search)
    monkeypatch.setattr(
        "graph.workflow.analyze",
        lambda query, sources: AnalysisOutput(
            executive_summary="Test",
            key_findings=[],
        ),
    )

    def verify(query, analysis, sources):
        nonlocal verification_count
        verification_count += 1
        return VerificationOutput(
            needs_additional_research=True,
            additional_queries=["BATTERY STORAGE!!!"],
            claims=[],
        )

    monkeypatch.setattr("graph.workflow.verify", verify)
    monkeypatch.setattr(
        "graph.workflow.generate_report",
        lambda query, sources, analysis, verification: ReportOutput(
            title=query,
            executive_summary="Test",
            markdown="# Test",
            references=[],
        ),
    )

    result = run_research("Battery storage", max_iterations=4)
    assert result["status"] == "completed"
    assert result["research_iteration"] == 1
    assert verification_count == 1
    assert provider_queries == ["Battery storage"]
    assert result["executed_queries"] == provider_queries


def test_compiled_workflow_merges_source_provenance_across_iterations(monkeypatch):
    provider_queries = []
    verification_count = 0

    monkeypatch.setattr(
        "graph.workflow.supervise",
        lambda query: (["initial source search"], "test plan"),
    )

    def provider_search(self, query, max_results=None):
        provider_queries.append(query)
        if query == "Battery storage":
            return [
                Source(
                    url="https://example.org/shared?utm_source=first",
                    title="Storage report",
                    snippet="First iteration evidence.",
                    provider="test-search",
                )
            ]
        if query == "initial source search":
            return []
        return [
            Source(
                url="https://example.org/shared?utm_source=second",
                title="Storage report",
                snippet="Second iteration evidence.",
                provider="test-search",
            )
        ]

    monkeypatch.setattr("tools.search.SearchTool.search", provider_search)
    monkeypatch.setattr(
        "graph.workflow.analyze",
        lambda query, sources: AnalysisOutput(
            executive_summary="Test",
            key_findings=[],
        ),
    )

    def verify(query, analysis, sources):
        nonlocal verification_count
        verification_count += 1
        return VerificationOutput(
            needs_additional_research=verification_count == 1,
            additional_queries=(
                ["second source search"] if verification_count == 1 else []
            ),
            claims=[],
        )

    monkeypatch.setattr("graph.workflow.verify", verify)
    monkeypatch.setattr(
        "graph.workflow.generate_report",
        lambda query, sources, analysis, verification: ReportOutput(
            title=query,
            executive_summary="Test",
            markdown="# Test",
            references=[source.url for source in sources],
        ),
    )

    result = run_research("Battery storage", max_iterations=3)
    assert result["status"] == "completed"
    assert result["research_iteration"] == 2
    assert len(result["sources"]) == 1
    source = result["sources"][0]
    assert "First iteration evidence." in source.metadata["evidence_excerpts"]
    assert "Second iteration evidence." in source.metadata["evidence_excerpts"]
    assert "utm_source=first" in source.metadata["retrieval_provenance"]
    assert "utm_source=second" in source.metadata["retrieval_provenance"]
    assert len(provider_queries) == len(result["executed_queries"])
