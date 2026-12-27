import json
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from evaluation.raw_capture import (
    RawCaptureRequest,
    RawRuntimeMetadata,
    RawWorkflowCase,
    RawWorkflowRun,
    capture_case,
    capture_run,
    write_raw_run,
)
from evaluation.run_schemas import EvaluationRun
from graph.state import AnalysisOutput, Claim, Finding, ReportOutput, VerificationOutput
from src.provider_telemetry import (
    perform_provider_request,
    provider_operation,
    provider_telemetry_scope,
)
from tools.search import Source


def _telemetry_fixture():
    with (
        provider_telemetry_scope() as collector,
        provider_operation(
            provider="duckduckgo",
            operation="web_search",
            stage="research",
            max_attempts=3,
        ),
    ):
        perform_provider_request(lambda: SimpleNamespace(status_code=200))
    return collector.snapshot().model_dump(mode="json")


def _runtime_metadata_fixture():
    unavailable = {
        "gemini_model": "unavailable",
        "search_provider": "unavailable",
        "search_max_results": "unavailable",
        "search_timeout_seconds": "unavailable",
        "gemini_temperature": "unavailable",
        "gemini_timeout_seconds": "unavailable",
        "gemini_max_retries": "unavailable",
        "max_research_iterations": "unavailable",
    }
    return RawRuntimeMetadata(
        python_version="3.14.0",
        python_implementation="CPython",
        package_versions={},
        git_revision=None,
        git_worktree_dirty=None,
        llm_configured=None,
        model_identifier=None,
        model_identifier_origin="unavailable",
        search_provider=None,
        search_provider_origin="unavailable",
        search_max_results=None,
        search_timeout_seconds=None,
        gemini_temperature=None,
        gemini_timeout_seconds=None,
        gemini_max_retries=None,
        configured_max_research_iterations=None,
        settings_origins=unavailable,
    )


def _returned_state(research_id="workflow-id", query="Question"):
    return {
        "research_id": research_id,
        "query": query,
        "status": "completed",
        "search_queries": ["first search", "second search"],
        "executed_queries": ["first search", "second search"],
        "executed_query_keys": ["first", "second"],
        "retrieval_diagnostics": [
            {
                "query_id": "q_1_fixture",
                "query_text": "private fixture query",
                "candidates": [{"canonical_url": "https://example.org/first"}],
            }
        ],
        "retrieval_diagnostics_summary": {
            "total_queries_observed": 2,
            "query_records_retained": 2,
            "query_records_omitted": 0,
        },
        "sources": [
            Source(
                url="https://example.org/first",
                title="First source",
                snippet="First exact source excerpt.",
                provider="fixture",
                metadata={"order": "first", "retrieval_provenance": "raw value"},
            ),
            Source(
                url="https://example.org/second?utm_source=original",
                title="Second source",
                snippet="Second exact source excerpt.",
                provider="fixture",
                metadata={"order": "second"},
            ),
        ],
        "analysis": AnalysisOutput(
            executive_summary="Analysis output",
            key_findings=[
                Finding(
                    summary="First generated claim.",
                    evidence=["https://example.org/first"],
                )
            ],
            similarities=["Similar evidence."],
            differences=["Different evidence."],
            conflicts=["Source conflict."],
            limitations=["Analysis limitation."],
        ),
        "verification": VerificationOutput(
            claims=[
                Claim(
                    claim="First generated claim.",
                    status="contradicted",
                    source_urls=["https://example.org/first"],
                    evidence_excerpt="Exact first evidence.",
                    source_title="First source",
                    rationale="Original rationale.",
                ),
                Claim(
                    claim="Second generated claim.",
                    status="insufficient_evidence",
                    source_urls=[],
                    evidence_excerpt="",
                    source_title="",
                    rationale="No supporting material.",
                ),
            ],
            unsupported_count=1,
            contradiction_count=1,
            needs_additional_research=False,
            additional_queries=[],
        ),
        "report": ReportOutput(
            title="Original title",
            executive_summary="Original report summary.",
            sections=[{"title": "Evidence", "content": "Unmodified report text."}],
            limitations=["Original limitation."],
            unresolved_questions=["Original unresolved question."],
            references=[
                "https://example.org/second?utm_source=original",
                "https://example.org/first",
            ],
            markdown=(
                "# Original Markdown\n\n"
                "Claim text [reference](https://example.org/first)"
            ),
        ),
        "research_iteration": 2,
        "max_research_iterations": 4,
        "last_iteration_added_sources": 2,
        "trace": [{"timestamp": "2026-01-02T03:04:05Z", "agent": "report"}],
        "stop_reason": "Original stop reason",
        "error": None,
        "started_at": "2026-01-02T03:00:00Z",
        "provider_telemetry": _telemetry_fixture(),
    }


def test_capture_passes_only_question_and_operational_settings(monkeypatch):
    calls = []

    def fake_run_research(query, research_id=None, max_iterations=None):
        calls.append((query, research_id, max_iterations))
        return _returned_state(research_id=research_id, query=query)

    monkeypatch.setattr("evaluation.raw_capture.run_research", fake_run_research)

    result = capture_case(
        "case-1",
        "Question sent to production",
        research_id="known-research-id",
        max_iterations=3,
    )

    assert calls == [("Question sent to production", "known-research-id", 3)]
    assert result.case_id == "case-1"
    assert result.research_question == "Question sent to production"
    assert result.execution_metadata.requested_research_id == "known-research-id"
    assert result.execution_metadata.returned_research_id == "known-research-id"
    assert result.execution_metadata.research_id_matches is True


def test_completed_schema_v3_capture_rejects_empty_complete_telemetry(monkeypatch):
    monkeypatch.setattr(
        "evaluation.raw_capture.run_research",
        lambda query, research_id=None, max_iterations=None: _returned_state(
            research_id=research_id,
            query=query,
        ),
    )
    case = capture_case("case-1", "Question", research_id="research-id")
    raw_run = RawWorkflowRun(
        capture_id="capture-id",
        capture_started_at=case.execution_metadata.capture_started_at,
        capture_finished_at=case.execution_metadata.capture_finished_at,
        cases=[case],
    )
    payload = raw_run.model_dump(mode="json")
    empty_telemetry = {
        "schema_version": 1,
        "collection_status": "complete",
        "operations": [],
        "attempts": [],
        "collection_error_categories": [],
    }
    payload["cases"][0]["provider_telemetry"] = empty_telemetry
    payload["cases"][0]["captured_state"]["provider_telemetry"] = empty_telemetry

    with pytest.raises(ValidationError, match="requires recorded provider"):
        RawWorkflowRun.model_validate(payload)


def test_capture_preserves_sources_claims_and_report_in_original_order(monkeypatch):
    state = _returned_state(research_id="workflow-id", query="Question")
    monkeypatch.setattr(
        "evaluation.raw_capture.run_research",
        lambda query, research_id=None, max_iterations=None: state,
    )

    result = capture_case("case-1", "Question", research_id="workflow-id")

    assert [source["metadata"]["order"] for source in result.source_records] == [
        "first",
        "second",
    ]
    assert result.source_records[1]["url"] == (
        "https://example.org/second?utm_source=original"
    )
    assert [claim["claim"] for claim in result.verification_claims] == [
        "First generated claim.",
        "Second generated claim.",
    ]
    assert result.verification_claims[0]["status"] == "contradicted"
    assert result.verification_claims[0]["evidence_excerpt"] == (
        "Exact first evidence."
    )
    assert result.verification_claims[0]["source_urls"] == ["https://example.org/first"]
    assert result.report_output["markdown"] == state["report"].markdown
    assert result.report_output["references"] == state["report"].references
    assert result.captured_state["executed_queries"] == [
        "first search",
        "second search",
    ]
    expected_state = dict(state)
    expected_state["sources"] = [
        source.model_dump(mode="json") for source in state["sources"]
    ]
    for field in ("analysis", "verification", "report"):
        expected_state[field] = state[field].model_dump(mode="json")
    assert result.captured_state == expected_state
    assert "citations" not in result.model_dump(mode="json")


def test_workflow_exception_is_captured_without_fabricated_state(monkeypatch):
    def fail(query, research_id=None, max_iterations=None):
        raise TimeoutError("workflow boundary timed out")

    monkeypatch.setattr("evaluation.raw_capture.run_research", fail)

    result = capture_case("case-1", "Question", research_id="research-id")

    assert result.outcome == "exception"
    assert result.workflow_status is None
    assert result.captured_state is None
    assert result.source_records is None
    assert result.verification_claims is None
    assert result.report_output is None
    assert result.error_details.exception_type == "builtins.TimeoutError"
    assert result.error_details.exception_message == "workflow boundary timed out"
    assert result.execution_metadata.requested_research_id == "research-id"
    assert result.execution_metadata.returned_research_id is None
    assert result.execution_metadata.research_id_matches is None


def test_failed_workflow_state_and_error_are_retained(monkeypatch):
    state = {
        "research_id": "research-id",
        "query": "Question",
        "status": "failed",
        "error": "search provider unavailable",
        "sources": [],
        "trace": [{"agent": "research", "event": "failed"}],
        "provider_telemetry": _returned_state()["provider_telemetry"],
    }
    monkeypatch.setattr(
        "evaluation.raw_capture.run_research",
        lambda query, research_id=None, max_iterations=None: state,
    )

    result = capture_case("case-1", "Question")

    assert result.outcome == "failed"
    assert result.workflow_status == "failed"
    assert result.error_details.workflow_error == "search provider unavailable"
    assert result.captured_state["trace"] == state["trace"]
    assert result.source_records == []
    assert result.verification_output is None
    assert result.report_output is None


def test_missing_optional_outputs_are_not_fabricated(monkeypatch):
    state = {
        "research_id": "research-id",
        "query": "Question",
        "status": "completed",
        "trace": [],
        "provider_telemetry": _returned_state()["provider_telemetry"],
    }
    monkeypatch.setattr(
        "evaluation.raw_capture.run_research",
        lambda query, research_id=None, max_iterations=None: state,
    )

    result = capture_case("case-1", "Question")

    assert result.outcome == "incomplete"
    assert result.workflow_status == "completed"
    assert result.captured_state == state
    assert result.source_records is None
    assert result.verification_output is None
    assert result.verification_claims is None
    assert result.report_output is None
    assert "sources" not in result.captured_state


def test_partially_completed_verification_capture_is_incomplete_not_completed(
    monkeypatch,
):
    state = _returned_state(research_id="research-id", query="Question")
    state["status"] = "partially_completed"
    state["verification"] = VerificationOutput(
        claims=[
            Claim(
                claim="Unadjudicated claim.",
                status="insufficient_evidence",
                adjudication_status="not_adjudicated",
            )
        ],
        execution_status="not_adjudicated",
        failure_category="http_5xx",
    )
    monkeypatch.setattr(
        "evaluation.raw_capture.run_research",
        lambda query, research_id=None, max_iterations=None: state,
    )

    result = capture_case("case-1", "Question")

    assert result.workflow_status == "partially_completed"
    assert result.outcome == "incomplete"
    assert result.verification_claims[0]["adjudication_status"] == "not_adjudicated"


def test_historical_completed_status_with_provider_failure_is_not_scored_complete(
    monkeypatch,
):
    state = _returned_state(research_id="research-id", query="Question")
    state["verification"] = VerificationOutput(
        claims=[
            Claim(
                claim="Unadjudicated claim.",
                status="insufficient_evidence",
                adjudication_status="not_adjudicated",
            )
        ],
        execution_status="not_adjudicated",
        failure_category="http_5xx",
    )
    monkeypatch.setattr(
        "evaluation.raw_capture.run_research",
        lambda query, research_id=None, max_iterations=None: state,
    )

    result = capture_case("case-1", "Question")

    assert result.workflow_status == "completed"
    assert result.outcome == "incomplete"


def test_completed_workflow_with_adjudicated_unresolved_claims_is_complete(
    monkeypatch,
):
    state = _returned_state(research_id="research-id", query="Question")
    state["status"] = "completed_with_unresolved_claims"
    state["verification"].execution_status = "completed"
    monkeypatch.setattr(
        "evaluation.raw_capture.run_research",
        lambda query, research_id=None, max_iterations=None: state,
    )

    result = capture_case("case-1", "Question")

    assert result.workflow_status == "completed_with_unresolved_claims"
    assert result.outcome == "completed"


def test_explicit_null_values_remain_distinguishable_from_absent_fields(monkeypatch):
    state = {
        "research_id": "research-id",
        "query": "Question",
        "status": "analyzing",
        "sources": None,
        "verification": None,
        "report": None,
        "provider_telemetry": _returned_state()["provider_telemetry"],
    }
    monkeypatch.setattr(
        "evaluation.raw_capture.run_research",
        lambda query, research_id=None, max_iterations=None: state,
    )

    result = capture_case("case-1", "Question")

    assert result.captured_state == state
    assert "sources" in result.captured_state
    assert "verification" in result.captured_state
    assert "report" in result.captured_state
    assert result.source_records is None
    assert result.verification_output is None
    assert result.report_output is None


def test_serialization_failure_is_captured_and_batch_continues(monkeypatch):
    calls = []

    def fake_run_research(query, research_id=None, max_iterations=None):
        calls.append(query)
        if query == "first question":
            state = _returned_state(research_id=research_id, query=query)
            state["extra_unserializable"] = object()
            return state
        return _returned_state(research_id=research_id, query=query)

    monkeypatch.setattr("evaluation.raw_capture.run_research", fake_run_research)

    raw_run = capture_run(
        [
            RawCaptureRequest(case_id="case-1", research_question="first question"),
            RawCaptureRequest(case_id="case-2", research_question="second question"),
        ],
        capture_id="capture-id",
        max_iterations=2,
    )

    first, second = raw_run.cases
    assert calls == ["first question", "second question"]
    assert first.outcome == "capture_error"
    assert first.captured_state is None
    assert first.source_records is None
    assert first.error_details.capture_error_type == "builtins.TypeError"
    assert "Unsupported value in workflow state" in first.error_details.capture_error
    assert first.execution_metadata.requested_research_id
    assert first.execution_metadata.returned_research_id == (
        first.execution_metadata.requested_research_id
    )
    assert second.outcome == "completed"


def test_runtime_metadata_failure_is_captured_and_batch_continues(monkeypatch):
    runtime = _runtime_metadata_fixture()
    metadata_calls = 0
    workflow_calls = []

    def metadata_with_one_failure():
        nonlocal metadata_calls
        metadata_calls += 1
        if metadata_calls == 1:
            raise RuntimeError("runtime metadata unavailable")
        return runtime

    def fake_run_research(query, research_id=None, max_iterations=None):
        workflow_calls.append(query)
        return _returned_state(research_id=research_id, query=query)

    monkeypatch.setattr(
        "evaluation.raw_capture._runtime_metadata",
        metadata_with_one_failure,
    )
    monkeypatch.setattr("evaluation.raw_capture.run_research", fake_run_research)

    raw_run = capture_run(
        [
            RawCaptureRequest(case_id="case-1", research_question="first question"),
            RawCaptureRequest(case_id="case-2", research_question="second question"),
        ],
        capture_id="capture-id",
    )

    first, second = raw_run.cases
    assert first.outcome == "capture_error"
    assert first.case_id == "case-1"
    assert first.research_question == "first question"
    assert first.captured_state is None
    assert first.execution_metadata.runtime is None
    assert first.execution_metadata.workflow_duration_seconds is None
    assert first.error_details.capture_error_type == "builtins.RuntimeError"
    assert "Runtime metadata collection failed" in first.error_details.capture_error
    assert second.outcome == "completed"
    assert workflow_calls == ["second question"]


def test_capture_validation_failure_does_not_escape_capture_error_record(monkeypatch):
    state = _returned_state(research_id="research-id", query="Question")
    state["max_research_iterations"] = 0
    monkeypatch.setattr(
        "evaluation.raw_capture.run_research",
        lambda query, research_id=None, max_iterations=None: state,
    )

    result = capture_case("case-1", "Question", research_id="research-id")

    assert result.outcome == "capture_error"
    assert result.captured_state is None
    assert result.execution_metadata.requested_research_id == "research-id"
    assert result.execution_metadata.returned_research_id == "research-id"
    assert result.execution_metadata.resolved_max_iterations is None
    assert result.error_details.capture_error_type.endswith("ValidationError")


def test_requested_and_returned_research_ids_mismatch_is_explicit(monkeypatch):
    state = _returned_state(research_id="returned-id", query="Question")
    monkeypatch.setattr(
        "evaluation.raw_capture.run_research",
        lambda query, research_id=None, max_iterations=None: state,
    )

    result = capture_case(
        "case-1",
        "Question",
        research_id="requested-id",
    )

    assert result.execution_metadata.requested_research_id == "requested-id"
    assert result.execution_metadata.returned_research_id == "returned-id"
    assert result.execution_metadata.research_id_matches is False
    assert result.captured_state["research_id"] == "returned-id"


def test_raw_schema_rejects_inconsistent_outcomes_and_missing_completed_outputs(
    monkeypatch,
):
    monkeypatch.setattr(
        "evaluation.raw_capture.run_research",
        lambda query, research_id=None, max_iterations=None: _returned_state(
            research_id=research_id,
            query=query,
        ),
    )
    valid_case = capture_case(
        "case-1",
        "Question",
        research_id="research-id",
    )
    payload = valid_case.model_dump(mode="json")

    failed_but_completed = dict(payload)
    failed_but_completed["outcome"] = "failed"
    with pytest.raises(ValidationError):
        RawWorkflowCase.model_validate(failed_but_completed)

    missing_report = json.loads(json.dumps(payload))
    missing_report["captured_state"]["report"] = None
    with pytest.raises(ValidationError):
        RawWorkflowCase.model_validate(missing_report)

    inconsistent_status = json.loads(json.dumps(payload))
    inconsistent_status["captured_state"]["status"] = "failed"
    with pytest.raises(ValidationError):
        RawWorkflowCase.model_validate(inconsistent_status)


def test_raw_schema_rejects_blank_identifiers_and_questions(monkeypatch):
    with pytest.raises(ValidationError):
        RawCaptureRequest(case_id="  ", research_question="Question")
    with pytest.raises(ValidationError):
        RawCaptureRequest(case_id="case-1", research_question="  ")

    monkeypatch.setattr(
        "evaluation.raw_capture.run_research",
        lambda query, research_id=None, max_iterations=None: _returned_state(
            research_id=research_id,
            query=query,
        ),
    )
    case = capture_case("case-1", "Question", research_id="research-id")
    payload = case.model_dump(mode="json")
    payload["case_id"] = " "
    with pytest.raises(ValidationError):
        RawWorkflowCase.model_validate(payload)
    payload = case.model_dump(mode="json")
    payload["research_question"] = " "
    with pytest.raises(ValidationError):
        RawWorkflowCase.model_validate(payload)
    payload = case.model_dump(mode="json")
    payload["execution_metadata"]["requested_research_id"] = " "
    with pytest.raises(ValidationError):
        RawWorkflowCase.model_validate(payload)

    raw_run = capture_run(
        [RawCaptureRequest(case_id="case-2", research_question="Question")],
        capture_id="capture-id",
    )
    run_payload = raw_run.model_dump(mode="json")
    run_payload["capture_id"] = " "
    with pytest.raises(ValidationError):
        RawWorkflowRun.model_validate(run_payload)


def test_raw_schema_rejects_wrong_record_type_and_version(monkeypatch):
    monkeypatch.setattr(
        "evaluation.raw_capture.run_research",
        lambda query, research_id=None, max_iterations=None: _returned_state(
            research_id=research_id,
            query=query,
        ),
    )
    raw_run = capture_run(
        [RawCaptureRequest(case_id="case-1", research_question="Question")],
        capture_id="capture-id",
    )
    payload = raw_run.model_dump(mode="json")

    bad_type = dict(payload)
    bad_type["record_type"] = "evaluation_run"
    with pytest.raises(ValidationError):
        RawWorkflowRun.model_validate(bad_type)

    bad_version = dict(payload)
    bad_version["schema_version"] = 1
    with pytest.raises(ValidationError):
        RawWorkflowRun.model_validate(bad_version)


def test_legacy_raw_schema_v2_remains_readable_without_telemetry(monkeypatch):
    monkeypatch.setattr(
        "evaluation.raw_capture.run_research",
        lambda query, research_id=None, max_iterations=None: _returned_state(
            research_id=research_id,
            query=query,
        ),
    )
    raw_run = capture_run(
        [RawCaptureRequest(case_id="case-1", research_question="Question")],
        capture_id="capture-id",
    )
    payload = raw_run.model_dump(mode="json")
    payload["schema_version"] = 2
    payload["cases"][0].pop("provider_telemetry")
    payload["cases"][0]["captured_state"].pop("provider_telemetry")

    legacy = RawWorkflowRun.model_validate(payload)

    assert legacy.schema_version == 2
    assert legacy.cases[0].provider_telemetry is None


def test_raw_schema_v3_requires_per_case_telemetry(monkeypatch):
    monkeypatch.setattr(
        "evaluation.raw_capture.run_research",
        lambda query, research_id=None, max_iterations=None: _returned_state(
            research_id=research_id,
            query=query,
        ),
    )
    raw_run = capture_run(
        [RawCaptureRequest(case_id="case-1", research_question="Question")],
        capture_id="capture-id",
    )
    payload = raw_run.model_dump(mode="json")
    payload["cases"][0].pop("provider_telemetry")
    payload["cases"][0]["captured_state"].pop("provider_telemetry")

    with pytest.raises(ValidationError, match="requires provider telemetry"):
        RawWorkflowRun.model_validate(payload)


def test_error_sanitization_redacts_common_secrets_and_keeps_diagnostics(
    monkeypatch,
):
    message = (
        "HTTP 401 api_key=gsk_exampleSecret123 Authorization: Bearer abcdefghijklmnop"
    )

    def fail(query, research_id=None, max_iterations=None):
        raise RuntimeError(message)

    monkeypatch.setattr("evaluation.raw_capture.run_research", fail)

    result = capture_case("case-1", "Question")

    sanitized = result.error_details.exception_message
    assert "HTTP 401" in sanitized
    assert "[REDACTED]" in sanitized
    assert "gsk_exampleSecret123" not in sanitized
    assert "abcdefghijklmnop" not in sanitized


def test_returned_workflow_error_is_sanitized_in_state_and_error_details(
    monkeypatch,
):
    state = _returned_state(research_id="research-id", query="Question")
    state["status"] = "failed"
    state["error"] = "Search failed: GROQ_API_KEY=gsk_SecretValue123"
    monkeypatch.setattr(
        "evaluation.raw_capture.run_research",
        lambda query, research_id=None, max_iterations=None: state,
    )

    result = capture_case("case-1", "Question", research_id="research-id")

    assert result.outcome == "failed"
    assert result.captured_state["error"] == ("Search failed: GROQ_API_KEY=[REDACTED]")
    assert result.error_details.workflow_error == result.captured_state["error"]
    assert "gsk_SecretValue123" not in json.dumps(result.model_dump(mode="json"))


def test_gemini_key_in_returned_error_is_redacted(monkeypatch):
    state = _returned_state(research_id="research-id", query="Question")
    state["status"] = "failed"
    key = "AIza" + "A" * 35
    state["error"] = f"Provider error: GEMINI_API_KEY={key}"
    monkeypatch.setattr(
        "evaluation.raw_capture.run_research",
        lambda query, research_id=None, max_iterations=None: state,
    )

    result = capture_case("case-1", "Question", research_id="research-id")

    assert result.captured_state["error"] == "Provider error: GEMINI_API_KEY=[REDACTED]"
    assert key not in json.dumps(result.model_dump(mode="json"))


def test_nonsecret_runtime_metadata_is_recorded_without_credentials(monkeypatch):
    monkeypatch.setattr(
        "evaluation.raw_capture.run_research",
        lambda query, research_id=None, max_iterations=None: _returned_state(
            research_id=research_id,
            query=query,
        ),
    )
    result = capture_case("case-1", "Question", max_iterations=3)
    runtime = result.execution_metadata.runtime.model_dump(mode="json")
    encoded = json.dumps(runtime)

    assert runtime["python_version"]
    assert runtime["package_versions"]["pydantic"]
    assert runtime["model_identifier"]
    assert runtime["search_provider"]
    assert result.execution_metadata.requested_max_iterations == 3
    assert result.execution_metadata.resolved_max_iterations == 4
    assert "groq_api_key" not in encoded
    assert "tavily_api_key" not in encoded
    assert runtime["model_identifier_origin"] in {"configured", "default"}
    assert runtime["search_provider_origin"] in {"configured", "default"}


def test_execution_metadata_separates_workflow_and_capture_durations(monkeypatch):
    ticks = iter([10.0, 12.0, 15.0, 16.0])
    monkeypatch.setattr("evaluation.raw_capture.perf_counter", lambda: next(ticks))
    monkeypatch.setattr(
        "evaluation.raw_capture.run_research",
        lambda query, research_id=None, max_iterations=None: _returned_state(
            research_id=research_id,
            query=query,
        ),
    )

    result = capture_case("case-1", "Question", research_id="research-id")

    assert result.execution_metadata.workflow_duration_seconds == 3.0
    assert result.execution_metadata.capture_duration_seconds == 6.0
    assert (
        result.execution_metadata.capture_finished_at
        - result.execution_metadata.capture_started_at
    ).total_seconds() == result.execution_metadata.capture_duration_seconds


def test_batch_timestamps_surround_case_capture(monkeypatch):
    ticks = iter([0.0, 1.0, 2.0, 5.0, 6.0, 7.0])
    monkeypatch.setattr("evaluation.raw_capture.perf_counter", lambda: next(ticks))
    monkeypatch.setattr(
        "evaluation.raw_capture.run_research",
        lambda query, research_id=None, max_iterations=None: _returned_state(
            research_id=research_id,
            query=query,
        ),
    )

    raw_run = capture_run(
        [RawCaptureRequest(case_id="case-1", research_question="Question")],
        capture_id="capture-id",
    )
    case = raw_run.cases[0]

    assert raw_run.capture_started_at <= case.execution_metadata.capture_started_at
    assert case.execution_metadata.capture_finished_at <= raw_run.capture_finished_at


def test_capture_request_rejects_benchmark_labels(monkeypatch):
    called = False

    def should_not_run(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("Production boundary must not be called.")

    monkeypatch.setattr("evaluation.raw_capture.run_research", should_not_run)

    with pytest.raises(ValidationError):
        RawCaptureRequest.model_validate(
            {
                "case_id": "case-1",
                "research_question": "Question",
                "expected_status": "verified",
                "expected_claims": [],
                "expected_sources": ["https://example.org/source"],
                "evidence_relationships": [{"relation": "supports"}],
                "citation_associations": [{"citation_relevant": True}],
            }
        )

    assert not called


def test_raw_capture_cannot_be_loaded_as_scored_evaluation_run(monkeypatch):
    monkeypatch.setattr(
        "evaluation.raw_capture.run_research",
        lambda query, research_id=None, max_iterations=None: _returned_state(),
    )
    raw_run = capture_run(
        [RawCaptureRequest(case_id="case-1", research_question="Question")],
        capture_id="capture-id",
    )

    with pytest.raises(ValidationError):
        EvaluationRun.model_validate(raw_run.model_dump(mode="json"))


def test_batch_capture_preserves_case_order_and_continues_after_exception(monkeypatch):
    calls = []

    def fake_run_research(query, research_id=None, max_iterations=None):
        calls.append(query)
        if query == "first question":
            raise RuntimeError("first execution failed")
        return _returned_state(research_id=research_id, query=query)

    monkeypatch.setattr("evaluation.raw_capture.run_research", fake_run_research)

    raw_run = capture_run(
        [
            RawCaptureRequest(case_id="case-1", research_question="first question"),
            RawCaptureRequest(case_id="case-2", research_question="second question"),
        ],
        capture_id="capture-id",
        max_iterations=2,
    )

    assert calls == ["first question", "second question"]
    assert [case.case_id for case in raw_run.cases] == ["case-1", "case-2"]
    assert [case.outcome for case in raw_run.cases] == ["exception", "completed"]
    assert all(
        case.execution_metadata.requested_max_iterations == 2 for case in raw_run.cases
    )


def test_raw_capture_json_round_trip_and_writer(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "evaluation.raw_capture.run_research",
        lambda query, research_id=None, max_iterations=None: _returned_state(),
    )
    raw_run = capture_run(
        [RawCaptureRequest(case_id="case-1", research_question="Question")],
        capture_id="capture-id",
    )
    destination = tmp_path / "nested" / "raw-run.json"

    write_raw_run(raw_run, destination)
    loaded = RawWorkflowRun.model_validate_json(destination.read_text("utf-8"))

    assert loaded == raw_run
    assert json.loads(destination.read_text("utf-8"))["schema_version"] == 3
