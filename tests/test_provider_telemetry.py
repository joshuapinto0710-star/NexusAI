from types import SimpleNamespace

import httpx
import pytest

from src.provider_telemetry import (
    ProviderAttemptTransport,
    ProviderTelemetry,
    ProviderTelemetryCollector,
    mark_provider_retry_scheduled,
    perform_provider_request,
    provider_operation,
    provider_telemetry_scope,
    record_provider_fallback,
    record_skipped_provider_fallback,
)
from tools.search import SearchTool


def test_zero_observations_do_not_collapse_collection_statuses():
    no_requests = ProviderTelemetry(
        collection_status="complete",
        operations=[],
        attempts=[],
        collection_error_categories=[],
    )
    unavailable = ProviderTelemetry(
        collection_status="unavailable",
        operations=[],
        attempts=[],
        collection_error_categories=["workflow_telemetry_missing"],
    )
    not_started = ProviderTelemetry(
        collection_status="not_started",
        operations=[],
        attempts=[],
        collection_error_categories=[],
    )

    assert no_requests.collection_status == "complete"
    assert unavailable.collection_status == "unavailable"
    assert not_started.collection_status == "not_started"
    assert no_requests != unavailable
    assert unavailable != not_started


def test_unavailable_telemetry_cannot_contain_provider_events():
    with (
        provider_telemetry_scope() as collector,
        provider_operation(
            provider="duckduckgo",
            operation="web_search",
            stage="research",
            max_attempts=1,
        ),
    ):
        perform_provider_request(lambda: httpx.Response(200))
    payload = collector.snapshot().model_dump(mode="json")
    payload["collection_status"] = "unavailable"
    payload["collection_error_categories"] = ["workflow_telemetry_missing"]

    with pytest.raises(ValueError, match="cannot contain provider observations"):
        ProviderTelemetry.model_validate(payload)


class StatusSequenceTransport(httpx.BaseTransport):
    def __init__(self, statuses: list[int]) -> None:
        self.statuses = iter(statuses)

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        return httpx.Response(next(self.statuses), request=request)


def test_http_transport_records_each_attempt_without_request_details():
    inner_transport = StatusSequenceTransport([503, 200])
    with (
        provider_telemetry_scope() as collector,
        provider_operation(
            provider="gemini",
            operation="structured_llm_invocation",
            stage="analysis",
            max_attempts=2,
        ),
        httpx.Client(transport=ProviderAttemptTransport(inner_transport)) as client,
    ):
        first = client.get("https://provider.example/private?token=secret")
        assert first.status_code == 503
        mark_provider_retry_scheduled()
        second = client.get("https://provider.example/private?token=secret")
        assert second.status_code == 200

    snapshot = collector.snapshot()
    assert snapshot.collection_status == "complete"
    assert [attempt.http_status_code for attempt in snapshot.attempts] == [503, 200]
    assert [attempt.outcome for attempt in snapshot.attempts] == ["failure", "success"]
    assert [attempt.retry_scheduled for attempt in snapshot.attempts] == [True, False]
    assert snapshot.operations[0].final_outcome == "success"
    assert "private" not in snapshot.model_dump_json()
    assert "secret" not in snapshot.model_dump_json()


def test_http_success_followed_by_response_error_is_not_a_successful_operation():
    transport = StatusSequenceTransport([200])
    with provider_telemetry_scope() as collector:
        try:
            with (
                provider_operation(
                    provider="gemini",
                    operation="structured_llm_invocation",
                    stage="report",
                    max_attempts=1,
                ),
                httpx.Client(transport=ProviderAttemptTransport(transport)) as client,
            ):
                perform_provider_request(
                    lambda: client.get("https://provider.example/")
                )
                raise ValueError("malformed structured output")
        except ValueError:
            record_provider_fallback(
                provider="gemini",
                operation="structured_llm_invocation",
                stage="report",
                reason="invalid_provider_response",
            )

    snapshot = collector.snapshot()
    operation = snapshot.operations[0]
    assert operation.provider_outcome == "success"
    assert operation.final_outcome == "fallback_success"
    assert operation.exception_category == "invalid_response"
    assert snapshot.attempts[0].outcome == "success"
    assert snapshot.attempts[0].final_outcome == "fallback_success"
    assert snapshot.attempts[0].fallback_reason_category == (
        "invalid_provider_response"
    )


def test_failure_before_request_is_recorded_without_fabricated_attempt():
    with provider_telemetry_scope() as collector:
        try:
            with provider_operation(
                provider="groq",
                operation="structured_llm_invocation",
                stage="supervisor",
                max_attempts=1,
            ):
                raise RuntimeError("configuration unavailable")
        except RuntimeError:
            pass

    snapshot = collector.snapshot()
    operation = snapshot.operations[0]
    assert operation.provider_outcome == "failure"
    assert operation.final_outcome == "failure"
    assert operation.exception_category == "unknown"
    assert snapshot.attempts == []


def test_missing_credentials_are_recorded_as_explicit_fallback():
    with provider_telemetry_scope() as collector:
        record_skipped_provider_fallback(
            provider="groq",
            operation="structured_llm_invocation",
            stage="verification",
            max_attempts=3,
            reason="credential_unconfigured",
        )

    operation = collector.snapshot().operations[0]
    assert operation.provider_outcome == "skipped"
    assert operation.final_outcome == "fallback_success"
    assert operation.skip_reason_category == "credential_unconfigured"
    assert operation.fallback_reason_category == "credential_unconfigured"


def test_fallback_is_attached_to_the_failed_provider_operation():
    with provider_telemetry_scope() as collector:
        try:
            with provider_operation(
                provider="groq",
                operation="structured_llm_invocation",
                stage="verification",
                max_attempts=1,
            ):
                raise httpx.ConnectError("network unavailable")
        except httpx.ConnectError:
            record_provider_fallback(
                provider="groq",
                operation="structured_llm_invocation",
                stage="verification",
                reason="provider_request_failed",
            )

    snapshot = collector.snapshot()
    assert snapshot.operations[0].final_outcome == "fallback_success"
    assert snapshot.operations[0].fallback_used is True
    assert snapshot.attempts == []


def test_attempt_limit_mismatch_keeps_observed_attempts_and_marks_incomplete():
    inner_transport = StatusSequenceTransport([200, 200])
    with (
        provider_telemetry_scope() as collector,
        provider_operation(
            provider="gemini",
            operation="structured_llm_invocation",
            stage="analysis",
            max_attempts=1,
        ),
        httpx.Client(transport=ProviderAttemptTransport(inner_transport)) as client,
    ):
        for _ in range(2):
            client.get("https://provider.example/")

    snapshot = collector.snapshot()
    assert snapshot.collection_status == "incomplete"
    assert "attempt_limit_exceeded" in snapshot.collection_error_categories
    assert [attempt.attempt_number for attempt in snapshot.attempts] == [1, 2]


def test_snapshot_validation_failure_retains_other_valid_operations():
    collector = ProviderTelemetryCollector()
    valid = collector.start_operation(
        provider="duckduckgo",
        operation="web_search",
        stage="research",
        max_attempts=1,
    )
    collector.finalize_operation(valid)
    invalid = collector.start_operation(
        provider="brave",
        operation="web_search",
        stage="research",
        max_attempts=1,
    )
    invalid["finished_at"] = None

    snapshot = collector.snapshot()

    assert snapshot.collection_status == "incomplete"
    assert "snapshot_validation_failed" in snapshot.collection_error_categories
    assert [operation.provider for operation in snapshot.operations] == ["duckduckgo"]


def test_search_retry_records_actual_attempts(monkeypatch):
    calls = 0

    def search_once(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise httpx.ConnectError("connection failed")
        return SimpleNamespace(
            text=('<a class="result__a" href="https://example.org/">Example</a>'),
            raise_for_status=lambda: None,
        )

    monkeypatch.setattr("tools.search.httpx.get", search_once)
    tool = SearchTool.__new__(SearchTool)
    tool.settings = SimpleNamespace(
        search_provider="duckduckgo",
        search_max_results=5,
        search_timeout_seconds=1,
        tavily_api_key=None,
        brave_search_api_key=None,
    )

    with provider_telemetry_scope() as collector:
        results = tool.search("example")

    snapshot = collector.snapshot()
    assert len(results) == 1
    assert calls == 2
    assert [attempt.outcome for attempt in snapshot.attempts] == ["failure", "success"]
    assert [attempt.retry_scheduled for attempt in snapshot.attempts] == [True, False]
