import json
import logging
from types import SimpleNamespace

import httpx
import pytest
from groq import APIStatusError
from pydantic import BaseModel
from tenacity import RetryError, wait_none

import src.llm as llm_module
import tools.search as search_module
from agents import verification_agent
from graph.state import AnalysisOutput, Finding
from src.logging_config import configure_logging
from src.provider_telemetry import (
    ProviderAttemptTransport,
    ProviderTelemetryCollector,
    ProviderTelemetryRecordingError,
    perform_provider_request,
    provider_operation,
    provider_telemetry_scope,
)
from tools.search import SearchError, SearchTool, Source

_MODEL = "llama-3.3-70b-versatile"
_TEST_KEY = "gsk_TEST_ONLY_NOT_A_REAL_CREDENTIAL_0123456789"


class StructuredOutput(BaseModel):
    value: str


class QueueTransport(httpx.BaseTransport):
    def __init__(self, queued_responses, requests):
        self.queued_responses = queued_responses
        self.requests = requests

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        status_code, payload = self.queued_responses.pop(0)
        return httpx.Response(status_code, json=payload, request=request)


def _groq_success(value="parsed", *, malformed=False):
    arguments = "not-json" if malformed else json.dumps({"value": value})
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 1,
        "model": _MODEL,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call-test",
                            "type": "function",
                            "function": {
                                "name": "StructuredOutput",
                                "arguments": arguments,
                            },
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {
            "prompt_tokens": 1,
            "completion_tokens": 1,
            "total_tokens": 2,
        },
    }


def _provider_error():
    return {
        "error": {
            "message": "Synthetic provider failure.",
            "type": "server_error",
            "code": "server_error",
        }
    }


def _install_groq_mock(monkeypatch, responses, *, max_retries):
    queued_responses = list(responses)
    requests = []

    def fake_settings():
        return SimpleNamespace(
            groq_api_key=_TEST_KEY,
            groq_model=_MODEL,
            groq_temperature=0.0,
            groq_timeout_seconds=1.0,
            groq_max_retries=max_retries,
        )

    original_init = ProviderAttemptTransport.__init__

    def transport_init(self, transport=None):
        original_init(
            self,
            transport or QueueTransport(queued_responses, requests),
        )

    monkeypatch.setattr(llm_module, "get_settings", fake_settings)
    monkeypatch.setattr(verification_agent, "get_settings", fake_settings)
    monkeypatch.setattr(ProviderAttemptTransport, "__init__", transport_init)
    monkeypatch.setattr(
        llm_module._invoke_structured_with_retry.retry,
        "wait",
        wait_none(),
    )
    return requests


def _mock_response(
    status_code=200,
    *,
    text='<a class="result__a" href="https://example.org/">Example</a>',
    json_payload=None,
):
    request = httpx.Request("GET", "https://provider.test/")
    if json_payload is not None:
        return httpx.Response(status_code, json=json_payload, request=request)
    return httpx.Response(status_code, text=text, request=request)


def _search_tool(provider, *, tavily_key=None, brave_key=None):
    tool = SearchTool.__new__(SearchTool)
    tool.settings = SimpleNamespace(
        search_provider=provider,
        search_max_results=5,
        search_timeout_seconds=1,
        tavily_api_key=tavily_key,
        brave_search_api_key=brave_key,
    )
    return tool


def _disable_search_wait(monkeypatch):
    monkeypatch.setattr(SearchTool._search_with_retry.retry, "wait", wait_none())


def test_actual_groq_sdk_internal_and_outer_retries_are_recorded_once(monkeypatch):
    requests = _install_groq_mock(
        monkeypatch,
        [
            (500, _provider_error()),
            (500, _provider_error()),
            (200, _groq_success()),
        ],
        max_retries=1,
    )
    with provider_telemetry_scope() as collector:
        result = llm_module.invoke_structured(
            "Return a value.",
            "Test input.",
            StructuredOutput,
            stage="analysis",
        )

    telemetry = collector.snapshot()
    assert result.value == "parsed"
    assert len(requests) == 3
    assert [attempt.http_status_code for attempt in telemetry.attempts] == [
        500,
        500,
        200,
    ]
    assert [attempt.sequence for attempt in telemetry.attempts] == [1, 2, 3]
    assert [attempt.attempt_number for attempt in telemetry.attempts] == [1, 2, 3]
    assert [attempt.retry_scheduled for attempt in telemetry.attempts] == [
        True,
        True,
        False,
    ]
    assert telemetry.operations[0].final_outcome == "success"
    assert _TEST_KEY not in telemetry.model_dump_json()


def test_actual_groq_nonretryable_400_is_not_retried(monkeypatch):
    requests = _install_groq_mock(
        monkeypatch,
        [(400, _provider_error())],
        max_retries=0,
    )
    with provider_telemetry_scope() as collector, pytest.raises(APIStatusError):
        llm_module.invoke_structured(
            "Return a value.",
            "Test input.",
            StructuredOutput,
            stage="supervisor",
        )

    telemetry = collector.snapshot()
    assert len(requests) == len(telemetry.attempts) == 1
    assert telemetry.attempts[0].http_status_code == 400
    assert telemetry.attempts[0].retry_scheduled is False


def test_actual_groq_429_is_retried_then_succeeds(monkeypatch):
    requests = _install_groq_mock(
        monkeypatch,
        [(429, _provider_error()), (200, _groq_success("after rate limit"))],
        max_retries=0,
    )
    with provider_telemetry_scope() as collector:
        result = llm_module.invoke_structured(
            "Return a value.", "Test input.", StructuredOutput, stage="analysis"
        )
    telemetry = collector.snapshot()
    assert result.value == "after rate limit"
    assert len(requests) == len(telemetry.attempts) == 2
    assert [attempt.http_status_code for attempt in telemetry.attempts] == [429, 200]
    assert [attempt.retry_scheduled for attempt in telemetry.attempts] == [True, False]


def test_actual_groq_http_success_with_structured_parse_failure_is_operation_failure(
    monkeypatch,
):
    requests = _install_groq_mock(
        monkeypatch,
        [(200, _groq_success(malformed=True))],
        max_retries=0,
    )
    with provider_telemetry_scope() as collector, pytest.raises(ValueError):
        llm_module.invoke_structured(
            "Return a value.",
            "Test input.",
            StructuredOutput,
            stage="report",
        )

    telemetry = collector.snapshot()
    assert len(requests) == len(telemetry.attempts) == 1
    assert telemetry.attempts[0].outcome == "success"
    assert telemetry.operations[0].provider_outcome == "success"
    assert telemetry.operations[0].final_outcome == "failure"
    assert telemetry.operations[0].exception_category == "invalid_response"


def test_actual_groq_failure_survives_verification_fallback(monkeypatch):
    _install_groq_mock(
        monkeypatch,
        [(401, _provider_error()) for _ in range(3)],
        max_retries=0,
    )
    source = Source(
        url="https://example.org/source",
        title="Source",
        snippet="A supported excerpt for this generated claim.",
        provider="fixture",
    )
    analysis = AnalysisOutput(
        executive_summary="Synthetic analysis",
        key_findings=[Finding(summary="A generated claim", evidence=[source.url])],
    )
    with provider_telemetry_scope() as collector:
        result = verification_agent.verify("A question", analysis, [source])

    telemetry = collector.snapshot()
    operation = next(
        operation
        for operation in telemetry.operations
        if operation.stage == "verification"
    )
    assert result.claims
    assert operation.provider_outcome == "failure"
    assert operation.final_outcome == "fallback_success"
    assert all(attempt.outcome == "failure" for attempt in telemetry.attempts)
    assert all(attempt.fallback_used for attempt in telemetry.attempts)


def test_duckduckgo_first_attempt_success(monkeypatch):
    _disable_search_wait(monkeypatch)
    calls = []

    def successful_get(url, **kwargs):
        calls.append(url)
        return _mock_response()

    monkeypatch.setattr(search_module.httpx, "get", successful_get)
    with provider_telemetry_scope() as collector:
        results = _search_tool("duckduckgo").search("private query")

    telemetry = collector.snapshot()
    assert len(results) == 1
    assert len(calls) == 1
    assert len(telemetry.attempts) == 1
    assert telemetry.attempts[0].retry_scheduled is False
    assert telemetry.operations[0].provider_outcome == "success"
    assert "private query" not in telemetry.model_dump_json()


@pytest.mark.parametrize(
    "first_error",
    [
        httpx.ConnectError("synthetic connection failure"),
        httpx.ReadTimeout("synthetic timeout"),
    ],
)
def test_duckduckgo_retry_then_success_records_attempt_order(monkeypatch, first_error):
    _disable_search_wait(monkeypatch)
    calls = []

    def flaky_get(url, **kwargs):
        calls.append(url)
        if len(calls) == 1:
            raise first_error
        return _mock_response()

    monkeypatch.setattr(search_module.httpx, "get", flaky_get)
    with provider_telemetry_scope() as collector:
        results = _search_tool("duckduckgo").search("synthetic query")

    telemetry = collector.snapshot()
    assert len(results) == 1
    assert len(calls) == len(telemetry.attempts) == 2
    assert [event.sequence for event in telemetry.attempts] == [1, 2]
    assert [event.attempt_number for event in telemetry.attempts] == [1, 2]
    assert [event.outcome for event in telemetry.attempts] == ["failure", "success"]
    assert [event.retry_scheduled for event in telemetry.attempts] == [True, False]


def test_duckduckgo_all_attempts_failing_records_no_success(monkeypatch):
    _disable_search_wait(monkeypatch)
    calls = []

    def failing_get(url, **kwargs):
        calls.append(url)
        raise httpx.ConnectError("synthetic connection failure")

    monkeypatch.setattr(search_module.httpx, "get", failing_get)
    with provider_telemetry_scope() as collector, pytest.raises(RetryError):
        _search_tool("duckduckgo").search("synthetic query")

    telemetry = collector.snapshot()
    assert len(calls) == len(telemetry.attempts) == 3
    assert [event.attempt_number for event in telemetry.attempts] == [1, 2, 3]
    assert [event.retry_scheduled for event in telemetry.attempts] == [
        True,
        True,
        False,
    ]
    assert all(event.outcome == "failure" for event in telemetry.attempts)
    assert telemetry.operations[0].provider_outcome == "failure"


def test_duckduckgo_connection_failure_is_recorded_without_retry_for_other_errors(
    monkeypatch,
):
    _disable_search_wait(monkeypatch)
    calls = []

    def failing_get(url, **kwargs):
        calls.append(url)
        raise httpx.InvalidURL("synthetic invalid request")

    monkeypatch.setattr(search_module.httpx, "get", failing_get)
    with provider_telemetry_scope() as collector, pytest.raises(httpx.InvalidURL):
        _search_tool("duckduckgo").search("synthetic query")

    telemetry = collector.snapshot()
    assert len(calls) == len(telemetry.attempts) == 1
    assert telemetry.attempts[0].outcome == "failure"
    assert telemetry.attempts[0].retry_scheduled is False


def test_tavily_http_success_followed_by_parse_failure_is_not_provider_success(
    monkeypatch,
):
    _disable_search_wait(monkeypatch)
    response = _mock_response()
    response.json = lambda: (_ for _ in ()).throw(
        ValueError("gsk_TEST_ONLY_NOT_A_REAL_CREDENTIAL_0123456789")
    )
    calls = []
    monkeypatch.setattr(
        search_module.httpx,
        "post",
        lambda *args, **kwargs: calls.append((args, kwargs)) or response,
    )
    with provider_telemetry_scope() as collector, pytest.raises(ValueError):
        _search_tool("tavily", tavily_key=_TEST_KEY).search("private query")

    telemetry = collector.snapshot()
    assert len(calls) == len(telemetry.attempts) == 1
    assert telemetry.attempts[0].outcome == "success"
    assert telemetry.operations[0].provider_outcome == "success"
    assert telemetry.operations[0].final_outcome == "failure"
    assert telemetry.operations[0].exception_category == "invalid_response"
    assert _TEST_KEY not in telemetry.model_dump_json()
    assert "private query" not in telemetry.model_dump_json()


@pytest.mark.parametrize(
    ("provider", "method", "key", "payload"),
    [
        (
            "tavily",
            "post",
            "tavily_key",
            {"results": [{"url": "https://example.org/t", "content": "Evidence"}]},
        ),
        (
            "brave",
            "get",
            "brave_key",
            {"web": {"results": [{"url": "https://example.org/b", "title": "B"}]}},
        ),
    ],
)
def test_paid_search_provider_success_uses_one_attempt(
    monkeypatch,
    provider,
    method,
    key,
    payload,
):
    _disable_search_wait(monkeypatch)
    calls = []
    monkeypatch.setattr(
        search_module.httpx,
        method,
        lambda *args, **kwargs: (
            calls.append((args, kwargs)) or _mock_response(json_payload=payload)
        ),
    )
    settings = (
        {"tavily_key": _TEST_KEY} if provider == "tavily" else {"brave_key": _TEST_KEY}
    )
    with provider_telemetry_scope() as collector:
        results = _search_tool(provider, **settings).search("private query")

    telemetry = collector.snapshot()
    assert results
    assert len(calls) == len(telemetry.attempts) == 1
    assert telemetry.operations[0].provider == provider
    assert telemetry.attempts[0].outcome == "success"
    serialized = telemetry.model_dump_json()
    assert _TEST_KEY not in serialized
    assert "private query" not in serialized


@pytest.mark.parametrize(
    ("provider", "method", "key"),
    [("tavily", "post", "tavily_key"), ("brave", "get", "brave_key")],
)
def test_paid_search_http_failure_is_recorded(monkeypatch, provider, method, key):
    _disable_search_wait(monkeypatch)
    calls = []
    monkeypatch.setattr(
        search_module.httpx,
        method,
        lambda *args, **kwargs: (
            calls.append((args, kwargs))
            or _mock_response(503, json_payload=_provider_error())
        ),
    )
    settings = (
        {"tavily_key": _TEST_KEY} if provider == "tavily" else {"brave_key": _TEST_KEY}
    )
    with (
        provider_telemetry_scope() as collector,
        pytest.raises(httpx.HTTPStatusError),
    ):
        _search_tool(provider, **settings).search("private query")

    telemetry = collector.snapshot()
    assert len(calls) == len(telemetry.attempts) == 1
    assert telemetry.attempts[0].http_status_code == 503
    assert telemetry.attempts[0].outcome == "failure"
    assert telemetry.attempts[0].retry_scheduled is False
    assert telemetry.operations[0].provider_outcome == "failure"
    assert _TEST_KEY not in telemetry.model_dump_json()
    assert "private query" not in telemetry.model_dump_json()


@pytest.mark.parametrize("provider", ["tavily", "brave"])
def test_missing_paid_search_credentials_are_skipped_without_requests(
    monkeypatch,
    provider,
):
    calls = []
    monkeypatch.setattr(
        search_module.httpx,
        "get",
        lambda *args, **kwargs: calls.append((args, kwargs)),
    )
    monkeypatch.setattr(
        search_module.httpx,
        "post",
        lambda *args, **kwargs: calls.append((args, kwargs)),
    )
    with provider_telemetry_scope() as collector, pytest.raises(SearchError):
        _search_tool(provider).search("private query")

    telemetry = collector.snapshot()
    operation = telemetry.operations[0]
    assert calls == []
    assert telemetry.attempts == []
    assert telemetry.collection_status == "complete"
    assert operation.provider_outcome == "skipped"
    assert operation.skip_reason_category == "credential_unconfigured"


def test_collector_start_failure_blocks_request_and_records_incomplete(
    monkeypatch,
):
    requests = []

    def failing_start(self, operation_record):
        raise RuntimeError("synthetic collector failure")

    monkeypatch.setattr(ProviderTelemetryCollector, "start_attempt", failing_start)
    with (
        provider_telemetry_scope() as collector,
        pytest.raises(ProviderTelemetryRecordingError),
        provider_operation(
            provider="duckduckgo",
            operation="web_search",
            stage="research",
            max_attempts=1,
        ),
    ):
        perform_provider_request(lambda: requests.append("sent") or _mock_response())

    telemetry = collector.snapshot()
    assert requests == []
    assert telemetry.collection_status == "incomplete"
    assert "attempt_recording_failed" in telemetry.collection_error_categories
    assert telemetry.attempts == []
    assert telemetry.operations[0].provider_outcome == "skipped"
    assert telemetry.operations[0].skip_reason_category == "request_not_observed"


def test_operation_recording_failure_blocks_provider_request(monkeypatch):
    requests = []

    def failing_start_operation(self, **kwargs):
        raise RuntimeError("synthetic operation collector failure")

    monkeypatch.setattr(
        ProviderTelemetryCollector,
        "start_operation",
        failing_start_operation,
    )
    with (
        provider_telemetry_scope() as collector,
        pytest.raises(ProviderTelemetryRecordingError),
        provider_operation(
            provider="duckduckgo",
            operation="web_search",
            stage="research",
            max_attempts=1,
        ),
    ):
        perform_provider_request(lambda: requests.append("sent") or _mock_response())

    telemetry = collector.snapshot()
    assert requests == []
    assert telemetry.collection_status == "incomplete"
    assert "operation_recording_failed" in telemetry.collection_error_categories
    assert telemetry.operations == []
    assert telemetry.attempts == []


def test_collector_failure_after_request_keeps_prior_events_and_fails_closed(
    monkeypatch,
):
    original_finish = ProviderTelemetryCollector.finish_attempt

    def fail_report_finish(self, attempt, **kwargs):
        if attempt["stage"] == "report":
            raise RuntimeError("synthetic finish recording failure")
        original_finish(self, attempt, **kwargs)

    monkeypatch.setattr(
        ProviderTelemetryCollector,
        "finish_attempt",
        fail_report_finish,
    )
    with provider_telemetry_scope() as collector:
        with provider_operation(
            provider="duckduckgo",
            operation="web_search",
            stage="research",
            max_attempts=1,
        ):
            perform_provider_request(lambda: _mock_response())
        with provider_operation(
            provider="groq",
            operation="structured_llm_invocation",
            stage="report",
            max_attempts=1,
        ):
            response = perform_provider_request(lambda: _mock_response())

    telemetry = collector.snapshot()
    assert response.status_code == 200
    assert telemetry.collection_status == "incomplete"
    assert "attempt_recording_failed" in telemetry.collection_error_categories
    assert len(telemetry.attempts) == 1
    assert len(telemetry.operations) == 1
    assert telemetry.operations[0].provider == "duckduckgo"


def test_collector_failure_after_attempt_start_does_not_fabricate_request(
    monkeypatch,
):
    original_start = ProviderTelemetryCollector.start_attempt
    requests = []

    def fail_after_start(self, operation_record):
        original_start(self, operation_record)
        raise RuntimeError("synthetic collector failure")

    monkeypatch.setattr(
        ProviderTelemetryCollector,
        "start_attempt",
        fail_after_start,
    )
    with (
        provider_telemetry_scope() as collector,
        pytest.raises(ProviderTelemetryRecordingError),
        provider_operation(
            provider="groq",
            operation="structured_llm_invocation",
            stage="analysis",
            max_attempts=1,
        ),
    ):
        perform_provider_request(lambda: requests.append("sent") or _mock_response())

    telemetry = collector.snapshot()
    assert requests == []
    assert telemetry.collection_status == "incomplete"
    assert telemetry.attempts == []
    assert telemetry.operations[0].attempt_event_ids == []


def test_groq_transport_without_active_operation_does_not_send_request():
    requests = []
    transport = ProviderAttemptTransport(
        QueueTransport([(200, _groq_success())], requests)
    )

    with pytest.raises(ProviderTelemetryRecordingError):
        transport.handle_request(httpx.Request("POST", "https://api.groq.test/"))

    assert requests == []


def test_httpx_request_logging_does_not_expose_search_query(caplog, monkeypatch):
    query = "sensitive-search-query-not-for-logs"
    monkeypatch.setattr(
        "src.logging_config.get_settings",
        lambda: SimpleNamespace(log_level="INFO"),
    )
    configure_logging()
    caplog.set_level(logging.INFO)
    request_handler = httpx.MockTransport(
        lambda request: httpx.Response(200, request=request)
    )
    with httpx.Client(transport=request_handler) as client:
        client.get(f"https://html.duckduckgo.com/html/?q={query}")

    assert query not in caplog.text
