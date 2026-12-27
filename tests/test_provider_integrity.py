import json
import logging
from types import SimpleNamespace

import httpx
import pytest
from pydantic import BaseModel, ValidationError
from tenacity import RetryError, wait_none

import src.llm as llm_module
import tools.search as search_module
from agents import analysis_agent, verification_agent
from agents import supervisor as supervisor_agent
from agents.supervisor import ResearchPlan
from agents.verification_agent import _VerificationResponse
from graph.state import AnalysisOutput, Finding, ReportOutput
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

_MODEL = "gemini-fixture-model"
_TEST_KEY = "gsk_TEST_ONLY_NOT_A_REAL_CREDENTIAL_0123456789"


class StructuredOutput(BaseModel):
    value: str


class QueueTransport(httpx.BaseTransport):
    def __init__(self, queued_responses, requests):
        self.queued_responses = queued_responses
        self.requests = requests

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        queued = self.queued_responses.pop(0)
        status_code, payload = queued[:2]
        headers = queued[2] if len(queued) > 2 else None
        if (
            request.url.host == "generativelanguage.googleapis.com"
            and isinstance(payload, dict)
            and "choices" in payload
        ):
            choice = payload.get("choices", [{}])[0]
            message = choice.get("message", {})
            text = message.get("content") if isinstance(message, dict) else None
            usage = payload.get("usage", {})
            payload = {
                "candidates": [
                    {
                        "content": {"parts": [{"text": text}] if text else []},
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": usage.get("prompt_tokens", 1),
                    "candidatesTokenCount": usage.get("completion_tokens", 1),
                    "totalTokenCount": usage.get("total_tokens", 2),
                },
            }
        return httpx.Response(
            status_code,
            json=payload,
            headers=headers,
            request=request,
        )


def _gemini_success(value="parsed", *, malformed=False, output=None):
    content = (
        "not-json"
        if malformed
        else json.dumps(output if output is not None else {"value": value})
    )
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
                    "content": content,
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 1,
            "completion_tokens": 1,
            "total_tokens": 2,
        },
    }


def _valid_verification_payload():
    return {
        "claims": [
            {
                "claim": "Fixture claim",
                "status": "verified",
                "source_urls": ["https://example.org/evidence"],
                "evidence_excerpt": "Exact fixture evidence.",
                "source_title": "Fixture title",
                "rationale": "The excerpt directly supports the claim.",
            }
        ],
        "unsupported_count": 0,
        "contradiction_count": 0,
        "needs_additional_research": False,
        "additional_queries": [],
    }


def _gemini_empty_text():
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
                                "arguments": '{"value":"parsed"}',
                            },
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


def _provider_error():
    return {
        "error": {
            "message": "Synthetic provider failure.",
            "type": "server_error",
            "code": "server_error",
        }
    }


def _status_error(status_code, body):
    response = httpx.Response(
        status_code,
        json=body if isinstance(body, (dict, list)) else None,
        request=httpx.Request(
            "POST",
            "https://provider.test/",
            headers={"X-Private-Diagnostic": "PRIVATE_HEADER"},
        ),
    )
    return httpx.HTTPStatusError(
        "provider failure", request=response.request, response=response
    )


def _install_gemini_mock(monkeypatch, responses, *, max_retries):
    queued_responses = list(responses)
    requests = []

    def fake_settings():
        return SimpleNamespace(
            gemini_api_key=_TEST_KEY,
            gemini_model="gemini-fixture-model",
            gemini_temperature=0.0,
            gemini_timeout_seconds=1.0,
            gemini_max_retries=max_retries,
        )

    original_init = ProviderAttemptTransport.__init__

    def transport_init(self, transport=None):
        original_init(
            self,
            transport or QueueTransport(queued_responses, requests),
        )

    monkeypatch.setattr(llm_module, "get_settings", fake_settings)
    monkeypatch.setattr(analysis_agent, "get_settings", fake_settings)
    monkeypatch.setattr(verification_agent, "get_settings", fake_settings)
    monkeypatch.setattr(ProviderAttemptTransport, "__init__", transport_init)
    monkeypatch.setattr(
        llm_module._invoke_gemini_with_retry.retry,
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


def test_actual_gemini_application_retry_limit_is_recorded_once(monkeypatch):
    requests = _install_gemini_mock(
        monkeypatch,
        [
            (500, _provider_error()),
            (500, _provider_error()),
            (200, _gemini_success()),
        ],
        max_retries=2,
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


def test_actual_gemini_nonretryable_400_is_not_retried(monkeypatch):
    requests = _install_gemini_mock(
        monkeypatch,
        [(400, _provider_error())],
        max_retries=0,
    )
    with provider_telemetry_scope() as collector, pytest.raises(httpx.HTTPStatusError):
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


def test_gemini_retry_predicate_preserves_status_connection_and_timeout_policy():
    request = httpx.Request("POST", "https://provider.test/")
    for status_code in (408, 409, 429, 500, 503):
        assert llm_module._retryable_provider_error(
            _status_error(status_code, {"error": {}})
        )
    assert not llm_module._retryable_provider_error(_status_error(400, {"error": {}}))
    for exc in (
        httpx.ConnectError("synthetic connection error", request=request),
        httpx.ReadTimeout("synthetic timeout", request=request),
        httpx.ConnectError("synthetic connection error", request=request),
    ):
        assert llm_module._retryable_provider_error(exc)
    assert not llm_module._retryable_provider_error(ValueError("invalid output"))


def test_supervisor_uses_strict_json_schema(monkeypatch):
    requests = _install_gemini_mock(
        monkeypatch,
        [
            (
                200,
                _gemini_success(
                    output={"search_queries": ["fixture"], "rationale": "test"}
                ),
            )
        ],
        max_retries=0,
    )
    monkeypatch.setattr(supervisor_agent, "get_settings", llm_module.get_settings)
    queries, rationale = supervisor_agent.supervise("fixture question")
    assert queries == ["fixture"]
    assert rationale == "test"
    body = json.loads(requests[0].content)
    assert body["generationConfig"]["responseMimeType"] == "application/json"
    schema = body["generationConfig"]["responseJsonSchema"]
    assert schema["type"] == "object"
    assert schema["required"] == ["search_queries", "rationale"]
    assert schema["additionalProperties"] is False
    assert schema["properties"]["search_queries"] == {
        "type": "array",
        "items": {"type": "string"},
    }
    assert (
        "top-level response must be an object, never an array"
        in body["system_instruction"]["parts"][0]["text"]
    )


def test_supervisor_array_response_is_rejected_without_conversion(monkeypatch):
    _install_gemini_mock(
        monkeypatch,
        [
            (
                200,
                _gemini_success(
                    output=[{"search_queries": ["fixture"], "rationale": "test"}]
                ),
            )
        ],
        max_retries=0,
    )
    with pytest.raises(llm_module.StructuredOutputValidationError) as error:
        llm_module.invoke_structured(
            "Return one JSON object.",
            "Plan a search.",
            ResearchPlan,
            stage="supervisor",
        )
    assert error.value.category == "json_array_instead_of_object"


def test_verification_uses_json_mode_without_tools_or_remote_schema(monkeypatch):
    requests = _install_gemini_mock(
        monkeypatch,
        [(200, _gemini_success(output=_valid_verification_payload()))],
        max_retries=0,
    )
    llm_module.invoke_structured(
        "system",
        "user",
        _VerificationResponse,
        stage="verification",
        method="json_mode",
    )
    body = json.loads(requests[0].content)
    assert body["generationConfig"]["responseMimeType"] == "application/json"
    schema = body["generationConfig"]["responseJsonSchema"]
    assert schema["type"] == "object"
    assert schema["properties"]["claims"]["items"]["type"] == "object"


def test_verification_request_construction_uses_supported_json_mode_parameters(
    monkeypatch,
):
    from agents.verification_agent import verify

    requests = _install_gemini_mock(
        monkeypatch,
        [(400, _provider_error())],
        max_retries=0,
    )
    monkeypatch.setattr(
        verification_agent,
        "get_settings",
        lambda: SimpleNamespace(gemini_api_key=_TEST_KEY, gemini_max_retries=0),
    )
    source = Source(
        url="https://example.org/evidence",
        title="Fixture source",
        snippet="A bounded fixture excerpt.",
        provider="fixture",
    )
    analysis = AnalysisOutput(
        executive_summary="Fixture summary.",
        key_findings=[Finding(summary="Fixture claim.", evidence=[source.url])],
    )

    result = verify("Fixture query", analysis, [source])

    assert result.execution_status == "not_adjudicated"
    assert len(requests) == 1
    request_body = json.loads(requests[0].content)
    assert _MODEL in str(requests[0].url)
    assert request_body["generationConfig"]["responseMimeType"] == "application/json"
    assert request_body["generationConfig"]["responseJsonSchema"]["type"] == "object"
    assert [message["role"] for message in request_body["contents"]] == ["user"]
    system_prompt = request_body["system_instruction"]["parts"][0]["text"].casefold()
    assert "always include additional_queries" in system_prompt
    assert "return an empty array" in system_prompt
    assert "relevant to at least one unresolved finding" in system_prompt
    for required_key in (
        "claims",
        "unsupported_count",
        "contradiction_count",
        "needs_additional_research",
        "additional_queries",
        "claim",
        "status",
        "source_urls",
        "evidence_excerpt",
        "source_title",
        "rationale",
    ):
        assert required_key in system_prompt
    for status in ("verified", "contradicted", "insufficient_evidence"):
        assert status in system_prompt
    assert "tools" not in request_body
    assert "tool_choice" not in request_body
    assert "maxOutputTokens" not in request_body["generationConfig"]


def test_provider_error_safe_message_reaches_emitted_log_output(caplog):
    caplog.set_level(logging.WARNING, logger=llm_module.__name__)
    body = {
        "error": {
            "code": "invalid_request_error",
            "type": "invalid_request_error",
            "message": "Unsupported response parameter was rejected.",
        }
    }

    llm_module._log_provider_status_error(_status_error(400, body))

    emitted = caplog.text
    assert "status=400" in emitted
    assert "exception=httpx.HTTPStatusError" in emitted
    assert "error_code=invalid_request_error" in emitted
    assert "error_type=invalid_request_error" in emitted
    assert "error_message=Unsupported response parameter was rejected." in emitted
    assert "detail_status=message_logged_sanitized" in emitted


@pytest.mark.parametrize(
    ("content", "category", "location"),
    [
        ("", "empty_response", None),
        ("I cannot provide that response.", "refusal", None),
        ("Provider response unavailable.", "non_json_response", None),
        ("{malformed", "malformed_json", None),
        ("[]", "json_array_instead_of_object", None),
        ("{}", "missing_required_fields", "claims"),
        (
            json.dumps({**_valid_verification_payload(), "claims": "invalid"}),
            "incorrect_field_types",
            "claims",
        ),
        (
            json.dumps(
                {
                    **_valid_verification_payload(),
                    "claims": [
                        {
                            **_valid_verification_payload()["claims"][0],
                            "status": "unsupported",
                        }
                    ],
                }
            ),
            "invalid_enum_values",
            "claims[0].status",
        ),
        (
            json.dumps(
                {**_valid_verification_payload(), "untrusted_private_field": "SECRET"}
            ),
            "pydantic_validation_failure",
            None,
        ),
    ],
    ids=[
        "empty",
        "refusal",
        "non-json",
        "malformed-json",
        "array",
        "missing-fields",
        "incorrect-types",
        "invalid-enum",
        "generic-pydantic",
    ],
)
def test_structured_output_rejections_are_safely_categorized(
    monkeypatch, caplog, content, category, location
):
    response = _gemini_success()
    response["choices"][0]["message"]["content"] = content
    _install_gemini_mock(monkeypatch, [(200, response)], max_retries=0)
    caplog.set_level(logging.WARNING, logger=llm_module.__name__)

    with pytest.raises(llm_module.StructuredOutputValidationError) as exc_info:
        llm_module.invoke_structured(
            "Fixture schema request.",
            "Fixture input.",
            _VerificationResponse,
            stage="verification",
            method="json_mode",
        )

    assert exc_info.value.category == category
    assert f"category={category}" in caplog.text
    if location:
        assert location in caplog.text
    assert "untrusted_private_field" not in caplog.text
    assert "SECRET" not in caplog.text


def test_verification_evidence_rejection_logs_only_safe_locations(monkeypatch, caplog):
    from agents.verification_agent import verify

    payload = _valid_verification_payload()
    payload["claims"][0]["evidence_excerpt"] = "SECRET_UNMATCHED_EVIDENCE"
    response = _gemini_success(output=payload)
    _install_gemini_mock(monkeypatch, [(200, response)], max_retries=0)
    monkeypatch.setattr(
        verification_agent,
        "get_settings",
        lambda: SimpleNamespace(gemini_api_key=_TEST_KEY, gemini_max_retries=0),
    )
    source = Source(
        url="https://example.org/evidence",
        title="Fixture title",
        snippet="Different safe fixture text.",
        provider="fixture",
    )
    analysis = AnalysisOutput(
        executive_summary="Fixture.",
        key_findings=[Finding(summary="Fixture claim", evidence=[source.url])],
    )
    caplog.set_level(logging.WARNING, logger=verification_agent.__name__)

    result = verify("Fixture query", analysis, [source])

    assert result.execution_status == "completed"
    assert result.claims[0].status == "insufficient_evidence"
    assert "category=evidence_integrity_validation_failure" in caplog.text
    assert "findings[0].evidence_excerpt" in caplog.text
    assert "SECRET_UNMATCHED_EVIDENCE" not in caplog.text


@pytest.mark.parametrize(
    ("body", "detail_status"),
    [
        (None, "body_unavailable_or_non_object"),
        ({}, "error_object_missing"),
        ({"error": "malformed"}, "error_object_non_object"),
        ({"error": {"message": 17}}, "message_missing_or_non_text"),
        (
            {"error": {"message": "x" * 17_000}},
            "message_not_logged_by_sanitizer",
        ),
    ],
)
def test_provider_error_log_reports_only_safe_message_availability_state(
    caplog, body, detail_status
):
    caplog.set_level(logging.WARNING, logger=llm_module.__name__)

    llm_module._log_provider_status_error(_status_error(400, body))

    assert f"detail_status={detail_status}" in caplog.text
    assert "x" * 301 not in caplog.text


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {
            "claims": [],
            "unsupported_count": 0,
            "contradiction_count": 0,
            "needs_additional_research": False,
            "additional_queries": [],
            "unexpected": True,
        },
        {
            "claims": [
                {
                    "claim": "Fixture claim",
                    "status": "unsupported",
                    "source_urls": [],
                    "evidence_excerpt": "",
                    "source_title": "",
                    "rationale": "Insufficient.",
                }
            ],
            "unsupported_count": 1,
            "contradiction_count": 0,
            "needs_additional_research": False,
            "additional_queries": [],
        },
    ],
)
def test_verification_response_rejects_missing_extra_and_invalid_status(payload):
    with pytest.raises(ValidationError):
        _VerificationResponse.model_validate(payload)


def test_verification_response_accepts_valid_exact_evidence():
    result = _VerificationResponse.model_validate(
        {
            "claims": [
                {
                    "claim": "Battery storage increases grid reliability.",
                    "status": "verified",
                    "source_urls": ["https://example.org/report"],
                    "evidence_excerpt": "Battery storage increases grid reliability",
                    "source_title": "Example Report",
                    "rationale": "The supplied excerpt directly supports the claim.",
                }
            ],
            "unsupported_count": 0,
            "contradiction_count": 0,
            "needs_additional_research": False,
            "additional_queries": [],
        }
    )
    assert result.claims[0].source_urls == ["https://example.org/report"]


def test_verification_response_accepts_claims_without_recomputed_summaries():
    result = _VerificationResponse.model_validate(
        {"claims": _valid_verification_payload()["claims"]}
    )

    assert len(result.claims) == 1
    assert result.unsupported_count == 0
    assert result.contradiction_count == 0
    assert result.needs_additional_research is False
    assert result.additional_queries == []


def test_verification_json_mode_live_path_validates_and_preserves_exact_evidence(
    monkeypatch,
):
    from agents.verification_agent import verify

    payload = {
        "claims": [
            {
                "claim": "Battery storage increases grid reliability.",
                "status": "verified",
                "source_urls": ["https://example.org/report"],
                "evidence_excerpt": "Battery storage increases grid reliability",
                "source_title": "Example Report",
                "rationale": "The supplied excerpt directly supports the claim.",
            }
        ]
    }
    requests = _install_gemini_mock(
        monkeypatch,
        [(429, _provider_error()), (200, _gemini_success(output=payload))],
        max_retries=1,
    )
    source = Source(
        url="https://example.org/report",
        title="Example Report",
        snippet="Battery storage increases grid reliability and lowers peak demand.",
        provider="fixture",
    )
    analysis = AnalysisOutput(
        executive_summary="Fixture",
        key_findings=[
            Finding(summary=payload["claims"][0]["claim"], evidence=[source.url])
        ],
    )
    result = verify("battery storage", analysis, [source])
    assert len(requests) == 2
    assert result.execution_status == "completed"
    assert result.claims[0].status == "verified"
    assert result.claims[0].source_urls == [source.url]
    assert result.claims[0].evidence_excerpt == payload["claims"][0]["evidence_excerpt"]


def test_verification_json_mode_malformed_json_is_not_adjudicated(monkeypatch):
    from agents.verification_agent import verify

    requests = _install_gemini_mock(
        monkeypatch, [(200, _gemini_success(malformed=True))], max_retries=0
    )
    source = Source(
        url="https://example.org/report",
        title="Example Report",
        snippet="Battery storage increases grid reliability.",
        provider="fixture",
    )
    result = verify(
        "battery storage",
        AnalysisOutput(
            executive_summary="Fixture",
            key_findings=[
                Finding(
                    summary="Battery storage increases grid reliability.",
                    evidence=[source.url],
                )
            ],
        ),
        [source],
    )
    assert len(requests) == 1
    assert result.execution_status == "not_adjudicated"
    assert result.failure_category == "invalid_response"
    assert (
        result.follow_up_query_diagnostics.response_status
        == "structured_response_failure"
    )


def test_analysis_uses_json_object_mode_without_schema_or_tools(monkeypatch):
    payload = {
        "executive_summary": "Summary from the supplied evidence.",
        "key_findings": [
            {
                "summary": "Finding one.",
                "evidence": [
                    "https://example.org/first",
                    "https://example.org/second",
                    "https://example.org/first",
                    "https://fabricated.example/source",
                ],
            },
            {
                "summary": "Finding two.",
                "evidence": ["https://example.org/second"],
            },
        ],
        "similarities": ["Shared theme."],
        "differences": ["Different approach."],
        "conflicts": [],
        "limitations": ["Snippet coverage is limited."],
    }
    requests = _install_gemini_mock(
        monkeypatch,
        [(200, _gemini_success(output=payload))],
        max_retries=0,
    )
    sources = [
        Source(
            url="https://example.org/first",
            title="First source",
            snippet="Finding one is in the first excerpt.",
            provider="fixture",
        ),
        Source(
            url="https://example.org/second",
            title="Second source",
            snippet="Finding two is in the second excerpt.",
            provider="fixture",
        ),
    ]

    with provider_telemetry_scope() as collector:
        result = analysis_agent.analyze("Fixture question", sources)

    telemetry = collector.snapshot()
    request_body = json.loads(requests[0].content)
    assert request_body["generationConfig"]["responseMimeType"] == "application/json"
    assert request_body["generationConfig"]["responseJsonSchema"]["type"] == "object"
    assert "tools" not in request_body
    assert isinstance(result, AnalysisOutput)
    assert result.executive_summary == payload["executive_summary"]
    assert result.key_findings[0].evidence == [
        "https://example.org/first",
        "https://example.org/second",
    ]
    assert result.key_findings[1].evidence == ["https://example.org/second"]
    assert result.similarities == payload["similarities"]
    assert telemetry.attempts[0].outcome == "success"


@pytest.mark.parametrize(
    "payload",
    [
        _gemini_success(malformed=True),
        _gemini_success(output={"executive_summary": "Missing required arrays."}),
        _gemini_success(
            output={
                "executive_summary": 12,
                "key_findings": [],
                "similarities": [],
                "differences": [],
                "conflicts": [],
                "limitations": [],
            }
        ),
        _gemini_success(
            output={
                "executive_summary": "Summary.",
                "key_findings": [{"summary": "Finding without evidence field."}],
                "similarities": [],
                "differences": [],
                "conflicts": [],
                "limitations": [],
            }
        ),
        _gemini_success(
            output={
                "executive_summary": "   ",
                "key_findings": [],
                "similarities": [],
                "differences": [],
                "conflicts": [],
                "limitations": [],
            }
        ),
        _gemini_success(
            output={
                "executive_summary": "Summary.",
                "key_findings": [
                    {"summary": "Finding.", "evidence": "https://example.org/source"}
                ],
                "similarities": [],
                "differences": [],
                "conflicts": [],
                "limitations": [],
            }
        ),
        _gemini_success(
            output={
                "executive_summary": "Summary.",
                "key_findings": [],
                "similarities": [],
                "differences": [],
                "conflicts": [],
                "limitations": [],
                "unexpected": "field",
            }
        ),
    ],
    ids=[
        "invalid-json",
        "missing-fields",
        "invalid-summary-type",
        "missing-finding-evidence",
        "empty-summary",
        "invalid-evidence-type",
        "unexpected-field",
    ],
)
def test_analysis_json_mode_rejects_invalid_output_without_retry(monkeypatch, payload):
    requests = _install_gemini_mock(
        monkeypatch,
        [(200, payload)],
        max_retries=2,
    )

    with provider_telemetry_scope() as collector, pytest.raises(ValueError):
        analysis_agent.analyze("Fixture question", [])

    telemetry = collector.snapshot()
    assert len(requests) == len(telemetry.attempts) == 1
    assert telemetry.attempts[0].retry_scheduled is False
    assert telemetry.operations[0].exception_category == "invalid_response"


def test_analysis_empty_sources_keep_empty_evidence_and_preserve_report_boundary(
    monkeypatch,
):
    payload = {
        "executive_summary": "No source was available.",
        "key_findings": [
            {
                "summary": "A claim without support.",
                "evidence": ["https://fabricated.example/source"],
            }
        ],
        "similarities": [],
        "differences": [],
        "conflicts": [],
        "limitations": ["No evidence was retrieved."],
    }
    _install_gemini_mock(
        monkeypatch, [(200, _gemini_success(output=payload))], max_retries=0
    )

    result = analysis_agent.analyze("Fixture question", [])

    assert result.key_findings[0].evidence == []
    assert "evidence_excerpt" not in AnalysisOutput.model_fields


def test_analysis_json_mode_http_400_is_not_retried(monkeypatch):
    requests = _install_gemini_mock(
        monkeypatch,
        [
            (
                400,
                {
                    "error": {
                        "code": "json_validate_failed",
                        "type": "invalid_request_error",
                    }
                },
            )
        ],
        max_retries=2,
    )

    with provider_telemetry_scope() as collector, pytest.raises(httpx.HTTPStatusError):
        analysis_agent.analyze("Fixture question", [])

    telemetry = collector.snapshot()
    assert len(requests) == len(telemetry.attempts) == 1
    assert telemetry.attempts[0].http_status_code == 400
    assert telemetry.attempts[0].retry_scheduled is False


def test_analysis_json_mode_http_429_uses_bounded_application_retry(monkeypatch):
    payload = {
        "executive_summary": "Summary.",
        "key_findings": [],
        "similarities": [],
        "differences": [],
        "conflicts": [],
        "limitations": [],
    }
    requests = _install_gemini_mock(
        monkeypatch,
        [(429, _provider_error()), (200, _gemini_success(output=payload))],
        max_retries=1,
    )

    with provider_telemetry_scope() as collector:
        result = analysis_agent.analyze("Fixture question", [])

    telemetry = collector.snapshot()
    assert result.executive_summary == "Summary."
    assert len(requests) == len(telemetry.attempts) == 2
    assert [attempt.http_status_code for attempt in telemetry.attempts] == [429, 200]
    assert [attempt.retry_scheduled for attempt in telemetry.attempts] == [True, False]


def test_strict_structured_schemas_reject_empty_or_invalid_model_data():
    with pytest.raises(ValueError, match="At least one search query"):
        ResearchPlan(search_queries=[], rationale="No search planned.")

    with pytest.raises(ValueError):
        StructuredOutput.model_validate({"value": []})

    report = ReportOutput(
        title="Fixture",
        executive_summary="Summary",
        sections=[{"title": "Finding", "content": "Content"}],
        markdown="Content",
    )
    assert report.model_dump()["sections"] == [
        {"title": "Finding", "content": "Content"}
    ]


@pytest.mark.parametrize(
    ("status_code", "responses"),
    [
        (
            400,
            [(400, {"error": {"code": "invalid_request", "type": "bad_request"}})],
        ),
        (
            429,
            [
                (429, {"error": {"code": "rate_limited", "type": "quota"}}),
                (200, _gemini_success()),
            ],
        ),
    ],
)
def test_gemini_status_error_logs_only_allowlisted_fields(
    monkeypatch, caplog, status_code, responses
):
    requests = _install_gemini_mock(
        monkeypatch,
        responses,
        max_retries=1 if status_code == 429 else 0,
    )
    caplog.set_level(logging.WARNING, logger=llm_module.__name__)

    if status_code == 400:
        with pytest.raises(httpx.HTTPStatusError):
            llm_module.invoke_structured(
                "private prompt", "private input", StructuredOutput
            )
    else:
        assert (
            llm_module.invoke_structured(
                "private prompt", "private input", StructuredOutput
            ).value
            == "parsed"
        )

    record = next(
        record
        for record in caplog.records
        if record.message.startswith("Gemini API status error ")
    )
    assert record.provider == "gemini"
    assert record.http_status_code == status_code
    expected_class = "httpx.HTTPStatusError"
    assert record.exception_class == expected_class
    assert record.provider_error_code == (
        "invalid_request" if status_code == 400 else "rate_limited"
    )
    assert record.provider_error_type == (
        "bad_request" if status_code == 400 else "quota"
    )
    assert f"status={status_code}" in record.message
    assert f"exception={expected_class}" in record.message
    assert f"error_code={record.provider_error_code}" in record.message
    assert f"error_type={record.provider_error_type}" in record.message
    assert len(requests) == (1 if status_code == 400 else 2)


@pytest.mark.parametrize(
    ("body", "expected_code", "expected_type"),
    [
        ({}, None, None),
        ({"error": {"code": "valid_code"}}, "valid_code", None),
        ({"error": {"type": "valid_type"}}, None, "valid_type"),
        ({"error": {"code": "", "type": "  "}}, None, None),
        (None, None, None),
        ("malformed provider body", None, None),
        (["unexpected", "structure"], None, None),
        ({"error": "unexpected structure"}, None, None),
        ({"error": {"code": 400, "type": ["bad"]}}, None, None),
        ({"error": {"code": "c" * 101, "type": "t" * 101}}, None, None),
    ],
)
def test_gemini_error_field_extraction_rejects_invalid_values(
    caplog, body, expected_code, expected_type
):
    caplog.set_level(logging.WARNING, logger=llm_module.__name__)
    llm_module._log_provider_status_error(_status_error(400, body))

    record = caplog.records[-1]
    assert record.http_status_code == 400
    assert record.exception_class == "httpx.HTTPStatusError"
    assert getattr(record, "provider_error_code", None) == expected_code
    assert getattr(record, "provider_error_type", None) == expected_type
    assert ("error_code=" in record.message) is (expected_code is not None)
    assert ("error_type=" in record.message) is (expected_type is not None)


def test_gemini_error_diagnostic_failure_does_not_replace_original_exception(
    monkeypatch, caplog
):
    _install_gemini_mock(
        monkeypatch,
        [(400, {"error": {"code": "bad_request"}})],
        max_retries=0,
    )

    def fail_extraction(_exc):
        raise RuntimeError("diagnostic failure")

    monkeypatch.setattr(
        llm_module, "_extract_structured_provider_error_fields", fail_extraction
    )
    caplog.set_level(logging.WARNING, logger=llm_module.__name__)
    with pytest.raises(httpx.HTTPStatusError):
        llm_module.invoke_structured(
            "private prompt", "private input", StructuredOutput
        )

    assert caplog.records == []


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ({"error": {"code": "invalid_request", "type": "bad_request"}}, None),
        ({"error": {"message": "  "}}, None),
        ("malformed provider body", None),
        (None, None),
    ],
)
def test_gemini_provider_error_message_handles_missing_and_malformed_values(
    caplog, body, expected
):
    caplog.set_level(logging.WARNING, logger=llm_module.__name__)
    llm_module._log_provider_status_error(_status_error(400, body))
    record = caplog.records[-1]
    assert getattr(record, "provider_error_message", None) == expected


def test_gemini_provider_error_message_is_bounded_and_redacts_credentials_and_prompt(
    caplog,
):
    prompt = "Distinct internal project question about model selection"
    message = (
        "Invalid request. "
        + "Authorization: Bearer bearer-secret-value "
        + "api_key=gsk_PRIVATE_KEY_VALUE "
        + "request failed "
        + ("x" * 500)
    )
    body = {
        "error": {
            "code": "invalid_request",
            "type": "invalid_request_error",
            "message": message,
        },
        "private_response_body": "PRIVATE_BODY_VALUE",
    }
    caplog.set_level(logging.WARNING, logger=llm_module.__name__)

    llm_module._log_provider_status_error(
        _status_error(400, body), sensitive_values=(prompt,)
    )

    record = caplog.records[-1]
    safe_message = record.provider_error_message
    assert len(safe_message) <= 300
    assert prompt not in safe_message
    assert "bearer-secret-value" not in safe_message
    assert "gsk_PRIVATE_KEY_VALUE" not in safe_message
    assert "PRIVATE_BODY_VALUE" not in record.message
    assert "PRIVATE_BODY_VALUE" not in repr(record.__dict__)
    assert "error_code=invalid_request" in record.message
    assert "error_type=invalid_request_error" in record.message


@pytest.mark.parametrize(
    "echo",
    [
        "PRIVATE PROMPT: compare retrieval approaches with these details",
        "compare retrieval approaches",
        "retrieval approaches with these",
    ],
    ids=["exact", "prefix", "substring"],
)
def test_provider_error_prompt_echoes_are_redacted_before_truncation(caplog, echo):
    prompt = (
        "PRIVATE PROMPT: compare retrieval approaches with these details and "
        "explain limitations using exact evidence"
    )
    body = {"error": {"message": f"Invalid request: {echo}"}}
    caplog.set_level(logging.WARNING, logger=llm_module.__name__)

    llm_module._log_provider_status_error(
        _status_error(400, body), sensitive_values=(prompt,)
    )

    assert echo not in caplog.text
    assert "Invalid request" in caplog.records[-1].provider_error_message
    assert "[REDACTED REQUEST TEXT]" in caplog.records[-1].provider_error_message


def test_provider_error_prompt_overlap_preserves_unrelated_diagnostic_detail(caplog):
    prompt = "internal retrieved evidence verification context"
    message = "Invalid request: evidence excerpt format rejected; JSON mode allowed"
    caplog.set_level(logging.WARNING, logger=llm_module.__name__)

    llm_module._log_provider_status_error(
        _status_error(400, {"error": {"message": message}}),
        sensitive_values=(prompt,),
    )

    safe_message = caplog.records[-1].provider_error_message
    assert "evidence" not in safe_message.casefold()
    assert "excerpt format rejected" in safe_message
    assert "JSON mode allowed" in safe_message


def test_provider_error_redacts_basic_bearer_headers_and_token_assignments(caplog):
    credentials = (
        "Authorization: Basic dXNlcjpwYXNzd29yZA==; "
        "Proxy-Authorization: Bearer proxy-secret; "
        "X-API-Key: header-api-secret; X-Auth-Token: header-token-secret; "
        "api_key=assigned-api-secret token: assigned-token-secret; "
        "client_secret=client-secret-value; "
        "gsk_TEST_CREDENTIAL_VALUE; sk-test_secret_value; "
        "AKIA1234567890ABCDEF"
    )
    caplog.set_level(logging.WARNING, logger=llm_module.__name__)

    llm_module._log_provider_status_error(
        _status_error(400, {"error": {"message": credentials}})
    )

    for credential in (
        "dXNlcjpwYXNzd29yZA==",
        "proxy-secret",
        "header-api-secret",
        "header-token-secret",
        "assigned-api-secret",
        "assigned-token-secret",
        "client-secret-value",
        "gsk_TEST_CREDENTIAL_VALUE",
        "sk-test_secret_value",
        "AKIA1234567890ABCDEF",
    ):
        assert credential not in caplog.text


def test_oversized_provider_error_message_is_limited_without_prompt_overlap(caplog):
    caplog.set_level(logging.WARNING, logger=llm_module.__name__)
    message = "z" * 500

    llm_module._log_provider_status_error(
        _status_error(400, {"error": {"message": message}}),
        sensitive_values=("Distinct research prompt text.",),
    )

    record = caplog.records[-1]
    assert len(record.provider_error_message) <= 300
    assert record.provider_error_message.endswith("…")


def test_sanitization_failure_does_not_mask_provider_exception(monkeypatch, caplog):
    _install_gemini_mock(
        monkeypatch,
        [(400, {"error": {"message": "PRIVATE_PROVIDER_DETAIL"}})],
        max_retries=0,
    )

    def fail_sanitization(*args, **kwargs):
        raise RuntimeError("sanitization failed")

    monkeypatch.setattr(
        llm_module, "_sanitize_provider_error_message", fail_sanitization
    )
    caplog.set_level(logging.WARNING, logger=llm_module.__name__)

    with pytest.raises(httpx.HTTPStatusError):
        llm_module.invoke_structured(
            "distinct system prompt", "distinct user query", StructuredOutput
        )

    assert "PRIVATE_PROVIDER_DETAIL" not in caplog.text


def test_gemini_error_diagnostic_never_logs_sensitive_response_or_prompt_data(
    monkeypatch, caplog
):
    sensitive = {
        "error": {
            "code": "invalid_request",
            "type": "bad_request",
            "message": "PRIVATE_PROVIDER_MESSAGE",
        },
        "debug": "PRIVATE_RESPONSE_BODY",
        "credential": "PRIVATE_CREDENTIAL",
    }
    _install_gemini_mock(monkeypatch, [(400, sensitive)], max_retries=0)
    caplog.set_level(logging.WARNING, logger=llm_module.__name__)
    with pytest.raises(httpx.HTTPStatusError):
        llm_module.invoke_structured(
            "PRIVATE_PROMPT", "PRIVATE_PAYLOAD", StructuredOutput
        )

    diagnostic = next(
        record
        for record in caplog.records
        if record.message.startswith("Gemini API status error ")
    )
    assert diagnostic.provider_error_code == "invalid_request"
    assert diagnostic.provider_error_type == "bad_request"
    output = caplog.text
    for secret in (
        "PRIVATE_RESPONSE_BODY",
        "PRIVATE_CREDENTIAL",
        "PRIVATE_HEADER",
        "PRIVATE_PROMPT",
        "PRIVATE_PAYLOAD",
        _TEST_KEY,
    ):
        assert secret not in output
    assert "PRIVATE_PROVIDER_MESSAGE" not in output
    assert diagnostic.provider_error_message == "[REDACTED REQUEST TEXT]"


def test_actual_gemini_429_is_retried_then_succeeds(monkeypatch):
    requests = _install_gemini_mock(
        monkeypatch,
        [(429, _provider_error()), (200, _gemini_success("after rate limit"))],
        max_retries=1,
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


def test_actual_gemini_503_recovers_on_bounded_retry(monkeypatch):
    requests = _install_gemini_mock(
        monkeypatch,
        [(503, _provider_error()), (200, _gemini_success("recovered"))],
        max_retries=1,
    )
    with provider_telemetry_scope() as collector:
        result = llm_module.invoke_structured(
            "Return a value.", "Test input.", StructuredOutput, stage="verification"
        )

    telemetry = collector.snapshot()
    assert result.value == "recovered"
    assert len(requests) == len(telemetry.attempts) == 2
    assert [attempt.http_status_code for attempt in telemetry.attempts] == [503, 200]
    assert [attempt.retry_scheduled for attempt in telemetry.attempts] == [True, False]


def test_actual_gemini_503_exhaustion_is_bounded_and_classified(monkeypatch):
    requests = _install_gemini_mock(
        monkeypatch,
        [(503, _provider_error()) for _ in range(3)],
        max_retries=2,
    )
    with provider_telemetry_scope() as collector, pytest.raises(RetryError):
        llm_module.invoke_structured(
            "Return a value.", "Test input.", StructuredOutput, stage="verification"
        )

    telemetry = collector.snapshot()
    assert len(requests) == len(telemetry.attempts) == 3
    assert [attempt.http_status_code for attempt in telemetry.attempts] == [
        503,
        503,
        503,
    ]
    assert [attempt.retry_scheduled for attempt in telemetry.attempts] == [
        True,
        True,
        False,
    ]
    assert telemetry.operations[0].exception_category == "http_5xx"
    assert telemetry.operations[0].final_outcome == "failure"


def test_verification_records_provider_failure_separately_from_invalid_response(
    monkeypatch,
):
    requests = _install_gemini_mock(
        monkeypatch, [(503, _provider_error())], max_retries=0
    )
    source = Source(
        url="https://example.org/source",
        title="Source",
        snippet="Evidence excerpt.",
        provider="fixture",
    )
    analysis = AnalysisOutput(
        executive_summary="Synthetic analysis.",
        key_findings=[Finding(summary="A generated claim.", evidence=[source.url])],
    )

    result = verification_agent.verify("A question", analysis, [source])

    assert len(requests) == 1
    assert result.execution_status == "not_adjudicated"
    assert result.failure_category == "http_5xx"
    assert result.follow_up_query_diagnostics.response_status == "provider_failure"
    assert result.follow_up_query_diagnostics.additional_queries_field_present is None
    assert all(
        claim.adjudication_status == "not_adjudicated" for claim in result.claims
    )


def test_gemini_sdk_retry_override_cannot_retry_http_400(monkeypatch):
    requests = _install_gemini_mock(
        monkeypatch,
        [(400, _provider_error(), {"x-should-retry": "true"})],
        max_retries=10,
    )

    with provider_telemetry_scope() as collector, pytest.raises(httpx.HTTPStatusError):
        llm_module.invoke_structured(
            "Return a value.", "Test input.", StructuredOutput, stage="analysis"
        )

    telemetry = collector.snapshot()
    assert len(requests) == len(telemetry.attempts) == 1
    assert telemetry.operations[0].max_attempts == 3
    assert telemetry.attempts[0].http_status_code == 400
    assert telemetry.attempts[0].retry_scheduled is False


def test_actual_gemini_http_success_with_structured_parse_failure_is_operation_failure(
    monkeypatch,
):
    requests = _install_gemini_mock(
        monkeypatch,
        [(200, _gemini_success(malformed=True))],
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


@pytest.mark.parametrize(
    "payload",
    [
        _gemini_success(malformed=True),
        _gemini_success(output={}),
        _gemini_success(output={"value": []}),
        _gemini_success(output=""),
        _gemini_empty_text(),
    ],
    ids=["invalid-json", "missing-field", "invalid-type", "empty-output", "tool-call"],
)
def test_invalid_json_schema_output_fails_validation_without_retry(
    monkeypatch, payload
):
    requests = _install_gemini_mock(monkeypatch, [(200, payload)], max_retries=0)

    with provider_telemetry_scope() as collector, pytest.raises(ValueError):
        llm_module.invoke_structured(
            "Return a value.",
            "Test input.",
            StructuredOutput,
            stage="analysis",
        )

    telemetry = collector.snapshot()
    assert len(requests) == len(telemetry.attempts) == 1
    assert telemetry.operations[0].provider_outcome == "success"
    assert telemetry.operations[0].final_outcome == "failure"
    assert telemetry.operations[0].exception_category == "invalid_response"


def test_gemini_authentication_failure_does_not_trigger_verification_fallback(
    monkeypatch,
):
    _install_gemini_mock(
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
    assert result.execution_status == "not_adjudicated"
    assert operation.provider_outcome == "failure"
    assert operation.final_outcome == "failure"
    assert all(attempt.outcome == "failure" for attempt in telemetry.attempts)
    assert not any(attempt.fallback_used for attempt in telemetry.attempts)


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
            provider="gemini",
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
            provider="gemini",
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


def test_gemini_transport_without_active_operation_does_not_send_request():
    requests = []
    transport = ProviderAttemptTransport(
        QueueTransport([(200, _gemini_success())], requests)
    )

    with pytest.raises(ProviderTelemetryRecordingError):
        transport.handle_request(
            httpx.Request("POST", "https://generativelanguage.googleapis.com/")
        )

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
