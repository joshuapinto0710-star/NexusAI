import json
from types import SimpleNamespace

import httpx
import pytest
from pydantic import BaseModel
from tenacity import RetryError

from src import llm
from src.config import Settings
from src.provider_telemetry import (
    ProviderAttemptTransport,
    ProviderTelemetryRecordingError,
    provider_operation,
    provider_telemetry_scope,
)


class Result(BaseModel):
    value: str


def _response(value="fixture"):
    return {
        "candidates": [
            {
                "content": {"parts": [{"text": json.dumps({"value": value})}]},
                "finishReason": "STOP",
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 17,
            "candidatesTokenCount": 5,
            "totalTokenCount": 22,
        },
    }


class GeminiQueue(httpx.BaseTransport):
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def handle_request(self, request):
        self.requests.append(request)
        assert request.url.host == "generativelanguage.googleapis.com"
        status, payload = self.responses.pop(0)
        return httpx.Response(status, json=payload, request=request)


def _settings(**overrides):
    values = {
        "gemini_api_key": "fixture-gemini-key",
        "gemini_model": "gemini-fixture-model",
        "gemini_temperature": 0.2,
        "gemini_timeout_seconds": 1,
        "gemini_max_retries": 0,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _install(monkeypatch, queue, settings=None):
    original_init = ProviderAttemptTransport.__init__

    def transport_init(self, transport=None):
        original_init(self, transport or queue)

    monkeypatch.setattr(ProviderAttemptTransport, "__init__", transport_init)
    monkeypatch.setattr(llm, "get_settings", lambda: settings or _settings())


def test_settings_configure_gemini_as_the_only_llm_provider():
    settings = Settings(_env_file=None, gemini_api_key="fixture")
    assert settings.llm_configured
    assert settings.gemini_model == "gemini-3.5-flash-lite"
    assert not Settings(_env_file=None, groq_api_key="ignored").llm_configured


@pytest.mark.parametrize(
    "stage", ["supervisor", "research", "analysis", "verification", "report"]
)
def test_each_llm_stage_uses_only_gemini(monkeypatch, stage):
    queue = GeminiQueue([(200, _response(stage))])
    _install(monkeypatch, queue)
    with provider_telemetry_scope() as collector:
        result = llm.invoke_structured("system", "user", Result, stage=stage)
    telemetry = collector.snapshot()
    assert result.value == stage
    assert len(queue.requests) == 1
    generation_config = json.loads(queue.requests[0].content)["generationConfig"]
    assert generation_config["responseMimeType"] == "application/json"
    assert generation_config["responseJsonSchema"]["type"] == "object"
    assert [operation.provider for operation in telemetry.operations] == ["gemini"]
    assert telemetry.operations[0].model_id == "gemini-fixture-model"
    assert not telemetry.operations[0].fallback_used


def test_gemini_failure_never_calls_groq_or_any_secondary_provider(monkeypatch):
    queue = GeminiQueue([(401, {"error": {"message": "fixture unauthorized"}})])
    _install(monkeypatch, queue)
    with pytest.raises((httpx.HTTPStatusError, RetryError)):
        llm.invoke_structured("system", "user", Result, stage="verification")
    assert len(queue.requests) == 1
    assert queue.requests[0].url.host == "generativelanguage.googleapis.com"


def test_missing_gemini_key_is_not_replaced_by_groq_configuration(monkeypatch):
    queue = GeminiQueue([])
    _install(
        monkeypatch,
        queue,
        _settings(gemini_api_key=None, groq_api_key="must-not-be-used"),
    )
    with pytest.raises(llm.LLMConfigurationError, match="GEMINI_API_KEY"):
        llm.invoke_structured("system", "user", Result)
    assert queue.requests == []


def test_telemetry_transport_blocks_legacy_groq_operations():
    queue = GeminiQueue([])
    with (
        provider_operation(
            provider="groq",
            operation="structured_llm_invocation",
            stage="verification",
            max_attempts=1,
        ),
        httpx.Client(transport=ProviderAttemptTransport(queue)) as client,
        pytest.raises(ProviderTelemetryRecordingError),
    ):
        client.get("https://api.groq.com/")
    assert queue.requests == []
