import json
import logging
import re
from collections.abc import Mapping
from types import SimpleNamespace
from typing import Literal, TypeVar, get_args, get_origin

import httpx
from pydantic import BaseModel, ValidationError
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from src.config import get_settings
from src.provider_telemetry import (
    ProviderAttemptTransport,
    ProviderStage,
    mark_provider_retry_scheduled,
    provider_operation,
)

T = TypeVar("T", bound=BaseModel)
StructuredOutputMethod = Literal["json_mode", "json_schema"]
logger = logging.getLogger(__name__)
_PROVIDER_ERROR_FIELD_MAX_LENGTH = 100
_PROVIDER_ERROR_MESSAGE_MAX_LENGTH = 300
_SAFE_PROVIDER_ERROR_FIELD = re.compile(r"[A-Za-z0-9_.:-]+\Z")


class StructuredOutputValidationError(ValueError):
    """Safe summary of a structured response rejection; never includes output."""

    def __init__(self, category: str, locations: tuple[str, ...] = ()) -> None:
        super().__init__(f"Structured output rejected: {category}.")
        self.category = category
        self.locations = locations


def _raw_message_content(raw: object) -> str | None:
    content = getattr(raw, "content", None)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, Mapping):
                text = block.get("text")
            else:
                text = getattr(block, "text", None)
            if isinstance(text, str):
                parts.append(text)
        return "".join(parts)
    return None


def _schema_field_names(schema: type[BaseModel]) -> set[str]:
    names: set[str] = set()
    pending = [schema]
    seen: set[type[BaseModel]] = set()
    while pending:
        model = pending.pop()
        if model in seen:
            continue
        seen.add(model)
        for name, field in model.model_fields.items():
            names.add(name)
            annotation = field.annotation
            candidates = (annotation, *get_args(annotation))
            for candidate in candidates:
                origin = get_origin(candidate)
                nested = origin if isinstance(origin, type) else candidate
                if isinstance(nested, type) and issubclass(nested, BaseModel):
                    pending.append(nested)
    return names


def _safe_validation_locations(
    schema: type[BaseModel], errors: list[dict[str, object]]
) -> tuple[str, ...]:
    allowed_names = _schema_field_names(schema)
    locations = []
    for error in errors[:10]:
        parts = []
        for item in error.get("loc", ()):
            if isinstance(item, str) and item in allowed_names:
                parts.append(item)
            elif isinstance(item, int) and parts:
                parts[-1] = f"{parts[-1]}[{item}]"
        if parts:
            locations.append(".".join(parts)[:120])
    return tuple(dict.fromkeys(locations))


def _validation_failure_category(
    schema: type[BaseModel], exc: ValidationError
) -> tuple[str, tuple[str, ...]]:
    errors = exc.errors(include_url=False)
    error_types = {str(error.get("type", "")) for error in errors}
    locations = _safe_validation_locations(schema, errors)
    if "missing" in error_types:
        return "missing_required_fields", locations
    if "literal_error" in error_types or "enum" in error_types:
        return "invalid_enum_values", locations
    if any(error_type.endswith("_type") for error_type in error_types):
        return "incorrect_field_types", locations
    return "pydantic_validation_failure", locations


def _structured_output_failure(
    raw: object, schema: type[BaseModel]
) -> StructuredOutputValidationError:
    additional = getattr(raw, "additional_kwargs", {})
    metadata = getattr(raw, "response_metadata", {})
    if isinstance(additional, Mapping) and additional.get("refusal"):
        return StructuredOutputValidationError("refusal")
    if isinstance(metadata, Mapping) and metadata.get("finish_reason") in {
        "content_filter",
        "refusal",
    }:
        return StructuredOutputValidationError("refusal")

    content = _raw_message_content(raw)
    if content is None or not content.strip():
        return StructuredOutputValidationError("empty_response")
    normalized_content = content.lstrip().casefold()
    if normalized_content.startswith(
        (
            "i cannot ",
            "i can't ",
            "i can’t ",
            "i'm sorry",
            "i’m sorry",
            "i am unable to ",
        )
    ):
        return StructuredOutputValidationError("refusal")
    try:
        payload = json.loads(content)
    except (json.JSONDecodeError, TypeError):
        category = (
            "malformed_json"
            if content.lstrip().startswith(("{", "["))
            else "non_json_response"
        )
        return StructuredOutputValidationError(category)
    if isinstance(payload, list):
        return StructuredOutputValidationError("json_array_instead_of_object")
    if not isinstance(payload, dict):
        return StructuredOutputValidationError("json_non_object")
    try:
        schema.model_validate(payload)
    except ValidationError as exc:
        category, locations = _validation_failure_category(schema, exc)
        return StructuredOutputValidationError(category, locations)
    return StructuredOutputValidationError("pydantic_validation_failure")


def _log_structured_output_failure(
    stage: ProviderStage, failure: StructuredOutputValidationError
) -> None:
    locations = ",".join(failure.locations) if failure.locations else "none"
    logger.warning(
        "Structured output rejected stage=%s category=%s locations=%s",
        stage,
        failure.category,
        locations,
    )


def _sanitize_provider_error_field(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    value = value.strip()
    if (
        not value
        or len(value) > _PROVIDER_ERROR_FIELD_MAX_LENGTH
        or _SAFE_PROVIDER_ERROR_FIELD.fullmatch(value) is None
    ):
        return None
    return value


def _sanitize_provider_error_message(
    value: object, *, sensitive_values: tuple[str, ...] = ()
) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    if len(value) > 16_384:
        return None
    message = " ".join(value.split())
    message = re.sub(
        r"(?i)\b(?:authorization|proxy-authorization)\s*[:=]\s*"
        r"(?:Basic|Bearer)\s+[^\s,;}'\"]+",
        "Authorization: [REDACTED]",
        message,
    )
    message = re.sub(
        r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+", "Bearer [REDACTED]", message
    )
    message = re.sub(
        r"(?i)\b(?:gsk_[A-Za-z0-9_-]+|sk-[A-Za-z0-9_-]+|"
        r"AIza[0-9A-Za-z_-]{35}|"
        r"gh[pousr]_[A-Za-z0-9_]{20,}|AKIA[0-9A-Z]{16}|"
        r"xox[baprs]-[A-Za-z0-9-]{10,})\b",
        "[REDACTED]",
        message,
    )
    message = re.sub(
        r"(?i)\b((?:proxy-)?authorization|x-api-key|api[_-]?key|"
        r"x-auth-token|x-access-token|access[_-]?token|refresh[_-]?token|"
        r"id[_-]?token|token|secret(?:[_-]?key)?|private[_-]?key|"
        r"password|credential|client[_-]?secret|cookie|set-cookie|session)"
        r"\s*[:=]\s*['\"]?[^\s,;}'\"]+",
        r"\1=[REDACTED]",
        message,
    )
    message = re.sub(
        r"(?i)([?&](?:key|token|api[_-]?key|access[_-]?token|"
        r"client[_-]?secret|password|credential|session)=)[^&#\s]+",
        r"\1[REDACTED]",
        message,
    )
    message = _redact_request_text(message, sensitive_values)
    if len(message) > _PROVIDER_ERROR_MESSAGE_MAX_LENGTH:
        message = message[: _PROVIDER_ERROR_MESSAGE_MAX_LENGTH - 1].rstrip() + "…"
    return message


def _extract_structured_provider_error_fields(
    exc: httpx.HTTPStatusError, *, sensitive_values: tuple[str, ...] = ()
) -> dict[str, str]:
    try:
        body = exc.response.json()
    except (ValueError, TypeError):
        body = None
    if not isinstance(body, Mapping):
        return {"provider_error_detail_status": "body_unavailable_or_non_object"}
    error = body.get("error")
    if not isinstance(error, Mapping):
        detail = "error_object_missing" if error is None else "error_object_non_object"
        return {"provider_error_detail_status": detail}
    fields = {"provider_error_detail_status": "message_missing_or_non_text"}
    for name in ("code", "type"):
        value = _sanitize_provider_error_field(error.get(name))
        if value is not None:
            fields[f"provider_error_{name}"] = value
    message = _sanitize_provider_error_message(
        error.get("message"), sensitive_values=sensitive_values
    )
    if message is not None:
        fields["provider_error_message"] = message
        fields["provider_error_detail_status"] = "message_logged_sanitized"
    elif isinstance(error.get("message"), str) and error["message"].strip():
        fields["provider_error_detail_status"] = "message_not_logged_by_sanitizer"
    return fields


def _log_provider_status_error(
    exc: httpx.HTTPStatusError, *, sensitive_values: tuple[str, ...] = ()
) -> None:
    try:
        fields = _extract_structured_provider_error_fields(
            exc, sensitive_values=sensitive_values
        )
        status_code = exc.response.status_code
        parts = [
            "Gemini API status error",
            f"status={status_code}",
            "exception=httpx.HTTPStatusError",
        ]
        for field in ("code", "type", "message"):
            if f"provider_error_{field}" in fields:
                parts.append(f"error_{field}={fields[f'provider_error_{field}']}")
        parts.append(f"detail_status={fields['provider_error_detail_status']}")
        logger.warning(
            " ".join(parts),
            extra={
                "provider": "gemini",
                "http_status_code": status_code,
                "exception_class": "httpx.HTTPStatusError",
                **fields,
            },
        )
    except Exception:  # noqa: BLE001 - diagnostics cannot replace provider errors
        return


def _redact_request_text(message: str, sensitive_values: tuple[str, ...]) -> str:
    prompt_tokens = set()
    for sensitive in sensitive_values:
        prompt_tokens.update(
            match.group(0).casefold()
            for match in re.finditer(r"[^\W_]+", sensitive, flags=re.UNICODE)
        )

    def redact(match: re.Match[str]) -> str:
        token = match.group(0).casefold()
        components = token.split("_")
        overlaps_prompt = any(
            component == prompt_token
            or (
                len(component) >= 4
                and len(prompt_token) >= 4
                and (component in prompt_token or prompt_token in component)
            )
            for component in components
            for prompt_token in prompt_tokens
        )
        return "[REDACTED REQUEST TEXT]" if overlaps_prompt else match.group(0)

    return re.sub(r"[^\W_]+(?:_[^\W_]+)*", redact, message, flags=re.UNICODE)


def _retryable_provider_error(exc: BaseException) -> bool:
    if isinstance(exc, (httpx.TimeoutException, httpx.NetworkError)):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        status_code = exc.response.status_code
        return status_code in {408, 409, 429, 500, 502, 503, 504}
    return False


def _gemini_json_schema(schema: type[BaseModel]) -> dict[str, object]:
    """Inline Pydantic definitions into Gemini's supported JSON Schema subset."""
    document = schema.model_json_schema()
    definitions = document.get("$defs", {})
    allowed = {
        "type",
        "properties",
        "required",
        "items",
        "enum",
        "additionalProperties",
    }

    def normalize(value: object) -> object:
        if isinstance(value, Mapping):
            reference = value.get("$ref")
            if isinstance(reference, str) and reference.startswith("#/$defs/"):
                definition = definitions.get(reference.removeprefix("#/$defs/"))
                if not isinstance(definition, Mapping):
                    raise ValueError(
                        "Pydantic schema contains an unresolved definition."
                    )
                return normalize(definition)
            result: dict[str, object] = {}
            for name, item in value.items():
                if name == "properties" and isinstance(item, Mapping):
                    result[name] = {
                        field: normalize(spec) for field, spec in item.items()
                    }
                elif name in allowed and name != "properties":
                    result[name] = normalize(item)
            return result
        if isinstance(value, list):
            return [normalize(item) for item in value]
        return value

    normalized = normalize(document)
    if not isinstance(normalized, dict) or normalized.get("type") != "object":
        raise ValueError("Gemini structured response schema must be an object.")
    return normalized


class LLMConfigurationError(RuntimeError):
    pass


def _invoke_gemini_once(
    system_prompt: str,
    user_prompt: str,
    schema: type[T],
    method: StructuredOutputMethod,
    stage: ProviderStage,
) -> T:
    _ = method
    settings = get_settings()
    api_key = getattr(settings, "gemini_api_key", None)
    model = getattr(settings, "gemini_model", "gemini-3.5-flash-lite")
    if not api_key:
        raise LLMConfigurationError("GEMINI_API_KEY is not configured.")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    payload = {
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {
            "responseMimeType": "application/json",
            "responseJsonSchema": _gemini_json_schema(schema),
            "temperature": getattr(settings, "gemini_temperature", 0.2),
        },
    }
    timeout = getattr(settings, "gemini_timeout_seconds", 60.0)
    with httpx.Client(transport=ProviderAttemptTransport(), timeout=timeout) as client:
        response = client.post(
            url,
            headers={"x-goog-api-key": api_key},
            json=payload,
        )
        try:
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            _log_provider_status_error(
                exc, sensitive_values=(system_prompt, user_prompt)
            )
            raise
        try:
            data = response.json()
        except (ValueError, TypeError):
            failure = StructuredOutputValidationError("malformed_json")
            _log_structured_output_failure(stage, failure)
            raise failure from None
    candidates = data.get("candidates", []) if isinstance(data, dict) else []
    candidate = candidates[0] if candidates and isinstance(candidates[0], dict) else {}
    finish_reason = str(candidate.get("finishReason", "")).casefold()
    content = candidate.get("content", {})
    parts = content.get("parts", []) if isinstance(content, dict) else []
    text = "".join(
        part.get("text", "")
        for part in parts
        if isinstance(part, dict) and isinstance(part.get("text", ""), str)
    )
    raw = SimpleNamespace(
        content=text,
        additional_kwargs={"refusal": "safety" in finish_reason},
        response_metadata={
            "finish_reason": "refusal" if "safety" in finish_reason else finish_reason
        },
    )
    try:
        parsed = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        failure = _structured_output_failure(raw, schema)
        _log_structured_output_failure(stage, failure)
        raise failure from None
    if not isinstance(parsed, dict):
        failure = _structured_output_failure(raw, schema)
        _log_structured_output_failure(stage, failure)
        raise failure from None
    try:
        return schema.model_validate(parsed)
    except ValidationError as exc:
        category, locations = _validation_failure_category(schema, exc)
        failure = StructuredOutputValidationError(category, locations)
        _log_structured_output_failure(stage, failure)
        raise failure from None


@retry(
    retry=retry_if_exception(_retryable_provider_error),
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    before_sleep=mark_provider_retry_scheduled,
)
def _invoke_gemini_with_retry(
    system_prompt: str,
    user_prompt: str,
    schema: type[T],
    method: StructuredOutputMethod,
    stage: ProviderStage,
) -> T:
    return _invoke_gemini_once(system_prompt, user_prompt, schema, method, stage)


def invoke_structured(
    system_prompt: str,
    user_prompt: str,
    schema: type[T],
    *,
    stage: ProviderStage = "analysis",
    method: StructuredOutputMethod = "json_schema",
) -> T:
    settings = get_settings()
    max_attempts = min(3, max(0, settings.gemini_max_retries) + 1)
    with provider_operation(
        provider="gemini",
        operation="structured_llm_invocation",
        stage=stage,
        max_attempts=max_attempts,
        model_id=settings.gemini_model,
    ) as operation:
        if not settings.gemini_api_key:
            operation.skip("credential_unconfigured")
            raise LLMConfigurationError("GEMINI_API_KEY is not configured.")
        retrying_invoke = _invoke_gemini_with_retry.retry_with(
            stop=stop_after_attempt(max_attempts)
        )
        return retrying_invoke(system_prompt, user_prompt, schema, method, stage)
