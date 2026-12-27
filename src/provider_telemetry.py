"""Structured, secret-free telemetry for outbound provider requests."""

from __future__ import annotations

import threading
from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar, Token
from datetime import UTC, datetime
from time import perf_counter
from typing import Any, Literal, Self
from uuid import uuid4

import httpx
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)
from tenacity import RetryError

ProviderName = Literal["duckduckgo", "tavily", "brave", "groq", "gemini"]
ProviderOperationName = Literal["web_search", "structured_llm_invocation"]
ProviderStage = Literal["research", "supervisor", "analysis", "verification", "report"]
AttemptOutcome = Literal["success", "failure"]
OperationOutcome = Literal["success", "failure", "skipped"]
FinalOutcome = Literal["success", "failure", "fallback_success", "skipped"]
CollectionStatus = Literal["complete", "incomplete", "unavailable", "not_started"]
ExceptionCategory = Literal[
    "timeout",
    "network_error",
    "http_4xx",
    "http_5xx",
    "http_other",
    "invalid_response",
    "provider_error",
    "configuration_error",
    "telemetry_error",
    "unknown",
]
FallbackReason = Literal[
    "credential_unconfigured",
    "provider_request_failed",
    "invalid_provider_response",
]
RetryReason = Literal[
    "rate_limit",
    "temporary_service_failure",
    "connection_error",
    "timeout",
]
CollectionErrorCategory = Literal[
    "attempt_recording_failed",
    "operation_recording_failed",
    "snapshot_validation_failed",
    "attempt_limit_exceeded",
    "workflow_telemetry_missing",
]


class ProviderAttemptEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event_id: str = Field(min_length=1)
    operation_id: str = Field(min_length=1)
    sequence: int = Field(ge=1)
    provider: ProviderName
    model_id: str | None = None
    operation: ProviderOperationName
    stage: ProviderStage
    attempt_number: int = Field(ge=1)
    max_attempts: int = Field(ge=1)
    started_at: datetime
    finished_at: datetime
    duration_ms: float = Field(ge=0)
    outcome: AttemptOutcome
    exception_category: ExceptionCategory | None = None
    http_status_code: int | None = Field(default=None, ge=100, le=599)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)
    retry_scheduled: bool
    retry_reason_category: RetryReason | None = None
    fallback_used: bool
    fallback_reason_category: FallbackReason | None = None
    fallback_attempt: bool = False
    fallback_attempt_reason_category: FallbackReason | None = None
    final_outcome: FinalOutcome

    @field_validator("started_at", "finished_at")
    @classmethod
    def require_aware_timestamps(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("Provider telemetry timestamps must include a timezone.")
        return value

    @model_validator(mode="after")
    def validate_attempt(self) -> ProviderAttemptEvent:
        if self.finished_at < self.started_at:
            raise ValueError("Attempt finish time cannot precede its start time.")
        if self.outcome == "success" and self.exception_category is not None:
            raise ValueError(
                "Successful attempts cannot include an exception category."
            )
        if self.outcome == "failure" and (
            self.exception_category is None and self.http_status_code is None
        ):
            raise ValueError("Failed attempts require a safe failure category.")
        if self.fallback_used != (self.fallback_reason_category is not None):
            raise ValueError("Fallback flag and reason must be supplied together.")
        if self.fallback_used and self.final_outcome != "fallback_success":
            raise ValueError("Fallback attempts must record fallback_success.")
        if not self.fallback_used and self.final_outcome == "fallback_success":
            raise ValueError("fallback_success requires fallback_used.")
        if self.fallback_attempt != (self.fallback_attempt_reason_category is not None):
            raise ValueError(
                "Fallback attempt flag and reason must be supplied together."
            )
        return self


class ProviderOperationRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    operation_id: str = Field(min_length=1)
    provider: ProviderName
    model_id: str | None = None
    operation: ProviderOperationName
    stage: ProviderStage
    max_attempts: int = Field(ge=1)
    started_at: datetime
    finished_at: datetime
    duration_ms: float = Field(ge=0)
    attempt_event_ids: list[str]
    provider_outcome: OperationOutcome
    final_outcome: FinalOutcome
    exception_category: ExceptionCategory | None = None
    fallback_used: bool
    fallback_reason_category: FallbackReason | None = None
    fallback_attempt: bool = False
    fallback_attempt_reason_category: FallbackReason | None = None
    skip_reason_category: (
        Literal["credential_unconfigured", "request_not_observed"] | None
    ) = None

    @field_validator("started_at", "finished_at")
    @classmethod
    def require_aware_timestamps(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("Provider telemetry timestamps must include a timezone.")
        return value

    @model_validator(mode="after")
    def validate_operation(self) -> ProviderOperationRecord:
        if self.finished_at < self.started_at:
            raise ValueError("Operation finish time cannot precede its start time.")
        if self.fallback_used != (self.fallback_reason_category is not None):
            raise ValueError("Fallback flag and reason must be supplied together.")
        if self.fallback_used and self.final_outcome != "fallback_success":
            raise ValueError("Fallback operations must record fallback_success.")
        if not self.fallback_used and self.final_outcome == "fallback_success":
            raise ValueError("fallback_success requires fallback_used.")
        if self.fallback_attempt != (self.fallback_attempt_reason_category is not None):
            raise ValueError(
                "Fallback attempt flag and reason must be supplied together."
            )
        if self.provider_outcome == "skipped":
            if self.attempt_event_ids or self.skip_reason_category is None:
                raise ValueError(
                    "Skipped operations require a reason and cannot have attempts."
                )
            if self.final_outcome not in {"skipped", "fallback_success"}:
                raise ValueError("Skipped operations have an invalid final outcome.")
        elif self.skip_reason_category is not None:
            raise ValueError("Only skipped operations can include a skip reason.")
        if (
            self.provider_outcome == "success"
            and self.final_outcome == "success"
            and self.exception_category is not None
        ):
            raise ValueError("Successful provider operations cannot have an exception.")
        if (
            self.provider_outcome == "success"
            and self.final_outcome == "failure"
            and self.exception_category is None
        ):
            raise ValueError(
                "Failed operation results after a successful request need a "
                "safe exception category."
            )
        if self.provider_outcome == "failure" and self.exception_category is None:
            raise ValueError(
                "Failed provider operations require a safe failure category."
            )
        return self


class ProviderTelemetry(BaseModel):
    """Validated observations; collection status describes accounting, not workflow."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    collection_status: CollectionStatus = Field(
        description=(
            "complete: collection finished without errors; incomplete: partial "
            "events exist or accounting failed; unavailable: no trustworthy "
            "snapshot exists; not_started: collection did not begin."
        )
    )
    operations: list[ProviderOperationRecord]
    attempts: list[ProviderAttemptEvent]
    collection_error_categories: list[CollectionErrorCategory]

    @model_validator(mode="after")
    def validate_event_links(self) -> ProviderTelemetry:
        operation_ids = [item.operation_id for item in self.operations]
        event_ids = [item.event_id for item in self.attempts]
        sequences = [item.sequence for item in self.attempts]
        if len(operation_ids) != len(set(operation_ids)):
            raise ValueError("Provider operation IDs must be unique.")
        if len(event_ids) != len(set(event_ids)):
            raise ValueError("Provider attempt event IDs must be unique.")
        if sequences != sorted(sequences) or len(sequences) != len(set(sequences)):
            raise ValueError("Provider attempts must preserve unique execution order.")
        operation_by_id = {item.operation_id: item for item in self.operations}
        attempts_by_operation: dict[str, list[ProviderAttemptEvent]] = {}
        for attempt in self.attempts:
            operation = operation_by_id.get(attempt.operation_id)
            if operation is None:
                raise ValueError("Provider attempt references an unknown operation.")
            if (
                attempt.provider != operation.provider
                or attempt.model_id != operation.model_id
                or attempt.operation != operation.operation
                or attempt.stage != operation.stage
                or attempt.max_attempts != operation.max_attempts
            ):
                raise ValueError(
                    "Provider attempt identity differs from its operation."
                )
            attempts_by_operation.setdefault(attempt.operation_id, []).append(attempt)
            if attempt.attempt_number > attempt.max_attempts and (
                self.collection_status != "incomplete"
                or "attempt_limit_exceeded" not in self.collection_error_categories
            ):
                raise ValueError(
                    "Attempts beyond the configured limit require an explicit "
                    "incomplete collection status."
                )

        for operation in self.operations:
            attempts = attempts_by_operation.get(operation.operation_id, [])
            if operation.attempt_event_ids != [item.event_id for item in attempts]:
                raise ValueError(
                    "Provider operation attempt references must match execution order."
                )
            if operation.provider_outcome == "skipped":
                continue
            if not attempts:
                if operation.provider_outcome == "failure":
                    if operation.exception_category is None:
                        raise ValueError(
                            "Failed operations without request attempts need an "
                            "exception category."
                        )
                elif operation.skip_reason_category != "request_not_observed":
                    raise ValueError(
                        "Operations with no observed requests must be explicitly marked."
                    )
                continue
            if [item.attempt_number for item in attempts] != list(
                range(1, len(attempts) + 1)
            ):
                raise ValueError("Provider attempt numbers must be sequential.")
            for index, attempt in enumerate(attempts):
                should_retry = index < len(attempts) - 1
                if attempt.retry_scheduled != should_retry:
                    raise ValueError(
                        "Retry flags must indicate whether a later attempt followed."
                    )
                if attempt.final_outcome != operation.final_outcome:
                    raise ValueError(
                        "Attempt final outcome must match its provider operation."
                    )
                if attempt.fallback_used != operation.fallback_used:
                    raise ValueError(
                        "Attempt fallback flags must match the provider operation."
                    )
                if (
                    attempt.fallback_reason_category
                    != operation.fallback_reason_category
                ):
                    raise ValueError(
                        "Attempt fallback reason must match the provider operation."
                    )
            if attempts[-1].outcome != operation.provider_outcome:
                raise ValueError(
                    "Final attempt outcome must match the provider operation outcome."
                )

        if self.collection_status in {"incomplete", "unavailable"} and (
            not self.collection_error_categories
        ):
            raise ValueError(
                "Incomplete or unavailable telemetry requires an error category."
            )
        if self.collection_status == "unavailable" and (
            self.operations or self.attempts
        ):
            raise ValueError(
                "Unavailable telemetry cannot contain provider observations."
            )
        if self.collection_status in {"complete", "not_started"} and (
            self.collection_error_categories
        ):
            raise ValueError(
                "Complete or not-started telemetry cannot have collection errors."
            )
        if self.collection_status == "not_started" and (
            self.operations or self.attempts
        ):
            raise ValueError("Not-started telemetry cannot contain operations.")
        return self


def exception_category(exc: BaseException) -> ExceptionCategory:
    if isinstance(exc, ProviderTelemetryRecordingError):
        return "telemetry_error"
    if isinstance(exc, RetryError):
        last_exception = exc.last_attempt.exception()
        if last_exception is not None:
            return exception_category(last_exception)
    if isinstance(exc, httpx.TimeoutException):
        return "timeout"
    if isinstance(exc, httpx.NetworkError):
        return "network_error"
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        if 400 <= status < 500:
            return "http_4xx"
        if status >= 500:
            return "http_5xx"
        return "http_other"
    exception_name = type(exc).__name__.lower()
    if "configuration" in exception_name:
        return "configuration_error"
    if any(
        marker in exception_name
        for marker in ("validation", "parse", "jsondecode", "decoding")
    ):
        return "invalid_response"
    module = type(exc).__module__.split(".", maxsplit=1)[0]
    if module in {"groq", "openai"}:
        return "provider_error"
    if module in {"pydantic", "pydantic_core"}:
        return "invalid_response"
    if isinstance(exc, (ValueError, TypeError)):
        return "invalid_response"
    return "unknown"


class ProviderTelemetryCollector:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._operations: list[dict[str, Any]] = []
        self._attempts: list[dict[str, Any]] = []
        self._operation_attempts: dict[str, list[dict[str, Any]]] = {}
        self._latest_operation_by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
        self._collection_errors: list[CollectionErrorCategory] = []
        self._sequence = 0
        self._status: CollectionStatus = "complete"

    def mark_collection_error(
        self,
        category: CollectionErrorCategory,
    ) -> None:
        with self._lock:
            self._status = "incomplete"
            if category not in self._collection_errors:
                self._collection_errors.append(category)

    def start_operation(
        self,
        *,
        provider: ProviderName,
        operation: ProviderOperationName,
        stage: ProviderStage,
        max_attempts: int,
        model_id: str | None = None,
    ) -> dict[str, Any]:
        now = datetime.now(UTC)
        record: dict[str, Any] = {
            "operation_id": str(uuid4()),
            "provider": provider,
            "model_id": model_id,
            "operation": operation,
            "stage": stage,
            "max_attempts": max_attempts,
            "started_at": now,
            "timer_started": perf_counter(),
            "attempt_event_ids": [],
            "provider_outcome": None,
            "final_outcome": None,
            "exception_category": None,
            "fallback_used": False,
            "fallback_reason_category": None,
            "fallback_attempt": False,
            "fallback_attempt_reason_category": None,
            "skip_reason_category": None,
        }
        with self._lock:
            self._operations.append(record)
            self._operation_attempts[record["operation_id"]] = []
            self._latest_operation_by_key[(provider, operation, stage)] = record
        return record

    def start_attempt(self, operation_record: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            attempts = self._operation_attempts[operation_record["operation_id"]]

            if len(attempts) >= operation_record["max_attempts"]:
                self.mark_collection_error("attempt_limit_exceeded")

            self._sequence += 1

            for previous in attempts:
                previous["retry_scheduled"] = True

            now = datetime.now(UTC)

            attempt: dict[str, Any] = {
                "event_id": str(uuid4()),
                "operation_id": operation_record["operation_id"],
                "sequence": self._sequence,
                "provider": operation_record["provider"],
                "model_id": operation_record.get("model_id"),
                "operation": operation_record["operation"],
                "stage": operation_record["stage"],
                "attempt_number": len(attempts) + 1,
                "max_attempts": operation_record["max_attempts"],
                "started_at": now,
                "timer_started": perf_counter(),
                "finished_at": None,
                "duration_ms": None,
                "outcome": None,
                "exception_category": None,
                "http_status_code": None,
                "input_tokens": None,
                "output_tokens": None,
                "total_tokens": None,
                "retry_scheduled": False,
                "retry_reason_category": None,
                "fallback_used": False,
                "fallback_reason_category": None,
                "fallback_attempt": operation_record["fallback_attempt"],
                "fallback_attempt_reason_category": operation_record[
                    "fallback_attempt_reason_category"
                ],
                "final_outcome": None,
            }

            attempts.append(attempt)
            operation_record["attempt_event_ids"].append(attempt["event_id"])

            return attempt

    def discard_unstarted_attempt(
        self,
        operation_record: dict[str, Any],
    ) -> None:
        try:
            with self._lock:
                attempts = self._operation_attempts[operation_record["operation_id"]]
                if attempts and attempts[-1].get("finished_at") is None:
                    attempt = attempts.pop()
                    event_id = attempt["event_id"]
                    if operation_record["attempt_event_ids"][-1] == event_id:
                        operation_record["attempt_event_ids"].pop()
        except (AttributeError, IndexError, KeyError, TypeError):
            self.mark_collection_error("attempt_recording_failed")

    def finish_attempt(
        self,
        attempt: dict[str, Any],
        *,
        outcome: AttemptOutcome,
        failure_category: ExceptionCategory | None = None,
        status_code: int | None = None,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
        total_tokens: int | None = None,
    ) -> None:
        try:
            with self._lock:
                attempt["finished_at"] = datetime.now(UTC)
                attempt["duration_ms"] = max(
                    0.0,
                    (perf_counter() - attempt.pop("timer_started")) * 1000,
                )
                attempt["outcome"] = outcome
                attempt["exception_category"] = failure_category
                attempt["http_status_code"] = status_code
                attempt["input_tokens"] = input_tokens
                attempt["output_tokens"] = output_tokens
                attempt["total_tokens"] = total_tokens
        except (AttributeError, KeyError, TypeError):
            self.mark_collection_error("attempt_recording_failed")

    def schedule_retry(
        self,
        operation_record: dict[str, Any] | None,
        reason: RetryReason | None = None,
    ) -> None:
        if operation_record is None:
            return
        try:
            with self._lock:
                attempts = self._operation_attempts[operation_record["operation_id"]]
                if attempts:
                    attempts[-1]["retry_scheduled"] = True
                    attempts[-1]["retry_reason_category"] = reason
        except (KeyError, TypeError):
            self.mark_collection_error("attempt_recording_failed")

    def finalize_operation(
        self,
        operation_record: dict[str, Any],
        *,
        exception: BaseException | None = None,
        skipped_reason: Literal["credential_unconfigured", "request_not_observed"]
        | None = None,
        fallback_reason: FallbackReason | None = None,
    ) -> None:
        try:
            with self._lock:
                attempts = self._operation_attempts[operation_record["operation_id"]]
                operation_record["finished_at"] = datetime.now(UTC)
                operation_record["duration_ms"] = max(
                    0.0,
                    (perf_counter() - operation_record.pop("timer_started")) * 1000,
                )
                if skipped_reason is not None:
                    operation_record["provider_outcome"] = "skipped"
                    operation_record["final_outcome"] = (
                        "fallback_success" if fallback_reason is not None else "skipped"
                    )
                    operation_record["skip_reason_category"] = skipped_reason
                    operation_record["exception_category"] = None
                else:
                    last_attempt = attempts[-1] if attempts else None
                    if last_attempt is None and exception is not None:
                        operation_record["provider_outcome"] = "failure"
                        operation_record["final_outcome"] = "failure"
                        operation_record["exception_category"] = exception_category(
                            exception
                        )
                    elif last_attempt is None:
                        operation_record["provider_outcome"] = "skipped"
                        operation_record["final_outcome"] = "skipped"
                        operation_record["skip_reason_category"] = (
                            "request_not_observed"
                        )
                    else:
                        operation_record["provider_outcome"] = last_attempt["outcome"]
                        operation_record["final_outcome"] = (
                            "failure"
                            if exception is not None
                            else last_attempt["outcome"]
                        )
                        operation_record["exception_category"] = (
                            exception_category(exception)
                            if exception is not None
                            else last_attempt["exception_category"]
                        )
                if fallback_reason is not None:
                    operation_record["fallback_used"] = True
                    operation_record["fallback_reason_category"] = fallback_reason
                    operation_record["final_outcome"] = "fallback_success"
                for attempt in attempts:
                    attempt["fallback_used"] = fallback_reason is not None
                    attempt["fallback_reason_category"] = fallback_reason
                    attempt["fallback_attempt"] = operation_record["fallback_attempt"]
                    attempt["fallback_attempt_reason_category"] = operation_record[
                        "fallback_attempt_reason_category"
                    ]
                    attempt["final_outcome"] = operation_record["final_outcome"]
                    attempt["retry_scheduled"] = attempt["attempt_number"] < len(
                        attempts
                    )
                    self._attempts.append(attempt)
        except (AttributeError, KeyError, TypeError):
            self.mark_collection_error("operation_recording_failed")

    def mark_fallback(
        self,
        *,
        provider: ProviderName,
        operation: ProviderOperationName,
        stage: ProviderStage,
        reason: FallbackReason,
    ) -> bool:
        key = (provider, operation, stage)
        with self._lock:
            record = self._latest_operation_by_key.get(key)
            if record is None or record.get("finished_at") is None:
                return False
            if record["final_outcome"] != "failure":
                return False
            record["fallback_used"] = True
            record["fallback_reason_category"] = reason
            record["final_outcome"] = "fallback_success"
            for attempt in self._operation_attempts[record["operation_id"]]:
                attempt["fallback_used"] = True
                attempt["fallback_reason_category"] = reason
                attempt["final_outcome"] = "fallback_success"
            return True

    def record_skipped_fallback(
        self,
        *,
        provider: ProviderName,
        operation: ProviderOperationName,
        stage: ProviderStage,
        max_attempts: int,
        reason: FallbackReason,
    ) -> None:
        record = self.start_operation(
            provider=provider,
            operation=operation,
            stage=stage,
            max_attempts=max_attempts,
        )
        self.finalize_operation(
            record,
            skipped_reason="credential_unconfigured",
            fallback_reason=reason,
        )

    def snapshot(self) -> ProviderTelemetry:
        with self._lock:
            operations = [
                {
                    key: value
                    for key, value in item.items()
                    if key
                    not in {
                        "timer_started",
                        "attempts",
                    }
                }
                for item in self._operations
            ]
            attempts = [
                {key: value for key, value in item.items() if key != "timer_started"}
                for item in sorted(self._attempts, key=lambda event: event["sequence"])
            ]
            status = self._status
            errors = list(self._collection_errors)
        try:
            return ProviderTelemetry(
                collection_status=status,
                operations=operations,
                attempts=attempts,
                collection_error_categories=errors,
            )
        except ValidationError:
            with self._lock:
                self._status = "incomplete"
                if "snapshot_validation_failed" not in self._collection_errors:
                    self._collection_errors.append("snapshot_validation_failed")
                errors = list(self._collection_errors)
            partial_operations = []
            partial_attempts = []
            operation_ids = {
                operation["operation_id"]
                for operation in operations
                if operation.get("finished_at") is not None
                and operation.get("duration_ms") is not None
                and operation.get("provider_outcome") is not None
                and operation.get("final_outcome") is not None
            }
            attempt_groups: dict[str, list[dict[str, Any]]] = {}
            for attempt in attempts:
                if (
                    attempt["operation_id"] in operation_ids
                    and attempt.get("finished_at") is not None
                    and attempt.get("duration_ms") is not None
                    and attempt.get("outcome") is not None
                ):
                    attempt_groups.setdefault(attempt["operation_id"], []).append(
                        attempt
                    )

            for operation in operations:
                operation_id = operation["operation_id"]
                if operation_id not in operation_ids:
                    continue
                group = attempt_groups.get(operation_id, [])
                candidate_operation = dict(operation)
                candidate_operation["attempt_event_ids"] = [
                    attempt["event_id"] for attempt in group
                ]
                try:
                    parsed_operation = ProviderOperationRecord.model_validate(
                        candidate_operation
                    )
                    parsed_attempts = [
                        ProviderAttemptEvent.model_validate(attempt)
                        for attempt in group
                    ]
                    candidate_operations = [*partial_operations, parsed_operation]
                    candidate_attempts = [*partial_attempts, *parsed_attempts]
                    ProviderTelemetry(
                        collection_status="incomplete",
                        operations=candidate_operations,
                        attempts=candidate_attempts,
                        collection_error_categories=errors,
                    )
                except ValidationError:
                    continue
                partial_operations.append(parsed_operation)
                partial_attempts.extend(parsed_attempts)
            return ProviderTelemetry(
                collection_status="incomplete",
                operations=partial_operations,
                attempts=partial_attempts,
                collection_error_categories=errors,
            )


_CURRENT_COLLECTOR: ContextVar[ProviderTelemetryCollector | None] = ContextVar(
    "nexusai_provider_telemetry_collector",
    default=None,
)
_CURRENT_OPERATION: ContextVar[ProviderOperationContext | None] = ContextVar(
    "nexusai_provider_telemetry_operation",
    default=None,
)
_CURRENT_REQUEST_OPERATION: ContextVar[str | None] = ContextVar(
    "nexusai_provider_telemetry_request_operation",
    default=None,
)
_LAST_TELEMETRY: ContextVar[ProviderTelemetry | None] = ContextVar(
    "nexusai_last_provider_telemetry",
    default=None,
)


@contextmanager
def provider_telemetry_scope() -> Generator[ProviderTelemetryCollector, None, None]:
    existing = _CURRENT_COLLECTOR.get()
    if existing is not None:
        yield existing
        return
    collector = ProviderTelemetryCollector()
    token: Token = _CURRENT_COLLECTOR.set(collector)
    try:
        yield collector
    finally:
        _LAST_TELEMETRY.set(collector.snapshot())
        _CURRENT_COLLECTOR.reset(token)


def current_provider_telemetry() -> ProviderTelemetryCollector | None:
    return _CURRENT_COLLECTOR.get()


def last_provider_telemetry() -> ProviderTelemetry | None:
    return _LAST_TELEMETRY.get()


def reset_last_provider_telemetry() -> None:
    _LAST_TELEMETRY.set(None)


def unavailable_provider_telemetry() -> ProviderTelemetry:
    return ProviderTelemetry(
        collection_status="unavailable",
        operations=[],
        attempts=[],
        collection_error_categories=["workflow_telemetry_missing"],
    )


class ProviderOperationContext:
    def __init__(
        self,
        *,
        provider: ProviderName,
        operation: ProviderOperationName,
        stage: ProviderStage,
        max_attempts: int,
        model_id: str | None = None,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least one.")
        self.provider = provider
        self.operation = operation
        self.stage = stage
        self.max_attempts = max_attempts
        self.model_id = model_id
        self.collector: ProviderTelemetryCollector | None = None
        self.record: dict[str, Any] | None = None
        self._scope = provider_telemetry_scope()
        self._operation_token: Token | None = None
        self._exception: BaseException | None = None
        self._skip_reason: (
            Literal["credential_unconfigured", "request_not_observed"] | None
        ) = None
        self._fallback_reason: FallbackReason | None = None
        self._fallback_attempt_reason: FallbackReason | None = None

    def __enter__(self) -> Self:
        self.collector = self._scope.__enter__()
        try:
            self.record = self.collector.start_operation(
                provider=self.provider,
                operation=self.operation,
                stage=self.stage,
                max_attempts=self.max_attempts,
                model_id=self.model_id,
            )
            self._operation_token = _CURRENT_OPERATION.set(self)
        except Exception:  # noqa: BLE001 - prevent requests without operation records
            self.collector.mark_collection_error("operation_recording_failed")
        return self

    def __exit__(self, exc_type, exc, traceback) -> bool:
        self._exception = exc
        if self.collector is not None and self.record is not None:
            self.record["fallback_attempt"] = self._fallback_attempt_reason is not None
            self.record["fallback_attempt_reason_category"] = (
                self._fallback_attempt_reason
            )
            self.collector.finalize_operation(
                self.record,
                exception=exc,
                skipped_reason=self._skip_reason,
                fallback_reason=self._fallback_reason,
            )
        if self._operation_token is not None:
            _CURRENT_OPERATION.reset(self._operation_token)
        self._scope.__exit__(exc_type, exc, traceback)
        return False

    def skip(
        self,
        reason: Literal["credential_unconfigured", "request_not_observed"],
        *,
        fallback_reason: FallbackReason | None = None,
    ) -> None:
        self._skip_reason = reason
        self._fallback_reason = fallback_reason

    def mark_fallback(self, reason: FallbackReason) -> None:
        self._fallback_reason = reason

    def mark_fallback_attempt(self, reason: FallbackReason) -> None:
        self._fallback_attempt_reason = reason

    def request(self, call: Callable[[], Any]) -> Any:
        if self.collector is None:
            raise ProviderTelemetryRecordingError("Provider telemetry is not active.")
        if self.record is None:
            self.collector.mark_collection_error("operation_recording_failed")
            raise ProviderTelemetryRecordingError(
                "Provider operation could not be recorded."
            )

        try:
            attempt = self.collector.start_attempt(self.record)
        except ProviderTelemetryRecordingError:
            raise
        except Exception as exc:
            try:
                self.collector.mark_collection_error("attempt_recording_failed")
            except Exception:  # noqa: BLE001, S110
                pass
            self.skip("request_not_observed")
            raise ProviderTelemetryRecordingError(
                "Provider attempt could not be recorded."
            ) from exc

        token = _CURRENT_REQUEST_OPERATION.set(self.record["operation_id"])
        try:
            response = call()
        except Exception as exc:
            try:
                self.collector.finish_attempt(
                    attempt,
                    outcome="failure",
                    failure_category=exception_category(exc),
                )
            except Exception:  # noqa: BLE001
                try:
                    self.collector.mark_collection_error("attempt_recording_failed")
                except Exception:  # noqa: BLE001, S110
                    pass
            raise
        finally:
            _CURRENT_REQUEST_OPERATION.reset(token)

        status_code = getattr(response, "status_code", None)
        input_tokens = None
        output_tokens = None
        total_tokens = None
        if isinstance(response, httpx.Response):
            try:
                if not response.is_stream_consumed:
                    response.read()
                payload = response.json()
                usage = payload.get("usage", payload.get("usageMetadata", {}))
                if isinstance(usage, dict):
                    input_value = usage.get(
                        "prompt_tokens", usage.get("promptTokenCount")
                    )
                    output_value = usage.get(
                        "completion_tokens", usage.get("candidatesTokenCount")
                    )
                    total_value = usage.get(
                        "total_tokens", usage.get("totalTokenCount")
                    )
                    if isinstance(input_value, int) and input_value >= 0:
                        input_tokens = input_value
                    if isinstance(output_value, int) and output_value >= 0:
                        output_tokens = output_value
                    if isinstance(total_value, int) and total_value >= 0:
                        total_tokens = total_value
            except Exception:  # noqa: BLE001, S110 - telemetry must not alter provider responses
                pass
        try:
            if isinstance(status_code, int) and status_code >= 400:
                category: ExceptionCategory = (
                    "http_4xx" if status_code < 500 else "http_5xx"
                )
                self.collector.finish_attempt(
                    attempt,
                    outcome="failure",
                    failure_category=category,
                    status_code=status_code,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    total_tokens=total_tokens,
                )
            else:
                self.collector.finish_attempt(
                    attempt,
                    outcome="success",
                    status_code=(status_code if isinstance(status_code, int) else None),
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    total_tokens=total_tokens,
                )
        except Exception:  # noqa: BLE001
            try:
                self.collector.mark_collection_error("attempt_recording_failed")
            except Exception:  # noqa: BLE001, S110
                pass

        return response


def provider_operation(
    *,
    provider: ProviderName,
    operation: ProviderOperationName,
    stage: ProviderStage,
    max_attempts: int,
    model_id: str | None = None,
) -> ProviderOperationContext:
    return ProviderOperationContext(
        provider=provider,
        operation=operation,
        stage=stage,
        max_attempts=max_attempts,
        model_id=model_id,
    )


def perform_provider_request(call: Callable[[], Any]) -> Any:
    operation = _CURRENT_OPERATION.get()
    if operation is None:
        collector = _CURRENT_COLLECTOR.get()
        if collector is not None:
            collector.mark_collection_error("operation_recording_failed")
        raise ProviderTelemetryRecordingError(
            "Provider request has no active telemetry operation."
        )
    return operation.request(call)


def _retry_reason(exc: BaseException | None) -> RetryReason | None:
    if isinstance(exc, (httpx.TimeoutException,)):
        return "timeout"
    if (
        isinstance(exc, (httpx.NetworkError,))
        or type(exc).__name__ == "APIConnectionError"
    ):
        return "connection_error"
    status_code = getattr(exc, "status_code", None)
    if isinstance(exc, httpx.HTTPStatusError):
        status_code = exc.response.status_code
    if status_code == 429:
        return "rate_limit"
    if (
        isinstance(status_code, int)
        and status_code in {408, 409}
        or (isinstance(status_code, int) and status_code >= 500)
    ):
        return "temporary_service_failure"
    return None


def mark_provider_retry_scheduled(retry_state: object | None = None) -> None:
    operation = _CURRENT_OPERATION.get()
    if operation is None or operation.collector is None or operation.record is None:
        return
    outcome = getattr(retry_state, "outcome", None)
    exception = outcome.exception() if outcome is not None else None
    operation.collector.schedule_retry(operation.record, _retry_reason(exception))


def record_skipped_provider_fallback(
    *,
    provider: ProviderName,
    operation: ProviderOperationName,
    stage: ProviderStage,
    max_attempts: int,
    reason: FallbackReason,
) -> None:
    with provider_operation(
        provider=provider,
        operation=operation,
        stage=stage,
        max_attempts=max_attempts,
    ) as current:
        current.skip("credential_unconfigured", fallback_reason=reason)


def record_provider_fallback(
    *,
    provider: ProviderName,
    operation: ProviderOperationName,
    stage: ProviderStage,
    reason: FallbackReason,
) -> bool:
    collector = _CURRENT_COLLECTOR.get()
    if collector is None:
        return False
    return collector.mark_fallback(
        provider=provider,
        operation=operation,
        stage=stage,
        reason=reason,
    )


class ProviderTelemetryRecordingError(RuntimeError):
    """Raised when a provider call cannot be safely accounted for."""


def latest_provider_operation_id(
    *,
    provider: ProviderName | None = None,
    operation: ProviderOperationName | None = None,
    stage: ProviderStage | None = None,
    include_last: bool = False,
) -> str | None:
    collector = _CURRENT_COLLECTOR.get()
    if collector is not None:
        with collector._lock:
            records = reversed(collector._operations)
            for record in records:
                if provider is not None and record["provider"] != provider:
                    continue
                if operation is not None and record["operation"] != operation:
                    continue
                if stage is not None and record["stage"] != stage:
                    continue
                return record["operation_id"]
    telemetry = _LAST_TELEMETRY.get() if include_last else None
    if telemetry is not None:
        for record in reversed(telemetry.operations):
            if provider is not None and record.provider != provider:
                continue
            if operation is not None and record.operation != operation:
                continue
            if stage is not None and record.stage != stage:
                continue
            return record.operation_id
    return None


class ProviderAttemptTransport(httpx.BaseTransport):
    """HTTPX transport wrapper that records each actual LLM request attempt."""

    def __init__(self, transport: httpx.BaseTransport | None = None) -> None:
        self._transport = transport or httpx.HTTPTransport()

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        operation = _CURRENT_OPERATION.get()
        if operation is None or operation.provider != "gemini":
            collector = _CURRENT_COLLECTOR.get()
            if collector is not None:
                collector.mark_collection_error("attempt_recording_failed")
            raise ProviderTelemetryRecordingError(
                "LLM request has no active provider telemetry operation."
            )

        if (
            operation.record is not None
            and _CURRENT_REQUEST_OPERATION.get() == operation.record["operation_id"]
        ):
            return self._transport.handle_request(request)

        return operation.request(lambda: self._transport.handle_request(request))

    def close(self) -> None:
        self._transport.close()
