"""Versioned raw capture of production workflow outputs.

This module deliberately does not import benchmark definitions or evaluation
metrics. Calling ``capture_case`` or ``capture_run`` executes the real
``graph.workflow.run_research`` function; importing this module does not.
"""

import json
import math
import platform
import re
import subprocess
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime, time, timedelta
from enum import Enum
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from time import perf_counter
from typing import Any, Literal
from uuid import uuid4

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from graph.state import AnalysisOutput, ReportOutput, VerificationOutput
from graph.workflow import run_research
from src.config import get_settings
from src.provider_telemetry import (
    ProviderTelemetry,
    last_provider_telemetry,
    reset_last_provider_telemetry,
    unavailable_provider_telemetry,
)
from tools.search import Source

SettingOrigin = Literal["configured", "default", "unavailable"]
_SETTING_FIELDS = {
    "gemini_model": "model_identifier",
    "search_provider": "search_provider",
    "search_max_results": "search_max_results",
    "search_timeout_seconds": "search_timeout_seconds",
    "gemini_temperature": "gemini_temperature",
    "gemini_timeout_seconds": "gemini_timeout_seconds",
    "gemini_max_retries": "gemini_max_retries",
    "max_research_iterations": "configured_max_research_iterations",
}
_WORKFLOW_STATUSES = {
    "queued",
    "researching",
    "analyzing",
    "verifying",
    "verification_complete",
    "completed",
    "completed_with_unresolved_claims",
    "partially_completed",
    "failed",
}

_BEARER_SECRET = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{8,}")
_ASSIGNED_SECRET = re.compile(
    r"(?i)\b(?P<name>(?:gemini|groq|tavily|brave)[_-]?api[_-]?key|api[_-]?key|"
    r"access[_-]?token|refresh[_-]?token|token|secret|password|"
    r"authorization|key)(?P<separator>\s*[:=]\s*)"
    r"(?P<quote>['\"]?)(?P<value>[^\s,;'\"&]{8,})(?P=quote)"
)
_KNOWN_SECRET = re.compile(
    r"(?i)\b(?:gsk_[A-Za-z0-9_-]{8,}|tvly-[A-Za-z0-9_-]{8,}|"
    r"sk-[A-Za-z0-9_-]{8,}|AIza[0-9A-Za-z_-]{35}|BSA[A-Za-z0-9_-]{16,})\b"
)


class RawCaptureRequest(BaseModel):
    """Only case identity and the research question enter production execution."""

    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(min_length=1)
    research_question: str = Field(min_length=1)

    @field_validator("case_id", "research_question")
    @classmethod
    def require_non_whitespace_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Field must contain non-whitespace text.")
        return value


class RawExceptionDetails(BaseModel):
    model_config = ConfigDict(extra="forbid")

    exception_type: str | None = None
    exception_message: str | None = None
    workflow_error: str | None = None
    capture_error_type: str | None = None
    capture_error: str | None = None


class RawRuntimeMetadata(BaseModel):
    """Selected non-secret runtime facts; unavailable values remain null."""

    model_config = ConfigDict(extra="forbid")

    python_version: str
    python_implementation: str
    package_versions: dict[str, str | None]
    git_revision: str | None
    git_worktree_dirty: bool | None
    llm_configured: bool | None
    model_identifier: str | None
    model_identifier_origin: SettingOrigin
    search_provider: str | None
    search_provider_origin: SettingOrigin
    search_max_results: int | None
    search_timeout_seconds: float | None
    gemini_temperature: float | None
    gemini_timeout_seconds: float | None
    gemini_max_retries: int | None
    configured_max_research_iterations: int | None
    settings_origins: dict[str, SettingOrigin]

    @field_validator(
        "python_version",
        "python_implementation",
    )
    @classmethod
    def require_runtime_identifiers(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Runtime identifiers must be nonblank.")
        return value

    @model_validator(mode="after")
    def validate_settings_availability(self) -> "RawRuntimeMetadata":
        if self.settings_origins.keys() != _SETTING_FIELDS.keys():
            raise ValueError("Every recorded setting must have an explicit origin.")
        values = {
            "model_identifier": self.model_identifier,
            "search_provider": self.search_provider,
            "search_max_results": self.search_max_results,
            "search_timeout_seconds": self.search_timeout_seconds,
            "gemini_temperature": self.gemini_temperature,
            "gemini_timeout_seconds": self.gemini_timeout_seconds,
            "gemini_max_retries": self.gemini_max_retries,
            "configured_max_research_iterations": (
                self.configured_max_research_iterations
            ),
        }
        for setting, value_field in _SETTING_FIELDS.items():
            is_unavailable = self.settings_origins[setting] == "unavailable"
            if (values[value_field] is None) != is_unavailable:
                raise ValueError(
                    f"{setting} availability must match its recorded origin."
                )
        if self.llm_configured is None and any(
            origin != "unavailable" for origin in self.settings_origins.values()
        ):
            raise ValueError("Unavailable settings must have unavailable origins.")
        return self


class RawExecutionMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    requested_research_id: str
    returned_research_id: str | None
    research_id_matches: bool | None
    requested_max_iterations: int | None = Field(default=None, ge=1, le=5)
    resolved_max_iterations: int | None = Field(default=None, ge=1, le=5)
    capture_started_at: datetime
    capture_finished_at: datetime
    capture_duration_seconds: float = Field(ge=0)
    workflow_duration_seconds: float | None = Field(default=None, ge=0)
    workflow_started_at: str | None = None
    runtime: RawRuntimeMetadata | None

    @field_validator("requested_research_id", "returned_research_id")
    @classmethod
    def require_nonblank_research_ids(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("Research identifiers must contain non-whitespace text.")
        return value

    @model_validator(mode="after")
    def validate_research_id_match(self) -> "RawExecutionMetadata":
        expected = (
            None
            if self.returned_research_id is None
            else self.requested_research_id == self.returned_research_id
        )
        if self.research_id_matches != expected:
            raise ValueError(
                "research_id_matches must reflect requested and returned IDs."
            )
        if self.capture_finished_at < self.capture_started_at:
            raise ValueError("Capture finish time cannot precede capture start time.")
        if (self.runtime is None) != (self.workflow_duration_seconds is None):
            raise ValueError(
                "Workflow duration must be absent only when runtime metadata "
                "collection failed before workflow execution."
            )
        return self

    @field_validator("capture_started_at", "capture_finished_at")
    @classmethod
    def require_timezone_aware_timestamps(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("Capture timestamps must include a timezone.")
        return value

    @field_validator("capture_duration_seconds", "workflow_duration_seconds")
    @classmethod
    def require_finite_duration(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("duration_seconds must be finite.")
        return value


class RawWorkflowCase(BaseModel):
    """Faithful raw output for one case; contains no benchmark labels or scores."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    research_question: str
    outcome: Literal["completed", "failed", "incomplete", "exception", "capture_error"]
    workflow_status: str | None
    captured_state: dict[str, Any] | None
    provider_telemetry: ProviderTelemetry | None = None
    error_details: RawExceptionDetails | None
    execution_metadata: RawExecutionMetadata

    @field_validator("case_id", "research_question")
    @classmethod
    def require_nonblank_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Field must contain non-whitespace text.")
        return value

    @field_validator("captured_state")
    @classmethod
    def require_json_compatible_state(
        cls,
        value: dict[str, Any] | None,
    ) -> dict[str, Any] | None:
        if value is not None:
            _validate_json_tree(value)
        return value

    @model_validator(mode="after")
    def validate_outcome_and_state(self) -> "RawWorkflowCase":
        state = self.captured_state
        errors = self.error_details

        if self.outcome in {"exception", "capture_error"}:
            if state is not None:
                raise ValueError(
                    "Exception and capture-error records cannot contain partial state."
                )
            if errors is None:
                raise ValueError("Failure outcomes require error details.")
            if self.outcome == "exception":
                if (
                    not errors.exception_type
                    or errors.exception_message is None
                    or errors.workflow_error is not None
                    or errors.capture_error_type is not None
                    or errors.capture_error is not None
                    or self.workflow_status is not None
                    or self.execution_metadata.returned_research_id is not None
                    or self.execution_metadata.research_id_matches is not None
                ):
                    raise ValueError(
                        "Exception outcomes require only exception details."
                    )
            elif (
                not errors.capture_error_type
                or errors.capture_error is None
                or errors.exception_type is not None
                or errors.exception_message is not None
            ):
                raise ValueError(
                    "Capture-error outcomes require capture error details."
                )
            if self.execution_metadata.runtime is None and (
                self.outcome != "capture_error"
                or self.execution_metadata.returned_research_id is not None
                or self.workflow_status is not None
                or errors.workflow_error is not None
            ):
                raise ValueError(
                    "Missing runtime metadata is valid only for a pre-workflow "
                    "capture error."
                )
            return self

        if state is None:
            raise ValueError("Returned workflow outcomes require captured state.")
        if self.workflow_status is not None and (
            self.workflow_status not in _WORKFLOW_STATUSES
        ):
            raise ValueError("Unknown workflow status in returned state.")
        if state.get("status") != self.workflow_status:
            raise ValueError("workflow_status must match captured_state.status.")
        state_telemetry = state.get("provider_telemetry")
        if state_telemetry is not None:
            parsed_telemetry = ProviderTelemetry.model_validate(state_telemetry)
            if parsed_telemetry != self.provider_telemetry:
                raise ValueError(
                    "Case telemetry must match the workflow's serialized telemetry."
                )
        elif self.provider_telemetry is not None:
            raise ValueError(
                "Case telemetry cannot be present when captured state omits it."
            )
        if "query" in state and state["query"] != self.research_question:
            raise ValueError("Captured workflow query must match the request.")

        returned_id = state.get("research_id")
        if returned_id is not None and (
            not isinstance(returned_id, str) or not returned_id.strip()
        ):
            raise ValueError("Captured research_id must be nonblank text when present.")
        if returned_id != self.execution_metadata.returned_research_id:
            raise ValueError("Returned research ID metadata must match captured_state.")
        expected_id_match = (
            None
            if returned_id is None
            else returned_id == self.execution_metadata.requested_research_id
        )
        if self.execution_metadata.research_id_matches != expected_id_match:
            raise ValueError("Research ID mismatch flag is inconsistent.")
        resolved_iterations = state.get("max_research_iterations")
        if resolved_iterations is not None and (
            isinstance(resolved_iterations, bool)
            or not isinstance(resolved_iterations, int)
            or not 1 <= resolved_iterations <= 5
        ):
            raise ValueError("Resolved iteration count is invalid.")
        if resolved_iterations != self.execution_metadata.resolved_max_iterations:
            raise ValueError("Resolved iteration metadata must match captured_state.")
        started_at = state.get("started_at")
        if started_at != self.execution_metadata.workflow_started_at:
            raise ValueError(
                "Workflow start timestamp metadata must match captured_state."
            )

        state_error = state.get("error")
        if state_error is not None and not isinstance(state_error, str):
            raise ValueError("Captured workflow error must be text or null.")
        if state_error is None:
            if errors is not None and errors.workflow_error is not None:
                raise ValueError("Workflow error detail is absent from captured state.")
        elif errors is None or errors.workflow_error != state_error:
            raise ValueError("Workflow error detail must match captured_state.error.")
        if errors is not None and (
            errors.exception_type is not None
            or errors.exception_message is not None
            or errors.capture_error is not None
        ):
            raise ValueError("Returned workflow states cannot contain capture errors.")

        if self.workflow_status == "failed":
            if self.outcome != "failed" or not state_error:
                raise ValueError(
                    "Failed workflow states require failed outcome and error."
                )
            return self
        if self.outcome == "failed":
            raise ValueError("Failed outcome requires workflow_status='failed'.")

        outputs_present = all(
            state.get(field) is not None
            for field in ("sources", "analysis", "verification", "report")
        )
        verification = state.get("verification")
        verification_status = (
            verification.get("execution_status")
            if isinstance(verification, dict)
            else getattr(verification, "execution_status", None)
        )
        verification_not_adjudicated = verification_status == "not_adjudicated"
        if self.workflow_status in {
            "completed",
            "completed_with_unresolved_claims",
        }:
            if state_error is not None:
                raise ValueError("Completed workflow states cannot contain an error.")
            if self.outcome == "completed":
                if not outputs_present:
                    raise ValueError(
                        "Completed records require sources, analysis, verification, "
                        "and report outputs."
                    )
                _validate_completed_outputs(state)
            elif outputs_present and not verification_not_adjudicated:
                raise ValueError(
                    "Complete workflow outputs cannot be classified as incomplete."
                )
        elif self.outcome == "completed":
            raise ValueError("Completed outcome requires workflow_status='completed'.")
        elif self.outcome != "incomplete":
            raise ValueError("Returned non-failed states must be incomplete.")
        return self

    @property
    def source_records(self) -> Any:
        return (
            self.captured_state.get("sources")
            if self.captured_state is not None
            else None
        )

    @property
    def verification_output(self) -> Any:
        return (
            self.captured_state.get("verification")
            if self.captured_state is not None
            else None
        )

    @property
    def verification_claims(self) -> Any:
        verification = self.verification_output
        return verification.get("claims") if isinstance(verification, dict) else None

    @property
    def report_output(self) -> Any:
        return (
            self.captured_state.get("report")
            if self.captured_state is not None
            else None
        )


class RawWorkflowRun(BaseModel):
    """Versioned raw capture document, distinct from ``EvaluationRun``."""

    model_config = ConfigDict(extra="forbid")

    record_type: Literal["nexusai_raw_workflow_capture"] = (
        "nexusai_raw_workflow_capture"
    )
    schema_version: Literal[2, 3] = 3
    capture_id: str = Field(min_length=1)
    capture_started_at: datetime
    capture_finished_at: datetime
    requested_max_iterations: int | None = Field(default=None, ge=1, le=5)
    cases: list[RawWorkflowCase] = Field(min_length=1)

    @field_validator("capture_id")
    @classmethod
    def require_nonblank_capture_id(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("capture_id must contain non-whitespace text.")
        return value

    @field_validator("capture_started_at", "capture_finished_at")
    @classmethod
    def require_timezone_aware_capture_times(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("Capture timestamps must include a timezone.")
        return value

    @model_validator(mode="after")
    def validate_unique_case_ids(self) -> "RawWorkflowRun":
        case_ids = [case.case_id for case in self.cases]
        if len(case_ids) != len(set(case_ids)):
            raise ValueError("Raw capture case IDs must be unique.")
        if any(
            case.execution_metadata.requested_max_iterations
            != self.requested_max_iterations
            for case in self.cases
        ):
            raise ValueError(
                "Per-case requested iterations must match the capture run."
            )
        if self.schema_version == 3 and any(
            case.provider_telemetry is None
            and not (
                case.outcome == "capture_error"
                and case.execution_metadata.runtime is None
                and case.execution_metadata.workflow_duration_seconds is None
            )
            for case in self.cases
        ):
            raise ValueError(
                "Schema version 3 requires provider telemetry for every case."
            )
        if self.schema_version == 3 and any(
            case.outcome == "completed"
            and case.provider_telemetry is not None
            and case.provider_telemetry.collection_status == "complete"
            and (
                not case.provider_telemetry.operations
                or not case.provider_telemetry.attempts
            )
            for case in self.cases
        ):
            raise ValueError(
                "A completed schema version 3 case requires recorded provider "
                "operations and attempts when collection is complete."
            )
        if self.capture_finished_at < self.capture_started_at:
            raise ValueError("Capture finish time cannot precede capture start time.")
        return self


def _validate_max_iterations(max_iterations: int | None) -> None:
    if max_iterations is None:
        return
    if isinstance(max_iterations, bool) or not isinstance(max_iterations, int):
        raise TypeError("max_iterations must be an integer or None.")
    if not 1 <= max_iterations <= 5:
        raise ValueError("max_iterations must be between 1 and 5.")


def _to_json_value(value: Any) -> Any:
    """Convert supported workflow values without stringifying unknown objects."""
    if isinstance(value, BaseModel):
        return _to_json_value(value.model_dump(mode="json"))
    if isinstance(value, Enum):
        return _to_json_value(value.value)
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Workflow state contains a non-finite float.")
        return value
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise TypeError("Workflow state mappings must have string keys.")
        return {key: _to_json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json_value(item) for item in value]
    raise TypeError(
        "Unsupported value in workflow state: "
        f"{type(value).__module__}.{type(value).__qualname__}"
    )


def _validate_json_tree(value: Any) -> None:
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Captured state floats must be finite.")
        return
    if isinstance(value, list):
        for item in value:
            _validate_json_tree(item)
        return
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise ValueError("Captured state object keys must be strings.")
        for item in value.values():
            _validate_json_tree(item)
        return
    raise ValueError(
        "Captured state must contain JSON-compatible values only; found "
        f"{type(value).__module__}.{type(value).__qualname__}."
    )


def _sanitize_error_message(message: str) -> str:
    """Redact common bearer and API-token forms while retaining diagnostics."""
    sanitized = _BEARER_SECRET.sub("Bearer [REDACTED]", message)
    sanitized = _ASSIGNED_SECRET.sub(
        lambda match: f"{match.group('name')}{match.group('separator')}[REDACTED]",
        sanitized,
    )
    return _KNOWN_SECRET.sub("[REDACTED]", sanitized)


def _git_metadata() -> tuple[str | None, bool | None]:
    root = Path(__file__).resolve().parents[1]
    try:
        revision_result = subprocess.run(
            ["git", "rev-parse", "--verify", "HEAD"],
            cwd=root,
            capture_output=True,
            check=False,
            text=True,
            timeout=2,
        )
        status_result = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=all"],
            cwd=root,
            capture_output=True,
            check=False,
            text=True,
            timeout=2,
        )
    except (OSError, subprocess.SubprocessError):
        return None, None

    revision = (
        revision_result.stdout.strip()
        if revision_result.returncode == 0 and revision_result.stdout.strip()
        else None
    )
    dirty = (
        bool(status_result.stdout.strip()) if status_result.returncode == 0 else None
    )
    return revision, dirty


def _runtime_metadata() -> RawRuntimeMetadata:
    distributions = (
        "langgraph",
        "langchain",
        "langchain-core",
        "pydantic",
        "pydantic-settings",
        "httpx",
        "tenacity",
    )
    package_versions: dict[str, str | None] = {}
    for distribution in distributions:
        try:
            package_versions[distribution] = version(distribution)
        except (PackageNotFoundError, OSError, ValueError):
            package_versions[distribution] = None

    setting_fields = (
        "gemini_model",
        "search_provider",
        "search_max_results",
        "search_timeout_seconds",
        "gemini_temperature",
        "gemini_timeout_seconds",
        "gemini_max_retries",
        "max_research_iterations",
    )
    try:
        settings = get_settings()
    except (OSError, ValidationError, ValueError):
        settings = None

    if settings is None:
        origins: dict[str, SettingOrigin] = {
            field: "unavailable" for field in setting_fields
        }
        config: dict[str, Any] = {}
        llm_configured = None
    else:
        explicitly_set = settings.model_fields_set
        origins = {
            field: "configured" if field in explicitly_set else "default"
            for field in setting_fields
        }
        config = {
            "model_identifier": settings.gemini_model,
            "search_provider": settings.search_provider,
            "search_max_results": settings.search_max_results,
            "search_timeout_seconds": settings.search_timeout_seconds,
            "gemini_temperature": settings.gemini_temperature,
            "gemini_timeout_seconds": settings.gemini_timeout_seconds,
            "gemini_max_retries": settings.gemini_max_retries,
            "configured_max_research_iterations": (settings.max_research_iterations),
        }
        llm_configured = settings.llm_configured

    revision, dirty = _git_metadata()
    return RawRuntimeMetadata(
        python_version=platform.python_version(),
        python_implementation=platform.python_implementation(),
        package_versions=package_versions,
        git_revision=revision,
        git_worktree_dirty=dirty,
        llm_configured=llm_configured,
        model_identifier=config.get("model_identifier"),
        model_identifier_origin=origins["gemini_model"],
        search_provider=config.get("search_provider"),
        search_provider_origin=origins["search_provider"],
        search_max_results=config.get("search_max_results"),
        search_timeout_seconds=config.get("search_timeout_seconds"),
        gemini_temperature=config.get("gemini_temperature"),
        gemini_timeout_seconds=config.get("gemini_timeout_seconds"),
        gemini_max_retries=config.get("gemini_max_retries"),
        configured_max_research_iterations=config.get(
            "configured_max_research_iterations"
        ),
        settings_origins=origins,
    )


def _validate_completed_outputs(state: dict[str, Any]) -> None:
    try:
        if not isinstance(state["sources"], list):
            raise TypeError("sources must be a list.")
        for source in state["sources"]:
            Source.model_validate(source)
        AnalysisOutput.model_validate(state["analysis"])
        VerificationOutput.model_validate(state["verification"])
        ReportOutput.model_validate(state["report"])
    except (KeyError, TypeError, ValidationError) as exc:
        raise ValueError(
            "Completed workflow state has invalid required outputs."
        ) from exc


def _safe_state_field(result: Any, field: str, expected_type: type) -> Any:
    if not isinstance(result, Mapping):
        return None
    value = result.get(field)
    if isinstance(value, expected_type) and not (
        expected_type is int and isinstance(value, bool)
    ):
        if expected_type is str and not value.strip():
            return None
        return value
    return None


def _safe_iteration_field(result: Any) -> int | None:
    value = _safe_state_field(result, "max_research_iterations", int)
    return value if value is not None and 1 <= value <= 5 else None


def _outcome(state: dict[str, Any]) -> Literal["completed", "failed", "incomplete"]:
    if state.get("status") == "failed":
        return "failed"
    verification = state.get("verification")
    verification_status = (
        verification.get("execution_status")
        if isinstance(verification, dict)
        else getattr(verification, "execution_status", None)
    )
    if verification_status == "not_adjudicated":
        return "incomplete"
    if state.get("status") in {
        "completed",
        "completed_with_unresolved_claims",
    } and all(
        state.get(field) is not None
        for field in ("sources", "analysis", "verification", "report")
    ):
        return "completed"
    return "incomplete"


def capture_case(
    case_id: str,
    research_question: str,
    *,
    max_iterations: int | None = None,
    research_id: str | None = None,
) -> RawWorkflowCase:
    """Capture one production workflow result or its raised exception.

    The production boundary receives only the question and operational settings.
    No benchmark object, expected claim, label, evidence relation, or citation
    annotation is available to this function.
    """
    request = RawCaptureRequest(
        case_id=case_id,
        research_question=research_question,
    )
    _validate_max_iterations(max_iterations)
    identifier = str(uuid4()) if research_id is None else research_id
    if not isinstance(identifier, str):
        raise TypeError("research_id must be a string or None.")
    if not identifier.strip():
        raise ValueError("research_id must contain non-whitespace text.")

    started_at = datetime.now(UTC)
    timer_started = perf_counter()

    def execution_metadata(
        state: Mapping[str, Any] | None,
        finished_at: datetime,
        capture_duration: float,
        workflow_duration: float | None,
        runtime: RawRuntimeMetadata | None,
    ) -> RawExecutionMetadata:
        returned_id = _safe_state_field(state, "research_id", str)
        resolved_iterations = _safe_iteration_field(state)
        workflow_started_at = _safe_state_field(state, "started_at", str)
        return RawExecutionMetadata(
            requested_research_id=identifier,
            returned_research_id=returned_id,
            research_id_matches=(
                None if returned_id is None else returned_id == identifier
            ),
            requested_max_iterations=max_iterations,
            resolved_max_iterations=resolved_iterations,
            capture_started_at=started_at,
            capture_finished_at=finished_at,
            capture_duration_seconds=capture_duration,
            workflow_duration_seconds=workflow_duration,
            workflow_started_at=workflow_started_at,
            runtime=runtime,
        )

    def finish_capture() -> tuple[datetime, float]:
        duration = max(0.0, perf_counter() - timer_started)
        return started_at + timedelta(seconds=duration), duration

    try:
        runtime = _runtime_metadata()
    except Exception as exc:  # noqa: BLE001 - record metadata capture failures
        finished_at, capture_duration = finish_capture()
        return RawWorkflowCase(
            case_id=request.case_id,
            research_question=request.research_question,
            outcome="capture_error",
            workflow_status=None,
            captured_state=None,
            error_details=RawExceptionDetails(
                capture_error_type=f"{type(exc).__module__}.{type(exc).__qualname__}",
                capture_error=(
                    "Runtime metadata collection failed: "
                    f"{_sanitize_error_message(str(exc))}"
                ),
            ),
            execution_metadata=execution_metadata(
                None,
                finished_at,
                capture_duration,
                None,
                None,
            ),
        )

    workflow_timer_started = perf_counter()
    reset_last_provider_telemetry()
    try:
        result = run_research(
            request.research_question,
            research_id=identifier,
            max_iterations=max_iterations,
        )
    except Exception as exc:  # noqa: BLE001 - record arbitrary workflow failures
        workflow_duration = perf_counter() - workflow_timer_started
        finished_at, capture_duration = finish_capture()
        telemetry = last_provider_telemetry() or unavailable_provider_telemetry()
        return RawWorkflowCase(
            case_id=request.case_id,
            research_question=request.research_question,
            outcome="exception",
            workflow_status=None,
            captured_state=None,
            provider_telemetry=telemetry,
            error_details=RawExceptionDetails(
                exception_type=f"{type(exc).__module__}.{type(exc).__qualname__}",
                exception_message=_sanitize_error_message(str(exc)),
            ),
            execution_metadata=execution_metadata(
                None,
                finished_at,
                capture_duration,
                workflow_duration,
                runtime,
            ),
        )

    workflow_duration = perf_counter() - workflow_timer_started
    try:
        state = _to_json_value(result)
        if not isinstance(state, dict):
            raise TypeError("run_research must return a mapping-like workflow state.")
        if isinstance(state.get("error"), str):
            state["error"] = _sanitize_error_message(state["error"])
        telemetry_value = state.get("provider_telemetry")
        if telemetry_value is None:
            raise ValueError("run_research omitted provider telemetry.")
        telemetry = ProviderTelemetry.model_validate(telemetry_value)
        workflow_error = state.get("error")
        error_details = (
            RawExceptionDetails(workflow_error=workflow_error)
            if workflow_error is not None
            else None
        )
        finished_at, capture_duration = finish_capture()
        return RawWorkflowCase(
            case_id=request.case_id,
            research_question=request.research_question,
            outcome=_outcome(state),
            workflow_status=state.get("status"),
            captured_state=state,
            provider_telemetry=telemetry,
            error_details=error_details,
            execution_metadata=execution_metadata(
                state,
                finished_at,
                capture_duration,
                workflow_duration,
                runtime,
            ),
        )
    except Exception as exc:  # noqa: BLE001 - record capture/serialization failures
        finished_at, capture_duration = finish_capture()
        returned_error = _safe_state_field(result, "error", str)
        telemetry_value = (
            result.get("provider_telemetry") if isinstance(result, Mapping) else None
        )
        try:
            telemetry = (
                ProviderTelemetry.model_validate(telemetry_value)
                if telemetry_value is not None
                else last_provider_telemetry()
            )
        except ValidationError:
            telemetry = last_provider_telemetry()
        if telemetry is None and runtime is not None:
            telemetry = unavailable_provider_telemetry()
        return RawWorkflowCase(
            case_id=request.case_id,
            research_question=request.research_question,
            outcome="capture_error",
            workflow_status=_safe_state_field(result, "status", str),
            captured_state=None,
            provider_telemetry=telemetry,
            error_details=RawExceptionDetails(
                workflow_error=(
                    _sanitize_error_message(returned_error)
                    if returned_error is not None
                    else None
                ),
                capture_error_type=(f"{type(exc).__module__}.{type(exc).__qualname__}"),
                capture_error=_sanitize_error_message(str(exc)),
            ),
            execution_metadata=execution_metadata(
                result,
                finished_at,
                capture_duration,
                workflow_duration,
                runtime,
            ),
        )


def capture_run(
    cases: Sequence[RawCaptureRequest],
    *,
    capture_id: str | None = None,
    max_iterations: int | None = None,
) -> RawWorkflowRun:
    """Capture cases sequentially, retaining failures and input order."""
    if not cases:
        raise ValueError("At least one raw capture request is required.")
    if any(not isinstance(case, RawCaptureRequest) for case in cases):
        raise TypeError("cases must contain only RawCaptureRequest records.")
    _validate_max_iterations(max_iterations)

    identifier = str(uuid4()) if capture_id is None else capture_id
    if not isinstance(identifier, str):
        raise TypeError("capture_id must be a string or None.")
    if not identifier.strip():
        raise ValueError("capture_id must contain non-whitespace text.")

    case_ids = [case.case_id for case in cases]
    if len(case_ids) != len(set(case_ids)):
        raise ValueError("Raw capture case IDs must be unique.")

    capture_started_at = datetime.now(UTC)
    batch_timer_started = perf_counter()
    captured_cases = [
        capture_case(
            case.case_id,
            case.research_question,
            max_iterations=max_iterations,
        )
        for case in cases
    ]
    batch_duration = max(0.0, perf_counter() - batch_timer_started)
    return RawWorkflowRun(
        capture_id=identifier,
        capture_started_at=capture_started_at,
        capture_finished_at=capture_started_at + timedelta(seconds=batch_duration),
        requested_max_iterations=max_iterations,
        cases=captured_cases,
    )


def write_raw_run(raw_run: RawWorkflowRun, path: str | Path) -> None:
    """Write a raw capture document; this does not invoke metric computation."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(raw_run.model_dump(mode="json"), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
