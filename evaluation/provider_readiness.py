"""Fail-closed provider telemetry validation for the controlled live pilot."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from pydantic import ValidationError

from evaluation.raw_capture import RawWorkflowRun

_PROVIDER_LLM_STAGES = ("supervisor", "analysis", "verification")
_ALLOWED_LLM_STAGES = (*_PROVIDER_LLM_STAGES, "report")
_COMPLETED_STAGES = (*_ALLOWED_LLM_STAGES, "research")


class PilotTelemetryReadinessError(ValueError):
    """Raised when a raw capture cannot support controlled-pilot accounting."""


def pilot_readiness_errors(raw_run: RawWorkflowRun) -> list[str]:
    errors: list[str] = []
    if raw_run.schema_version != 3:
        return ["Pilot readiness requires raw capture schema version 3."]

    for case in raw_run.cases:
        prefix = f"{case.case_id}: "
        telemetry = case.provider_telemetry
        if telemetry is None:
            errors.append(f"{prefix}provider telemetry is unavailable.")
            continue
        if telemetry.collection_status != "complete":
            errors.append(
                f"{prefix}collection status is {telemetry.collection_status}, "
                "not complete."
            )
            continue
        if telemetry.collection_error_categories:
            errors.append(f"{prefix}complete telemetry contains collection errors.")
        if case.outcome in {"exception", "capture_error"}:
            errors.append(f"{prefix}{case.outcome} has no auditable workflow state.")
            continue

        state = case.captured_state
        runtime = case.execution_metadata.runtime
        if state is None or runtime is None:
            errors.append(f"{prefix}workflow state or runtime metadata is unavailable.")
            continue
        if runtime.llm_configured is not True:
            errors.append(f"{prefix}an LLM provider is not confirmed as configured.")
        if (
            runtime.model_identifier is None
            or runtime.model_identifier_origin == "unavailable"
        ):
            errors.append(f"{prefix}configured LLM model is unavailable.")
        search_provider = runtime.search_provider
        if search_provider is None or runtime.search_provider_origin == "unavailable":
            errors.append(f"{prefix}configured search provider is unavailable.")

        trace = state.get("trace")
        trace_agents = (
            [
                item.get("agent")
                for item in trace
                if isinstance(item, dict) and isinstance(item.get("agent"), str)
            ]
            if isinstance(trace, list)
            else []
        )
        trace_counts = Counter(trace_agents)
        if case.outcome == "completed":
            missing_stages = [
                stage for stage in _COMPLETED_STAGES if trace_counts[stage] == 0
            ]
            if missing_stages:
                errors.append(
                    f"{prefix}completed workflow trace omits stages: "
                    f"{', '.join(missing_stages)}."
                )
            queries = state.get("executed_queries")
            if (
                not isinstance(queries, list)
                or not queries
                or any(
                    not isinstance(query, str) or not query.strip() for query in queries
                )
            ):
                errors.append(
                    f"{prefix}completed workflow has no valid executed queries."
                )
                expected_search_count = 0
            else:
                expected_search_count = len(queries)
        else:
            queries = state.get("executed_queries", [])
            expected_search_count = len(queries) if isinstance(queries, list) else 0
            if trace_counts["research"]:
                expected_search_count = max(1, expected_search_count)

        search_operations = [
            operation
            for operation in telemetry.operations
            if operation.operation == "web_search"
        ]
        if any(
            operation.operation == "structured_llm_invocation"
            and operation.provider != "gemini"
            or operation.operation == "web_search"
            and operation.provider not in {"duckduckgo", "tavily", "brave"}
            for operation in telemetry.operations
        ):
            errors.append(f"{prefix}provider operation identity is inconsistent.")
        if search_provider is not None and any(
            operation.provider != search_provider for operation in search_operations
        ):
            errors.append(
                f"{prefix}search operation provider differs from runtime settings."
            )
        if case.outcome == "completed":
            if len(search_operations) != expected_search_count:
                errors.append(
                    f"{prefix}expected {expected_search_count} search operations, "
                    f"observed {len(search_operations)}."
                )
        elif len(search_operations) < expected_search_count:
            errors.append(
                f"{prefix}expected at least {expected_search_count} search "
                f"operations, observed {len(search_operations)}."
            )

        attempts_by_operation: dict[str, int] = Counter(
            attempt.operation_id for attempt in telemetry.attempts
        )
        for operation in search_operations:
            if (
                operation.provider_outcome == "skipped"
                or attempts_by_operation[operation.operation_id] == 0
            ):
                errors.append(
                    f"{prefix}configured search operation "
                    f"{operation.operation_id} has no recorded request attempt."
                )
            if case.outcome == "completed" and operation.provider_outcome != "success":
                errors.append(
                    f"{prefix}completed workflow has a failed configured search "
                    f"operation {operation.operation_id}."
                )

        llm_operations = [
            operation
            for operation in telemetry.operations
            if operation.operation == "structured_llm_invocation"
        ]
        expected_llm_stages = {
            stage: trace_counts[stage]
            for stage in _PROVIDER_LLM_STAGES
            if trace_counts[stage]
        }
        llm_counts = Counter(operation.stage for operation in llm_operations)
        if any(
            operation.stage not in _ALLOWED_LLM_STAGES for operation in llm_operations
        ):
            errors.append(f"{prefix}LLM operation has an unexpected workflow stage.")
        for stage in _PROVIDER_LLM_STAGES:
            expected_count = expected_llm_stages.get(stage, 0)
            observed = llm_counts[stage]
            if observed < expected_count:
                errors.append(
                    f"{prefix}stage {stage} expected at least {expected_count} LLM "
                    f"operation(s), observed {observed}."
                )
            stage_operations = [
                operation for operation in llm_operations if operation.stage == stage
            ]
            if expected_count and not any(
                operation.provider == "gemini" and operation.final_outcome == "success"
                for operation in stage_operations
            ):
                errors.append(
                    f"{prefix}stage {stage} has no successful Gemini LLM operation."
                )
        for operation in llm_operations:
            if (
                operation.provider_outcome == "skipped"
                or attempts_by_operation[operation.operation_id] == 0
            ):
                errors.append(
                    f"{prefix}configured LLM operation "
                    f"{operation.operation_id} has no recorded request attempt."
                )
            if case.outcome == "completed" and operation.final_outcome != "success":
                errors.append(
                    f"{prefix}completed workflow has a failed LLM operation "
                    f"{operation.operation_id}."
                )

        if not telemetry.operations or not telemetry.attempts:
            errors.append(
                f"{prefix}complete telemetry has no provider operations or attempts."
            )

    return errors


def validate_pilot_readiness(raw_run: RawWorkflowRun) -> None:
    errors = pilot_readiness_errors(raw_run)
    if errors:
        raise PilotTelemetryReadinessError(
            "Provider telemetry readiness failed: " + " ".join(errors)
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate raw provider telemetry before a controlled live pilot."
    )
    parser.add_argument("--raw", required=True, help="Path to a schema v3 raw capture.")
    args = parser.parse_args()
    try:
        raw_run = RawWorkflowRun.model_validate_json(Path(args.raw).read_bytes())
    except (OSError, ValidationError):
        parser.error("Raw capture does not validate against its schema.")
    errors = pilot_readiness_errors(raw_run)
    if errors:
        parser.error("Provider telemetry readiness failed: " + " ".join(errors))
    print(
        f"PASS: provider telemetry is ready for {len(raw_run.cases)} captured case(s)."
    )


if __name__ == "__main__":
    main()
