"""Evaluation metrics for finalized claim alignments and raw captures."""

from __future__ import annotations

import hashlib
from statistics import mean
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from evaluation.alignment import (
    ClaimAlignmentArtifact,
    load_benchmark_data,
    validate_alignment_sources,
)
from evaluation.benchmark import EvaluationBenchmark, VerificationStatus
from evaluation.metrics import STATUSES, retrieval_metrics
from evaluation.provider_readiness import validate_pilot_readiness
from evaluation.raw_capture import RawWorkflowRun
from evaluation.run_schemas import (
    EvaluationAdjudications,
    UnmatchedClaimAdjudication,
)

PREDICTION_COLUMNS = (*STATUSES, "no_prediction")


class AlignedInputHashes(BaseModel):
    model_config = ConfigDict(extra="forbid")

    raw_capture_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    raw_hash_basis: Literal["exact_file_bytes", "canonical_json"]
    benchmark_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    alignment_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    adjudications_sha256: str | None = Field(
        default=None,
        pattern=r"^[0-9a-f]{64}$",
    )
    adjudications_file_supplied: bool

    @model_validator(mode="after")
    def validate_presence(self) -> AlignedInputHashes:
        if self.adjudications_file_supplied != (self.adjudications_sha256 is not None):
            raise ValueError("Adjudication hash must reflect file presence.")
        return self


class AlignedEvaluationReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    record_type: Literal["nexusai_aligned_evaluation_report"] = (
        "nexusai_aligned_evaluation_report"
    )
    schema_version: Literal[1] = 1
    evaluation_run_id: str = Field(min_length=1)
    alignment_id: str
    alignment_revision: int = Field(ge=1)
    raw_capture_id: str
    benchmark_schema_version: Literal[2]
    case_count: int = Field(ge=1)
    workflow_completed_case_count: int = Field(ge=0)
    workflow_completion_rate: float = Field(ge=0, le=1)
    expected_claim_count: int = Field(ge=0)
    assessed_expected_claim_count: int = Field(ge=0)
    generated_claim_count: int = Field(ge=0)
    matched_claim_count: int = Field(ge=0)
    missing_prediction_count: int = Field(ge=0)
    unmatched_generated_claim_count: int = Field(ge=0)
    duplicate_claim_count: int = Field(ge=0)
    ambiguous_generated_claim_count: int = Field(ge=0)
    unresolved_expected_claim_count: int = Field(ge=0)
    claim_coverage: float | None = Field(default=None, ge=0, le=1)
    complete: bool
    incomplete_reasons: list[str]
    input_hashes: AlignedInputHashes
    adjudications_applied: list[dict[str, object]]
    per_case: list[dict[str, object]]
    aggregate: dict[str, object]


def aligned_evaluation_run_id(artifact: ClaimAlignmentArtifact) -> str:
    if not artifact.revisions:
        raise ValueError("Alignment must be finalized before evaluation.")
    return (
        f"{artifact.alignment_id}:r{artifact.revisions[-1].revision}:"
        f"{artifact.artifact_sha256}"
    )


def _status_metrics(
    actual: list[VerificationStatus],
    predicted: list[VerificationStatus | None],
) -> dict[str, object]:
    if len(actual) != len(predicted):
        raise ValueError("Actual and predicted status counts must match.")

    confusion = {
        expected: {
            prediction: sum(
                got == expected
                and ("no_prediction" if predicted_value is None else predicted_value)
                == prediction
                for got, predicted_value in zip(actual, predicted, strict=True)
            )
            for prediction in PREDICTION_COLUMNS
        }
        for expected in STATUSES
    }

    per_status: dict[str, dict[str, int | float | None]] = {}
    for status in STATUSES:
        tp = sum(
            got == status and prediction == status
            for got, prediction in zip(actual, predicted, strict=True)
        )
        fp = sum(
            got != status and prediction == status
            for got, prediction in zip(actual, predicted, strict=True)
        )
        fn = sum(
            got == status and prediction != status
            for got, prediction in zip(actual, predicted, strict=True)
        )
        tn = len(actual) - tp - fp - fn
        precision = tp / (tp + fp) if tp + fp else None
        recall = tp / (tp + fn) if tp + fn else None
        f1_denominator = 2 * tp + fp + fn
        f1 = 2 * tp / f1_denominator if f1_denominator else None
        per_status[status] = {
            "true_positive": tp,
            "false_positive": fp,
            "false_negative": fn,
            "true_negative": tn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    verified = per_status["verified"]
    predicted_verified = verified["true_positive"] + verified["false_positive"]
    false_discovery_rate = (
        verified["false_positive"] / predicted_verified if predicted_verified else None
    )
    correct = sum(
        got == prediction for got, prediction in zip(actual, predicted, strict=True)
    )
    return {
        "claim_count": len(actual),
        "status_accuracy": correct / len(actual) if actual else None,
        "verification_precision": verified["precision"],
        "verification_recall": verified["recall"],
        "verification_f1": verified["f1"],
        "false_discovery_rate": false_discovery_rate,
        "per_status": per_status,
        "confusion_matrix": confusion,
        "no_prediction_count": sum(value is None for value in predicted),
    }


def _case_decisions(artifact: ClaimAlignmentArtifact, case_id: str):
    return next(
        case
        for case in artifact.revisions[-1].case_decisions
        if case.case_id == case_id
    )


def _claim_at_index(raw_case, index: int) -> dict:
    claims = raw_case.verification_claims
    if claims is None or index >= len(claims):
        raise ValueError("Aligned generated claim no longer exists in raw capture.")
    claim = claims[index]
    if not isinstance(claim, dict):
        raise TypeError("Raw verification claim must be an object.")
    if not isinstance(claim.get("status"), str) or claim["status"] not in STATUSES:
        raise ValueError("Raw verification claim has an unsupported status.")
    return claim


def _adjudication_index(
    artifact: ClaimAlignmentArtifact,
    adjudications: EvaluationAdjudications | None,
) -> dict[tuple[str, str], UnmatchedClaimAdjudication]:
    if adjudications is None:
        return {}
    expected_run_id = aligned_evaluation_run_id(artifact)
    if adjudications.run_id != expected_run_id:
        raise ValueError(
            "Adjudication run_id must match the finalized alignment evaluation ID."
        )
    unmatched_refs = {
        (case.case_id, decision.generated_claim_ref)
        for case in artifact.revisions[-1].case_decisions
        for decision in case.generated_claims
        if decision.decision in {"unmatched", "duplicate"}
    }
    indexed = {
        (item.case_id, item.unmatched_claim_id): item
        for item in adjudications.adjudications
    }
    unknown = indexed.keys() - unmatched_refs
    if unknown:
        raise ValueError(
            f"Adjudications reference unknown generated claims: {sorted(unknown)}"
        )
    source_by_case = {case.case_id: case for case in artifact.cases}
    for (case_id, claim_ref), adjudication in indexed.items():
        claim = next(
            claim
            for claim in source_by_case[case_id].generated_claims
            if claim.generated_claim_ref == claim_ref
        )
        if adjudication.claim_content_sha256 != claim.normalized_text_sha256:
            raise ValueError(
                f"Adjudication digest does not match generated claim {claim_ref}."
            )
    return indexed


def evaluate_aligned_capture(
    raw_run: RawWorkflowRun,
    benchmark: EvaluationBenchmark,
    artifact: ClaimAlignmentArtifact,
    *,
    raw_bytes: bytes,
    benchmark_bytes: bytes,
    alignment_bytes: bytes,
    adjudications: EvaluationAdjudications | None = None,
    adjudications_bytes: bytes | None = None,
) -> AlignedEvaluationReport:
    """Evaluate only finalized text alignments; never invokes production code."""
    if not artifact.revisions:
        raise ValueError("Alignment must be finalized before evaluation.")
    if (adjudications is None) != (adjudications_bytes is None):
        raise ValueError(
            "Adjudication model and exact bytes must be supplied together."
        )
    if RawWorkflowRun.model_validate_json(raw_bytes) != raw_run:
        raise ValueError("Raw capture model does not match supplied raw file bytes.")
    if raw_run.schema_version == 3:
        validate_pilot_readiness(raw_run)
    if load_benchmark_data(benchmark_bytes) != benchmark:
        raise ValueError("Benchmark model does not match supplied benchmark bytes.")
    if ClaimAlignmentArtifact.model_validate_json(alignment_bytes) != artifact:
        raise ValueError("Alignment model does not match supplied artifact bytes.")
    if (
        adjudications_bytes is not None
        and EvaluationAdjudications.model_validate_json(adjudications_bytes)
        != adjudications
    ):
        raise ValueError("Adjudication model does not match supplied file bytes.")
    validate_alignment_sources(artifact, raw_bytes, benchmark_bytes)
    if raw_run.capture_id != artifact.raw_capture.capture_id:
        raise ValueError("Raw capture ID does not match alignment artifact.")
    if benchmark.schema_version != artifact.benchmark.schema_version:
        raise ValueError("Benchmark schema version does not match alignment artifact.")

    raw_case_by_id = {case.case_id: case for case in raw_run.cases}
    benchmark_case_by_id = {case.case_id: case for case in benchmark.cases}
    source_case_by_id = {case.case_id: case for case in artifact.cases}
    decisions_by_id = {
        case.case_id: case for case in artifact.revisions[-1].case_decisions
    }
    adjudication_by_key = _adjudication_index(artifact, adjudications)
    incomplete_reasons: list[str] = []
    case_results: list[dict[str, object]] = []

    for case_id, benchmark_case in benchmark_case_by_id.items():
        raw_case = raw_case_by_id[case_id]
        source_case = source_case_by_id[case_id]
        decision_case = decisions_by_id[case_id]
        generated_by_ref = {
            claim.generated_claim_ref: claim for claim in source_case.generated_claims
        }
        generated_decisions = {
            item.generated_claim_ref: item for item in decision_case.generated_claims
        }
        expected_decisions = {
            item.expected_claim_ref: item for item in decision_case.expected_claims
        }
        completed = raw_case.outcome == "completed"
        expected_count = len(source_case.expected_claims)
        generated_count = len(source_case.generated_claims)
        matched_count = (
            sum(item.decision == "matched" for item in expected_decisions.values())
            if completed
            else 0
        )
        missing_count = (
            sum(item.decision == "missing" for item in expected_decisions.values())
            if completed
            else 0
        )
        unmatched = (
            [
                item
                for item in generated_decisions.values()
                if item.decision == "unmatched"
            ]
            if completed
            else []
        )
        duplicates = (
            [
                item
                for item in generated_decisions.values()
                if item.decision == "duplicate"
            ]
            if completed
            else []
        )
        ambiguous = (
            [
                item
                for item in generated_decisions.values()
                if item.decision == "ambiguous"
            ]
            if completed
            else []
        )
        unresolved_expected = (
            [
                item
                for item in expected_decisions.values()
                if item.decision == "unresolved"
            ]
            if completed
            else []
        )
        assessed_expected = expected_count if completed else 0
        coverage = (
            matched_count / expected_count if completed and expected_count else None
        )

        retrieval = None
        verification = None
        eligible = False
        if not completed:
            incomplete_reasons.append(
                f"{case_id}: workflow outcome is {raw_case.outcome}."
            )
        else:
            sources = raw_case.source_records
            retrieved_urls = [
                source["url"]
                for source in sources
                if isinstance(source, dict) and isinstance(source.get("url"), str)
            ]
            retrieval = retrieval_metrics(
                benchmark_case.relevant_source_urls,
                retrieved_urls,
            )
            unresolved = bool(ambiguous or unresolved_expected)
            if unresolved:
                incomplete_reasons.append(
                    f"{case_id}: ambiguous or unresolved claim alignment remains."
                )
            expected_alignment_missing = any(
                decision.decision == "pending"
                for decision in (
                    *generated_decisions.values(),
                    *expected_decisions.values(),
                )
            )
            if expected_alignment_missing:
                incomplete_reasons.append(
                    f"{case_id}: alignment decisions are pending."
                )

            manual_claims = [*unmatched, *duplicates]
            case_adjudications = {
                item.generated_claim_ref: adjudication_by_key[
                    (case_id, item.generated_claim_ref)
                ]
                for item in manual_claims
                if (case_id, item.generated_claim_ref) in adjudication_by_key
            }
            missing_manual = [
                item.generated_claim_ref
                for item in manual_claims
                if item.generated_claim_ref not in case_adjudications
            ]
            if missing_manual:
                incomplete_reasons.append(
                    f"{case_id}: unmatched and duplicate claims need adjudication "
                    f"({', '.join(missing_manual)})."
                )

            if not unresolved and not expected_alignment_missing and not missing_manual:
                expected_claims = {
                    claim.claim_id: claim for claim in benchmark_case.expected_claims
                }
                actual_statuses: list[VerificationStatus] = []
                predicted_statuses: list[VerificationStatus | None] = []
                source_expected = {
                    claim.expected_claim_ref: claim
                    for claim in source_case.expected_claims
                }
                for expected_ref, decision in expected_decisions.items():
                    if decision.decision == "missing":
                        claim_id = source_expected[expected_ref].claim_id
                        actual_statuses.append(
                            expected_claims[claim_id].expected_status
                        )
                        predicted_statuses.append(None)
                    elif decision.decision == "matched":
                        generated_claim = generated_by_ref[decision.generated_claim_ref]
                        actual_statuses.append(
                            expected_claims[
                                source_expected[expected_ref].claim_id
                            ].expected_status
                        )
                        predicted_statuses.append(
                            _claim_at_index(raw_case, generated_claim.claim_index)[
                                "status"
                            ]
                        )
                    else:
                        raise ValueError(
                            "Completed case has an invalid expected decision."
                        )
                for generated_decision in manual_claims:
                    generated_claim = generated_by_ref[
                        generated_decision.generated_claim_ref
                    ]
                    adjudication = case_adjudications[
                        generated_decision.generated_claim_ref
                    ]
                    actual_statuses.append(adjudication.expected_status)
                    predicted_statuses.append(
                        _claim_at_index(raw_case, generated_claim.claim_index)["status"]
                    )
                verification = _status_metrics(actual_statuses, predicted_statuses)
                eligible = True

        case_results.append(
            {
                "case_id": case_id,
                "workflow_outcome": raw_case.outcome,
                "eligible_for_claim_scoring": eligible,
                "expected_claim_count": expected_count,
                "assessed_expected_claim_count": assessed_expected,
                "generated_claim_count": generated_count,
                "matched_claim_count": matched_count,
                "missing_prediction_count": missing_count,
                "unmatched_generated_claim_count": len(unmatched),
                "duplicate_claim_count": len(duplicates),
                "ambiguous_generated_claim_count": len(ambiguous),
                "unresolved_expected_claim_count": len(unresolved_expected),
                "claim_coverage": coverage,
                "retrieval": retrieval,
                "verification": verification,
                "citation_alignment": {
                    "status": "not_implemented",
                    "reason": (
                        "Report citation-to-claim associations require a separate "
                        "human-reviewed artifact."
                    ),
                },
                "generated_claim_alignments": [
                    decision.model_dump(mode="json")
                    for decision in decision_case.generated_claims
                ],
                "expected_claim_coverage": [
                    decision.model_dump(mode="json")
                    for decision in decision_case.expected_claims
                ],
            }
        )

    completed_count = sum(case.outcome == "completed" for case in raw_run.cases)
    expected_total = sum(item["expected_claim_count"] for item in case_results)
    assessed_total = sum(item["assessed_expected_claim_count"] for item in case_results)
    matched_total = sum(item["matched_claim_count"] for item in case_results)
    metric_names = (
        "status_accuracy",
        "verification_precision",
        "verification_recall",
        "verification_f1",
        "false_discovery_rate",
    )
    verification_aggregate: dict[str, object] = {}
    for metric_name in metric_names:
        values = [
            result["verification"][metric_name]
            for result in case_results
            if result["verification"] is not None
            and result["verification"][metric_name] is not None
        ]
        verification_aggregate[metric_name] = {
            "value": mean(values) if values else None,
            "defined_case_count": len(values),
            "undefined_case_count": len(case_results) - len(values),
        }
    verification_aggregate["confusion_matrix"] = _aggregate_confusion(case_results)

    return AlignedEvaluationReport(
        evaluation_run_id=aligned_evaluation_run_id(artifact),
        alignment_id=artifact.alignment_id,
        alignment_revision=artifact.revisions[-1].revision,
        raw_capture_id=raw_run.capture_id,
        benchmark_schema_version=benchmark.schema_version,
        case_count=len(case_results),
        workflow_completed_case_count=completed_count,
        workflow_completion_rate=completed_count / len(raw_run.cases),
        expected_claim_count=expected_total,
        assessed_expected_claim_count=assessed_total,
        generated_claim_count=sum(
            item["generated_claim_count"] for item in case_results
        ),
        matched_claim_count=matched_total,
        missing_prediction_count=sum(
            item["missing_prediction_count"] for item in case_results
        ),
        unmatched_generated_claim_count=sum(
            item["unmatched_generated_claim_count"] for item in case_results
        ),
        duplicate_claim_count=sum(
            item["duplicate_claim_count"] for item in case_results
        ),
        ambiguous_generated_claim_count=sum(
            item["ambiguous_generated_claim_count"] for item in case_results
        ),
        unresolved_expected_claim_count=sum(
            item["unresolved_expected_claim_count"] for item in case_results
        ),
        claim_coverage=matched_total / assessed_total if assessed_total else None,
        complete=not incomplete_reasons,
        incomplete_reasons=incomplete_reasons,
        input_hashes=AlignedInputHashes(
            raw_capture_sha256=artifact.raw_capture.sha256,
            raw_hash_basis=artifact.raw_capture.hash_basis,
            benchmark_sha256=artifact.benchmark.sha256,
            alignment_sha256=artifact.artifact_sha256,
            adjudications_sha256=(
                None
                if adjudications_bytes is None
                else hashlib.sha256(adjudications_bytes).hexdigest()
            ),
            adjudications_file_supplied=adjudications_bytes is not None,
        ),
        adjudications_applied=(
            [item.model_dump(mode="json") for item in adjudications.adjudications]
            if adjudications is not None
            else []
        ),
        per_case=case_results,
        aggregate={
            "workflow_completion_rate": completed_count / len(raw_run.cases),
            "expected_claim_count": expected_total,
            "assessed_expected_claim_count": assessed_total,
            "generated_claim_count": sum(
                item["generated_claim_count"] for item in case_results
            ),
            "matched_claim_count": matched_total,
            "missing_prediction_count": sum(
                item["missing_prediction_count"] for item in case_results
            ),
            "unmatched_generated_claim_count": sum(
                item["unmatched_generated_claim_count"] for item in case_results
            ),
            "duplicate_claim_count": sum(
                item["duplicate_claim_count"] for item in case_results
            ),
            "ambiguous_generated_claim_count": sum(
                item["ambiguous_generated_claim_count"] for item in case_results
            ),
            "unresolved_expected_claim_count": sum(
                item["unresolved_expected_claim_count"] for item in case_results
            ),
            "claim_coverage": matched_total / assessed_total
            if assessed_total
            else None,
            "verification": verification_aggregate,
        },
    )


def _aggregate_confusion(case_results: list[dict[str, object]]) -> dict[str, object]:
    matrix = {actual: dict.fromkeys(PREDICTION_COLUMNS, 0) for actual in STATUSES}
    defined_case_count = 0
    for case in case_results:
        verification = case["verification"]
        if verification is None:
            continue
        defined_case_count += 1
        for actual in STATUSES:
            for predicted in PREDICTION_COLUMNS:
                matrix[actual][predicted] += verification["confusion_matrix"][actual][
                    predicted
                ]
    return {
        "matrix": matrix,
        "defined_case_count": defined_case_count,
        "undefined_case_count": len(case_results) - defined_case_count,
    }
