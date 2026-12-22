"""Deterministic metrics comparing system outputs with benchmark ground truth."""

import hashlib
import json

from pydantic import BaseModel

from evaluation.benchmark import (
    BenchmarkCase,
    EvaluationBenchmark,
    ExpectedClaim,
    VerificationStatus,
)
from evaluation.run_schemas import (
    EvaluationAdjudications,
    EvaluationInputHashes,
    EvaluationReport,
    EvaluationRun,
    SystemCaseOutput,
    SystemClaimPrediction,
    claim_content_sha256,
)
from tools.retrieval import canonicalize_url

STATUSES: tuple[VerificationStatus, ...] = (
    "verified",
    "contradicted",
    "unsupported",
    "insufficient_evidence",
)


def _canonical_urls(urls: list[object] | set[str]) -> list[str]:
    unique: list[str] = []
    seen: set[str] = set()
    for url in urls:
        canonical = canonicalize_url(str(url))
        if canonical not in seen:
            seen.add(canonical)
            unique.append(canonical)
    return unique


def _ratio(numerator: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return numerator / denominator


def _canonical_model_sha256(model: BaseModel) -> str:
    serialized = json.dumps(
        model.model_dump(mode="json"),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def validate_k_values(k_values: list[int] | tuple[int, ...]) -> list[int]:
    if not k_values:
        raise ValueError("At least one positive K value is required.")
    if any(type(value) is not int or value < 1 for value in k_values):
        raise ValueError("K values must be positive integers.")
    if len(set(k_values)) != len(k_values):
        raise ValueError("K values must be unique.")
    return sorted(k_values)


def retrieval_metrics(
    relevant_source_urls: set[str],
    retrieved_source_urls: list[object],
    k_values: list[int] | tuple[int, ...] = (1, 3, 5),
) -> dict[str, object]:
    """Measure ranked retrieval; duplicate canonical URLs count only once."""
    ks = validate_k_values(k_values)
    relevant = {canonicalize_url(url) for url in relevant_source_urls}
    retrieved = _canonical_urls(retrieved_source_urls)

    precision_at_k: dict[str, float | None] = {}
    recall_at_k: dict[str, float | None] = {}
    hit_rate_at_k: dict[str, float | None] = {}
    for k in ks:
        if not relevant:
            precision_at_k[str(k)] = None
            recall_at_k[str(k)] = None
            hit_rate_at_k[str(k)] = None
            continue
        relevant_in_top_k = sum(url in relevant for url in retrieved[:k])
        precision_at_k[str(k)] = relevant_in_top_k / k
        recall_at_k[str(k)] = relevant_in_top_k / len(relevant)
        hit_rate_at_k[str(k)] = float(relevant_in_top_k > 0)

    reciprocal_rank: float | None
    if not relevant:
        reciprocal_rank = None
    else:
        reciprocal_rank = next(
            (
                1 / rank
                for rank, url in enumerate(retrieved, start=1)
                if url in relevant
            ),
            0.0,
        )

    return {
        "relevant_source_count": len(relevant),
        "retrieved_unique_source_count": len(retrieved),
        "precision_at_k": precision_at_k,
        "recall_at_k": recall_at_k,
        "hit_rate_at_k": hit_rate_at_k,
        "mrr": reciprocal_rank,
    }


def _one_vs_rest_metrics(
    expected: list[VerificationStatus],
    predicted: list[VerificationStatus],
    status: VerificationStatus,
) -> dict[str, int | float | None]:
    true_positive = sum(
        actual == status and prediction == status
        for actual, prediction in zip(expected, predicted, strict=True)
    )
    false_positive = sum(
        actual != status and prediction == status
        for actual, prediction in zip(expected, predicted, strict=True)
    )
    false_negative = sum(
        actual == status and prediction != status
        for actual, prediction in zip(expected, predicted, strict=True)
    )
    true_negative = len(expected) - true_positive - false_positive - false_negative
    precision = _ratio(true_positive, true_positive + false_positive)
    recall = _ratio(true_positive, true_positive + false_negative)
    f1_denominator = 2 * true_positive + false_positive + false_negative
    f1 = 2 * true_positive / f1_denominator if f1_denominator else None
    return {
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "true_negative": true_negative,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def verification_metrics(
    expected_claims: list[ExpectedClaim],
    predictions: list[SystemClaimPrediction],
) -> dict[str, object]:
    """Compare four distinct statuses; abstentions are not positive matches."""
    expected_by_id = {claim.claim_id: claim for claim in expected_claims}
    predicted_by_id = {claim.claim_id: claim for claim in predictions}
    if len(expected_by_id) != len(expected_claims):
        raise ValueError("Benchmark claim IDs must be unique.")
    if len(predicted_by_id) != len(predictions):
        raise ValueError("System claim predictions must have unique claim IDs.")
    if expected_by_id.keys() != predicted_by_id.keys():
        raise ValueError("System claim predictions do not match benchmark claim IDs.")

    ordered_expected = [
        expected_by_id[claim_id].expected_status for claim_id in expected_by_id
    ]
    ordered_predicted = [
        predicted_by_id[claim_id].status for claim_id in expected_by_id
    ]
    return _verification_metrics_from_statuses(ordered_expected, ordered_predicted)


def _verification_metrics_from_statuses(
    ordered_expected: list[VerificationStatus],
    ordered_predicted: list[VerificationStatus],
) -> dict[str, object]:
    confusion = {
        actual: {
            prediction: sum(
                expected == actual and predicted == prediction
                for expected, predicted in zip(
                    ordered_expected, ordered_predicted, strict=True
                )
            )
            for prediction in STATUSES
        }
        for actual in STATUSES
    }
    per_status = {
        status: _one_vs_rest_metrics(ordered_expected, ordered_predicted, status)
        for status in STATUSES
    }
    verification = per_status["verified"]
    predicted_verified = verification["true_positive"] + verification["false_positive"]
    false_discovery_rate = _ratio(
        verification["false_positive"],
        predicted_verified,
    )
    status_accuracy = _ratio(
        sum(
            expected == predicted
            for expected, predicted in zip(
                ordered_expected, ordered_predicted, strict=True
            )
        ),
        len(ordered_expected),
    )
    return {
        "claim_count": len(ordered_expected),
        "status_accuracy": status_accuracy,
        "verification_precision": verification["precision"],
        "verification_recall": verification["recall"],
        "verification_f1": verification["f1"],
        "false_discovery_rate": false_discovery_rate,
        "per_status": per_status,
        "confusion_matrix": confusion,
    }


def _expected_citation_labels(
    case: BenchmarkCase,
) -> dict[tuple[str, str], dict[str, bool]]:
    labels: dict[tuple[str, str], dict[str, bool]] = {}
    for association in case.citation_associations:
        key = (association.claim_id, canonicalize_url(association.source_url))
        current = labels.setdefault(
            key,
            {"citation_relevant": False, "citation_supports_claim": False},
        )
        current["citation_relevant"] |= association.citation_relevant
        current["citation_supports_claim"] |= association.citation_supports_claim
    return labels


def citation_metrics(
    case: BenchmarkCase,
    system_case: SystemCaseOutput,
) -> dict[str, object]:
    """Score claim/source associations, requiring citations to be retrieved."""
    expected = _expected_citation_labels(case)
    retrieved_urls = set(_canonical_urls(system_case.retrieved_source_urls))
    predicted = {
        (citation.claim_id, canonicalize_url(str(citation.source_url)))
        for citation in system_case.citations
        if citation.claim_id is not None
    }
    unmatched_citations = {
        (
            citation.unmatched_claim_id,
            canonicalize_url(str(citation.source_url)),
        )
        for citation in system_case.citations
        if citation.unmatched_claim_id is not None
    }
    expected_relevant = {
        key for key, labels in expected.items() if labels["citation_relevant"]
    }
    if unmatched_citations:
        return {
            "complete": False,
            "scope": "benchmark_mapped_claims",
            "unmatched_claim_citation_count": len(unmatched_citations),
            "expected_relevant_association_count": len(expected_relevant),
            "predicted_unique_association_count": len(predicted),
            "citation_relevance_precision": None,
            "citation_support_precision": None,
            "citation_completeness": None,
            "incorrect_association_rate": None,
        }
    correctly_relevant = {
        key for key in predicted & expected_relevant if key[1] in retrieved_urls
    }
    correctly_supportive = {
        key
        for key in predicted
        if key in expected
        and expected[key]["citation_supports_claim"]
        and key[1] in retrieved_urls
    }
    predicted_count = len(predicted)
    relevant_precision = _ratio(len(correctly_relevant), predicted_count)
    support_precision = _ratio(len(correctly_supportive), predicted_count)
    completeness = _ratio(len(correctly_relevant), len(expected_relevant))
    incorrect_rate = 1 - relevant_precision if relevant_precision is not None else None
    return {
        "complete": True,
        "scope": "benchmark_mapped_claims",
        "unmatched_claim_citation_count": 0,
        "expected_relevant_association_count": len(expected_relevant),
        "predicted_unique_association_count": predicted_count,
        "citation_relevance_precision": relevant_precision,
        "citation_support_precision": support_precision,
        "citation_completeness": completeness,
        "incorrect_association_rate": incorrect_rate,
    }


def _metric_aggregate(values: list[float | None]) -> dict[str, int | float | None]:
    defined = [value for value in values if value is not None]
    return {
        "value": sum(defined) / len(defined) if defined else None,
        "defined_case_count": len(defined),
        "undefined_case_count": len(values) - len(defined),
    }


def _aggregate_confusion(
    case_results: list[dict[str, object]],
) -> dict[str, object]:
    aggregate = {actual: dict.fromkeys(STATUSES, 0) for actual in STATUSES}
    defined_case_count = 0
    for result in case_results:
        verification = result["verification"]
        if verification is None:
            continue
        defined_case_count += 1
        confusion = verification["confusion_matrix"]
        for actual in STATUSES:
            for predicted in STATUSES:
                aggregate[actual][predicted] += confusion[actual][predicted]
    return {
        "matrix": aggregate,
        "defined_case_count": defined_case_count,
        "undefined_case_count": len(case_results) - defined_case_count,
    }


def _case_metric(
    result: dict[str, object],
    family: str,
    metric: str,
) -> float | None:
    case_metrics = result[family]
    return None if case_metrics is None else case_metrics[metric]


def _aggregate_metrics(
    case_results: list[dict[str, object]],
    k_values: list[int],
) -> dict[str, object]:
    retrieval_keys = ("precision_at_k", "recall_at_k", "hit_rate_at_k")
    retrieval = {
        key: {
            str(k): _metric_aggregate(
                [result["retrieval"][key][str(k)] for result in case_results]
            )
            for k in k_values
        }
        for key in retrieval_keys
    }
    retrieval["mrr"] = _metric_aggregate(
        [result["retrieval"]["mrr"] for result in case_results]
    )

    verification_scalar_keys = (
        "status_accuracy",
        "verification_precision",
        "verification_recall",
        "verification_f1",
        "false_discovery_rate",
    )
    verification = {
        key: _metric_aggregate(
            [_case_metric(result, "verification", key) for result in case_results]
        )
        for key in verification_scalar_keys
    }
    verification["per_status"] = {
        status: {
            key: _metric_aggregate(
                [
                    (
                        None
                        if result["verification"] is None
                        else result["verification"]["per_status"][status][key]
                    )
                    for result in case_results
                ]
            )
            for key in ("precision", "recall", "f1")
        }
        for status in STATUSES
    }
    citation_keys = (
        "citation_relevance_precision",
        "citation_support_precision",
        "citation_completeness",
        "incorrect_association_rate",
    )
    citations = {
        key: _metric_aggregate([result["citations"][key] for result in case_results])
        for key in citation_keys
    }
    verification["confusion_matrix"] = _aggregate_confusion(case_results)
    return {
        "retrieval": retrieval,
        "verification": verification,
        "citations": citations,
    }


def evaluate_run(
    benchmark: EvaluationBenchmark,
    run: EvaluationRun,
    k_values: list[int] | tuple[int, ...] = (1, 3, 5),
    adjudications: EvaluationAdjudications | None = None,
    input_hashes: EvaluationInputHashes | None = None,
) -> EvaluationReport:
    """Evaluate supplied system output; this function never runs NexusAI."""
    ks = validate_k_values(k_values)
    benchmark_cases = {case.case_id: case for case in benchmark.cases}
    run_cases = {case.case_id: case for case in run.cases}
    if benchmark_cases.keys() != run_cases.keys():
        missing = sorted(benchmark_cases.keys() - run_cases.keys())
        extra = sorted(run_cases.keys() - benchmark_cases.keys())
        raise ValueError(
            f"Run case IDs must match benchmark cases; missing={missing}, extra={extra}."
        )

    if adjudications is not None and adjudications.run_id != run.run_id:
        raise ValueError("Adjudication run_id must match the system run.")
    adjudication_by_key = (
        {
            (item.case_id, item.unmatched_claim_id): item
            for item in adjudications.adjudications
        }
        if adjudications is not None
        else {}
    )
    unmatched_claim_keys = {
        (case.case_id, claim.unmatched_claim_id)
        for case in run.cases
        for claim in case.unmatched_claims
    }
    unknown_adjudications = adjudication_by_key.keys() - unmatched_claim_keys
    if unknown_adjudications:
        raise ValueError(
            "Adjudications reference unknown unmatched claims: "
            f"{sorted(unknown_adjudications)}."
        )
    unmatched_claim_by_key = {
        (case.case_id, claim.unmatched_claim_id): claim
        for case in run.cases
        for claim in case.unmatched_claims
    }
    for key, adjudication in adjudication_by_key.items():
        expected_digest = claim_content_sha256(unmatched_claim_by_key[key].claim)
        if adjudication.claim_content_sha256 != expected_digest:
            raise ValueError(
                "Adjudication claim-content digest does not match the unmatched "
                f"claim {key!r}."
            )

    if input_hashes is None:
        input_hashes = EvaluationInputHashes(
            hash_basis="canonical_model_json",
            benchmark_sha256=_canonical_model_sha256(benchmark),
            system_run_sha256=_canonical_model_sha256(run),
            adjudications_sha256=(
                _canonical_model_sha256(adjudications)
                if adjudications is not None
                else None
            ),
            adjudications_file_supplied=adjudications is not None,
        )
    elif input_hashes.adjudications_file_supplied != (adjudications is not None):
        raise ValueError(
            "Adjudication input hash presence must match the supplied adjudications."
        )

    results: list[dict[str, object]] = []
    incomplete_reasons: list[str] = []
    for case in benchmark.cases:
        system_case = run_cases[case.case_id]
        expected_claim_ids = {claim.claim_id for claim in case.expected_claims}
        predicted_claim_ids = {claim.claim_id for claim in system_case.claims}
        if expected_claim_ids != predicted_claim_ids:
            missing = sorted(expected_claim_ids - predicted_claim_ids)
            extra = sorted(predicted_claim_ids - expected_claim_ids)
            raise ValueError(
                f"Run claim IDs for {case.case_id!r} must match benchmark claims; "
                f"missing={missing}, extra={extra}."
            )

        unmatched_ids = {
            claim.unmatched_claim_id for claim in system_case.unmatched_claims
        }
        case_adjudications = {
            unmatched_id: adjudication_by_key[(case.case_id, unmatched_id)]
            for unmatched_id in unmatched_ids
            if (case.case_id, unmatched_id) in adjudication_by_key
        }
        if unmatched_ids and len(case_adjudications) != len(unmatched_ids):
            verification_result = None
            missing_adjudications = sorted(unmatched_ids - case_adjudications.keys())
            incomplete_reasons.append(
                f"{case.case_id}: unmatched claims require manual adjudication "
                f"({', '.join(missing_adjudications)})."
            )
        elif unmatched_ids:
            expected_by_id = {claim.claim_id: claim for claim in case.expected_claims}
            predicted_by_id = {claim.claim_id: claim for claim in system_case.claims}
            expected_statuses = [
                expected_by_id[claim_id].expected_status for claim_id in expected_by_id
            ]
            predicted_statuses = [
                predicted_by_id[claim_id].status for claim_id in expected_by_id
            ]
            for unmatched_claim in system_case.unmatched_claims:
                adjudication = case_adjudications[unmatched_claim.unmatched_claim_id]
                expected_statuses.append(adjudication.expected_status)
                predicted_statuses.append(unmatched_claim.status)
            verification_result = _verification_metrics_from_statuses(
                expected_statuses,
                predicted_statuses,
            )
        else:
            verification_result = verification_metrics(
                case.expected_claims,
                system_case.claims,
            )

        case_citations = citation_metrics(case, system_case)
        if not case_citations["complete"]:
            incomplete_reasons.append(
                f"{case.case_id}: citations for unmatched claims require "
                "benchmark citation annotations."
            )
        results.append(
            {
                "case_id": case.case_id,
                "retrieval": retrieval_metrics(
                    case.relevant_source_urls,
                    system_case.retrieved_source_urls,
                    ks,
                ),
                "verification": verification_result,
                "citations": case_citations,
                "unmatched_claims": [
                    claim.model_dump(mode="json")
                    for claim in system_case.unmatched_claims
                ],
                "unmatched_citations": [
                    citation.model_dump(mode="json")
                    for citation in system_case.citations
                    if citation.unmatched_claim_id is not None
                ],
            }
        )

    return EvaluationReport(
        run_id=run.run_id,
        benchmark_schema_version=benchmark.schema_version,
        k_values=ks,
        aggregation_policy="macro_mean_over_defined_cases",
        case_count=len(results),
        complete=not incomplete_reasons,
        incomplete_reasons=incomplete_reasons,
        adjudications_applied=(
            [item.model_dump(mode="json") for item in adjudications.adjudications]
            if adjudications is not None
            else []
        ),
        input_hashes=input_hashes,
        per_case=results,
        aggregate=_aggregate_metrics(results, ks),
    )
