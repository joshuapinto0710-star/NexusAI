import hashlib
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from evaluation.benchmark import (
    EvaluationBenchmark,
    ExpectedClaim,
    load_benchmark,
    validate_benchmark_data,
)
from evaluation.evaluate import main, run_evaluation
from evaluation.metrics import (
    citation_metrics,
    evaluate_run,
    retrieval_metrics,
    verification_metrics,
)
from evaluation.run_schemas import (
    EvaluationAdjudications,
    EvaluationRun,
    SystemCaseOutput,
    SystemCitationPrediction,
    SystemClaimPrediction,
    UnmatchedClaimAdjudication,
    UnmatchedSystemClaim,
    claim_content_sha256,
)

BENCHMARK_PATH = Path(__file__).parents[1] / "evaluation" / "test-cases.json"


def _benchmark_data():
    return json.loads(BENCHMARK_PATH.read_text(encoding="utf-8"))


def _case(case_id: str):
    benchmark = load_benchmark(BENCHMARK_PATH)
    return next(case for case in benchmark.cases if case.case_id == case_id)


def _subset_benchmark(*case_ids: str) -> EvaluationBenchmark:
    benchmark = load_benchmark(BENCHMARK_PATH)
    selected = [case for case in benchmark.cases if case.case_id in case_ids]
    return EvaluationBenchmark(schema_version=2, cases=selected)


def _prediction(claim: ExpectedClaim, status: str) -> SystemClaimPrediction:
    return SystemClaimPrediction(
        claim_id=claim.claim_id,
        claim=f"system prediction for {claim.claim_id}",
        status=status,
        source_urls=[],
        evidence_excerpt="",
        rationale="Deterministic test output.",
    )


def _system_case(
    case_id: str,
    statuses: dict[str, str],
    retrieved: list[str] | None = None,
    citations: list[tuple[str, str]] | None = None,
    unmatched_claims: list[UnmatchedSystemClaim] | None = None,
    unmatched_citations: list[tuple[str, str]] | None = None,
) -> SystemCaseOutput:
    case = _case(case_id)
    claims = [
        _prediction(claim, statuses[claim.claim_id]) for claim in case.expected_claims
    ]
    return SystemCaseOutput(
        case_id=case_id,
        retrieved_source_urls=retrieved or [],
        claims=claims,
        unmatched_claims=unmatched_claims or [],
        citations=[
            SystemCitationPrediction(claim_id=claim_id, source_url=url)
            for claim_id, url in (citations or [])
        ]
        + [
            SystemCitationPrediction(unmatched_claim_id=claim_id, source_url=url)
            for claim_id, url in (unmatched_citations or [])
        ],
    )


def _run(*cases: SystemCaseOutput) -> EvaluationRun:
    return EvaluationRun(
        run_id="deterministic-test-run",
        benchmark_schema_version=2,
        cases=list(cases),
    )


def test_valid_benchmark_loads_from_json():
    benchmark = load_benchmark(BENCHMARK_PATH)
    assert len(benchmark.cases) == 10
    assert benchmark.schema_version == 2
    assert benchmark.cases[0].relevant_source_urls == {
        "https://science.nasa.gov/climate-change/evidence/",
        "https://science.nasa.gov/climate-change/causes/",
    }


def test_expected_benchmark_claim_labels_remain_stable():
    benchmark = load_benchmark(BENCHMARK_PATH)
    labels = {
        case.case_id: {
            claim.claim_id: claim.expected_status for claim in case.expected_claims
        }
        for case in benchmark.cases
    }

    assert labels == {
        "human-warming-supported": {"claim-human-cause": "verified"},
        "record-year-temporal-conflict": {"claim-old-record": "contradicted"},
        "temperature-direction-numeric-contradiction": {
            "claim-temperature-fell": "contradicted"
        },
        "renewables-absolute-emissions-insufficient": {
            "claim-always-zero-emissions": "insufficient_evidence"
        },
        "unrelated-retrieved-source": {"claim-renewable-share": "unsupported"},
        "industrial-co2-increase-single-support": {"claim-co2-increase": "verified"},
        "eia-year-specific-total-energy-insufficient": {
            "claim-2025-energy-share": "insufficient_evidence"
        },
        "energy-vs-electricity-denominator": {"claim-total-energy-21": "contradicted"},
        "electricity-share-citation-association": {
            "claim-electricity-share": "verified"
        },
        "solar-driver-contradicted-multiple-sources": {
            "claim-solar-causes-recent-warming": "contradicted"
        },
    }


def test_all_benchmark_evidence_has_a_citation_annotation_or_exclusion():
    benchmark = load_benchmark(BENCHMARK_PATH)
    for case in benchmark.cases:
        evidence_count = sum(len(claim.evidence) for claim in case.expected_claims)
        assert evidence_count == (
            len(case.citation_associations) + len(case.citation_exclusions)
        )


def test_missing_required_citation_annotation_is_rejected():
    data = _benchmark_data()
    data["cases"][0]["citation_associations"].pop()
    with pytest.raises(ValidationError, match="requires a citation association"):
        validate_benchmark_data(data)


def test_intentional_citation_exclusion_satisfies_annotation_requirement():
    data = _benchmark_data()
    case = data["cases"][0]
    excluded = case["citation_associations"].pop()
    case["citation_exclusions"] = [
        {
            "claim_id": excluded["claim_id"],
            "source_url": excluded["source_url"],
            "excerpt": excluded["cited_excerpt"],
            "rationale": "This evidence is intentionally outside citation scoring.",
        }
    ]

    validated = validate_benchmark_data(data)

    assert len(validated.cases[0].citation_exclusions) == 1
    assert len(validated.cases[0].citation_associations) == 1


def test_evidence_cannot_be_both_annotated_and_excluded():
    data = _benchmark_data()
    association = data["cases"][0]["citation_associations"][0]
    data["cases"][0]["citation_exclusions"] = [
        {
            "claim_id": association["claim_id"],
            "source_url": association["source_url"],
            "excerpt": association["cited_excerpt"],
            "rationale": "This conflicting exclusion should be rejected.",
        }
    ]
    with pytest.raises(ValidationError, match="both a citation annotation"):
        validate_benchmark_data(data)


def test_duplicate_case_ids_are_rejected():
    data = _benchmark_data()
    data["cases"][1]["case_id"] = data["cases"][0]["case_id"]
    with pytest.raises(ValidationError, match="case IDs must be unique"):
        validate_benchmark_data(data)


def test_missing_research_question_is_rejected():
    data = _benchmark_data()
    data["cases"][0]["research_question"] = "  "
    with pytest.raises(ValidationError, match="non-whitespace text"):
        validate_benchmark_data(data)


def test_invalid_source_url_is_rejected():
    data = _benchmark_data()
    data["cases"][0]["sources"][0]["url"] = "http://[bad/a"
    with pytest.raises(ValidationError, match="valid absolute HTTP"):
        validate_benchmark_data(data)


def test_missing_evidence_is_rejected():
    data = _benchmark_data()
    data["cases"][0]["sources"][0]["evidence_excerpts"] = []
    with pytest.raises(ValidationError):
        validate_benchmark_data(data)


def test_blank_evidence_excerpt_is_rejected():
    data = _benchmark_data()
    data["cases"][0]["sources"][0]["evidence_excerpts"][0] = "   "
    with pytest.raises(ValidationError, match="non-whitespace text"):
        validate_benchmark_data(data)


def test_invalid_verification_status_is_rejected():
    data = _benchmark_data()
    data["cases"][0]["expected_claims"][0]["expected_status"] = "maybe"
    with pytest.raises(ValidationError):
        validate_benchmark_data(data)


def test_unknown_supporting_source_url_is_rejected():
    data = _benchmark_data()
    claim = data["cases"][0]["expected_claims"][0]
    unknown_url = "https://unknown.example/evidence"
    claim["expected_supporting_source_urls"] = [
        unknown_url,
        "https://science.nasa.gov/climate-change/causes/",
    ]
    claim["evidence"][0]["source_url"] = unknown_url
    with pytest.raises(ValidationError, match="absent from this case"):
        validate_benchmark_data(data)


def test_invalid_citation_association_is_rejected():
    data = _benchmark_data()
    data["cases"][0]["citation_associations"][0]["claim_id"] = "missing-claim"
    with pytest.raises(ValidationError, match="unknown claim"):
        validate_benchmark_data(data)


def test_citation_relation_must_match_annotated_evidence():
    data = _benchmark_data()
    association = data["cases"][0]["citation_associations"][0]
    association["expected_relation"] = "unrelated"
    association["citation_relevant"] = False
    association["citation_supports_claim"] = False
    with pytest.raises(ValidationError, match="relation must match"):
        validate_benchmark_data(data)


def test_empty_benchmark_is_rejected():
    with pytest.raises(ValidationError, match="at least 1 item"):
        validate_benchmark_data({"schema_version": 2, "cases": []})


def test_temporal_conflict_uses_documented_source_specific_policy():
    case = _case("record-year-temporal-conflict")
    claim = case.expected_claims[0]
    assert claim.expected_status == "contradicted"
    assert {item.relation for item in claim.evidence} == {"supports", "contradicts"}
    assert case.adjudication_policy
    assert "specificity" in case.adjudication_policy
    assert "If recency" in case.adjudication_policy


def test_conflicting_evidence_requires_adjudication_policy():
    data = _benchmark_data()
    temporal_case = next(
        case
        for case in data["cases"]
        if case["case_id"] == "record-year-temporal-conflict"
    )
    temporal_case["adjudication_policy"] = None
    with pytest.raises(ValidationError, match="require an adjudication policy"):
        validate_benchmark_data(data)


def test_case_six_marks_narrower_second_source_insufficient():
    case = _case("industrial-co2-increase-single-support")
    claim = case.expected_claims[0]
    assert claim.expected_status == "verified"
    assert claim.expected_supporting_source_urls == [
        "https://science.nasa.gov/climate-change/evidence/"
    ]
    assert [item.relation for item in claim.evidence] == [
        "supports",
        "insufficient",
    ]
    assert case.citation_associations[1].citation_relevant
    assert not case.citation_associations[1].citation_supports_claim


def test_multiple_source_contradiction_category_is_accurate():
    case = _case("solar-driver-contradicted-multiple-sources")
    assert "multiple-sources-contradict" in case.categories
    assert "multiple-sources-conflict" not in case.categories
    assert all(
        evidence.relation == "contradicts"
        for evidence in case.expected_claims[0].evidence
    )


def test_capture_dates_are_not_claimed_without_independent_provenance():
    data = _benchmark_data()
    assert all(
        "captured_at" not in source
        for case in data["cases"]
        for source in case["sources"]
    )


def test_run_schema_rejects_ground_truth_fields():
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        EvaluationRun.model_validate(
            {
                "run_id": "r1",
                "benchmark_schema_version": 2,
                "cases": [],
                "expected_claims": [],
            }
        )


def test_system_claim_cannot_carry_expected_labels_or_sources():
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        EvaluationRun.model_validate(
            {
                "run_id": "r1",
                "benchmark_schema_version": 2,
                "cases": [
                    {
                        "case_id": "human-warming-supported",
                        "retrieved_source_urls": [],
                        "claims": [
                            {
                                "claim_id": "claim-human-cause",
                                "claim": "System-produced claim.",
                                "status": "verified",
                                "source_urls": [],
                                "evidence_excerpt": "",
                                "rationale": "System-produced rationale.",
                                "expected_status": "verified",
                                "expected_supporting_source_urls": [],
                            }
                        ],
                        "unmatched_claims": [],
                        "citations": [],
                    }
                ],
            }
        )


def test_run_schema_rejects_missing_output_fields():
    with pytest.raises(ValidationError):
        EvaluationRun.model_validate(
            {
                "run_id": "r1",
                "benchmark_schema_version": 2,
                "cases": [{"case_id": "case1"}],
            }
        )


def test_unmatched_system_claim_is_explicit_and_citation_can_reference_it():
    case = _case("human-warming-supported")
    unmatched = UnmatchedSystemClaim(
        unmatched_claim_id="generated-claim-1",
        claim="An additional generated claim.",
        status="unsupported",
        source_urls=[],
        evidence_excerpt="",
        rationale="Not aligned with a benchmark claim.",
    )

    system_case = _system_case(
        case.case_id,
        {case.expected_claims[0].claim_id: "verified"},
        unmatched_claims=[unmatched],
        unmatched_citations=[("generated-claim-1", "https://example.test/source")],
    )

    assert system_case.unmatched_claims == [unmatched]
    assert system_case.citations[0].unmatched_claim_id == "generated-claim-1"
    assert system_case.citations[0].claim_id is None


def test_claim_content_digest_uses_unicode_and_whitespace_normalization():
    assert claim_content_sha256("  Ａ   claim\ntext  ") == claim_content_sha256(
        "A claim text"
    )
    assert claim_content_sha256("A claim text") != claim_content_sha256("a claim text")


def test_system_output_rejects_expected_label_on_unmatched_claim():
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        UnmatchedSystemClaim.model_validate(
            {
                "unmatched_claim_id": "generated-claim-1",
                "claim": "An additional generated claim.",
                "status": "unsupported",
                "source_urls": [],
                "evidence_excerpt": "",
                "rationale": "System-produced rationale.",
                "expected_status": "unsupported",
            }
        )


def test_duplicate_conflicting_adjudications_are_rejected():
    adjudication = {
        "case_id": "case-1",
        "unmatched_claim_id": "claim-1",
        "claim_content_sha256": claim_content_sha256("Claim text."),
        "expected_status": "unsupported",
        "adjudicator": "reviewer-1",
        "rationale": "First label.",
    }

    with pytest.raises(ValidationError, match="must be unique"):
        EvaluationAdjudications.model_validate(
            {
                "run_id": "run-1",
                "adjudications": [
                    adjudication,
                    {**adjudication, "expected_status": "verified"},
                ],
            }
        )


def test_malformed_adjudication_status_is_rejected():
    with pytest.raises(ValidationError):
        UnmatchedClaimAdjudication.model_validate(
            {
                "case_id": "case-1",
                "unmatched_claim_id": "claim-1",
                "claim_content_sha256": claim_content_sha256("Claim text."),
                "expected_status": "maybe",
                "adjudicator": "reviewer-1",
                "rationale": "Invalid label.",
            }
        )


def test_malformed_adjudication_claim_digest_is_rejected():
    with pytest.raises(ValidationError):
        UnmatchedClaimAdjudication.model_validate(
            {
                "case_id": "case-1",
                "unmatched_claim_id": "claim-1",
                "claim_content_sha256": "not-a-sha256",
                "expected_status": "unsupported",
                "adjudicator": "reviewer-1",
                "rationale": "Invalid digest.",
            }
        )


def test_unmatched_claim_metrics_are_incomplete_until_adjudicated():
    case = _case("human-warming-supported")
    unmatched = UnmatchedSystemClaim(
        unmatched_claim_id="generated-claim-1",
        claim="An additional generated claim.",
        status="unsupported",
        source_urls=[],
        evidence_excerpt="",
        rationale="Not aligned with a benchmark claim.",
    )
    run = _run(
        _system_case(
            case.case_id,
            {"claim-human-cause": "verified"},
            unmatched_claims=[unmatched],
            unmatched_citations=[
                ("generated-claim-1", "https://example.test/source"),
                ("generated-claim-1", "https://example.test/source"),
            ],
        )
    )

    report = evaluate_run(_subset_benchmark(case.case_id), run, [1])
    case_result = report.per_case[0]

    assert not report.complete
    assert case_result["verification"] is None
    assert case_result["citations"]["complete"] is False
    assert case_result["citations"]["citation_relevance_precision"] is None
    assert case_result["citations"]["citation_support_precision"] is None
    assert case_result["citations"]["citation_completeness"] is None
    assert case_result["citations"]["incorrect_association_rate"] is None
    assert case_result["citations"]["predicted_unique_association_count"] == 0
    assert case_result["citations"]["unmatched_claim_citation_count"] == 1
    assert case_result["unmatched_claims"][0]["unmatched_claim_id"] == (
        "generated-claim-1"
    )
    serialized = report.model_dump(mode="json")
    unmatched_citations = serialized["per_case"][0]["unmatched_citations"]
    assert len(unmatched_citations) == 2
    assert all(
        citation["unmatched_claim_id"] == "generated-claim-1"
        and citation["claim_id"] is None
        and citation["source_url"] == "https://example.test/source"
        for citation in unmatched_citations
    )


def test_separate_manual_adjudication_completes_unmatched_claim_verification():
    case = _case("human-warming-supported")
    unmatched = UnmatchedSystemClaim(
        unmatched_claim_id="generated-claim-1",
        claim="An additional generated claim.",
        status="unsupported",
        source_urls=[],
        evidence_excerpt="",
        rationale="Not aligned with a benchmark claim.",
    )
    run = _run(
        _system_case(
            case.case_id,
            {"claim-human-cause": "verified"},
            unmatched_claims=[unmatched],
        )
    )
    adjudications = EvaluationAdjudications(
        run_id=run.run_id,
        adjudications=[
            UnmatchedClaimAdjudication(
                case_id=case.case_id,
                unmatched_claim_id="generated-claim-1",
                claim_content_sha256=claim_content_sha256(unmatched.claim),
                expected_status="unsupported",
                adjudicator="reviewer-1",
                rationale="Manually reviewed against the evidence available for this run.",
            )
        ],
    )

    report = evaluate_run(
        _subset_benchmark(case.case_id),
        run,
        [1],
        adjudications,
    )

    assert report.complete
    assert report.adjudications_applied[0]["adjudicator"] == "reviewer-1"
    assert report.per_case[0]["verification"]["claim_count"] == 2
    assert report.per_case[0]["verification"]["status_accuracy"] == 1.0
    assert report.per_case[0]["citations"]["scope"] == "benchmark_mapped_claims"


def test_stale_adjudication_digest_is_rejected_after_claim_text_changes():
    case = _case("human-warming-supported")
    unmatched = UnmatchedSystemClaim(
        unmatched_claim_id="generated-claim-1",
        claim="Current claim text.",
        status="unsupported",
        source_urls=[],
        evidence_excerpt="",
        rationale="Not mapped.",
    )
    run = _run(
        _system_case(
            case.case_id,
            {"claim-human-cause": "verified"},
            unmatched_claims=[unmatched],
        )
    )
    adjudications = EvaluationAdjudications(
        run_id=run.run_id,
        adjudications=[
            UnmatchedClaimAdjudication(
                case_id=case.case_id,
                unmatched_claim_id=unmatched.unmatched_claim_id,
                claim_content_sha256=claim_content_sha256("Previous claim text."),
                expected_status="unsupported",
                adjudicator="reviewer-1",
                rationale="Label was created for the previous text.",
            )
        ],
    )

    with pytest.raises(ValueError, match="claim-content digest"):
        evaluate_run(_subset_benchmark(case.case_id), run, [1], adjudications)


def test_adjudication_for_a_different_run_id_is_rejected():
    case = _case("human-warming-supported")
    unmatched = UnmatchedSystemClaim(
        unmatched_claim_id="generated-claim-1",
        claim="An additional generated claim.",
        status="unsupported",
        source_urls=[],
        evidence_excerpt="",
        rationale="Not mapped.",
    )
    run = _run(
        _system_case(
            case.case_id,
            {"claim-human-cause": "verified"},
            unmatched_claims=[unmatched],
        )
    )
    adjudications = EvaluationAdjudications(
        run_id="different-run",
        adjudications=[
            UnmatchedClaimAdjudication(
                case_id=case.case_id,
                unmatched_claim_id=unmatched.unmatched_claim_id,
                claim_content_sha256=claim_content_sha256(unmatched.claim),
                expected_status="unsupported",
                adjudicator="reviewer-1",
                rationale="Reviewed.",
            )
        ],
    )

    with pytest.raises(ValueError, match="run_id must match"):
        evaluate_run(_subset_benchmark(case.case_id), run, [1], adjudications)


def test_adjudication_for_unknown_unmatched_claim_is_rejected():
    case = _case("human-warming-supported")
    run = _run(
        _system_case(
            case.case_id,
            {"claim-human-cause": "verified"},
        )
    )
    adjudications = EvaluationAdjudications(
        run_id=run.run_id,
        adjudications=[
            UnmatchedClaimAdjudication(
                case_id=case.case_id,
                unmatched_claim_id="not-in-run",
                claim_content_sha256=claim_content_sha256("absent claim"),
                expected_status="unsupported",
                adjudicator="reviewer-1",
                rationale="This label must not be applied to an absent claim.",
            )
        ],
    )

    with pytest.raises(ValueError, match="unknown unmatched claims"):
        evaluate_run(_subset_benchmark(case.case_id), run, [1], adjudications)


def test_partial_adjudication_keeps_multiple_unmatched_claims_unscored():
    case = _case("human-warming-supported")
    unmatched_claims = [
        UnmatchedSystemClaim(
            unmatched_claim_id=f"generated-claim-{index}",
            claim=f"Additional claim {index}.",
            status="unsupported",
            source_urls=[],
            evidence_excerpt="",
            rationale="Not mapped to a benchmark claim.",
        )
        for index in (1, 2)
    ]
    run = _run(
        _system_case(
            case.case_id,
            {"claim-human-cause": "verified"},
            unmatched_claims=unmatched_claims,
        )
    )
    adjudications = EvaluationAdjudications(
        run_id=run.run_id,
        adjudications=[
            UnmatchedClaimAdjudication(
                case_id=case.case_id,
                unmatched_claim_id="generated-claim-1",
                claim_content_sha256=claim_content_sha256("Additional claim 1."),
                expected_status="unsupported",
                adjudicator="reviewer-1",
                rationale="First claim reviewed.",
            )
        ],
    )

    report = evaluate_run(
        _subset_benchmark(case.case_id),
        run,
        [1],
        adjudications,
    )

    assert not report.complete
    assert report.per_case[0]["verification"] is None
    assert report.per_case[0]["citations"]["complete"] is True
    assert report.per_case[0]["citations"]["scope"] == "benchmark_mapped_claims"
    assert any("generated-claim-2" in reason for reason in report.incomplete_reasons)


def test_retrieval_perfect_ranking():
    result = retrieval_metrics(
        {"https://example.test/a", "https://example.test/b"},
        ["https://example.test/a", "https://example.test/b"],
        [1, 2],
    )
    assert result["precision_at_k"] == {"1": 1.0, "2": 1.0}
    assert result["recall_at_k"] == {"1": 0.5, "2": 1.0}
    assert result["hit_rate_at_k"] == {"1": 1.0, "2": 1.0}
    assert result["mrr"] == 1.0


def test_precision_at_k_uses_fixed_k_when_fewer_sources_are_retrieved():
    result = retrieval_metrics(
        {"https://example.test/relevant"},
        ["https://example.test/relevant"],
        [3],
    )

    assert result["precision_at_k"]["3"] == pytest.approx(1 / 3)
    assert result["recall_at_k"]["3"] == 1.0
    assert result["hit_rate_at_k"]["3"] == 1.0


def test_contradictory_evidence_source_is_relevant_for_retrieval():
    case = _case("solar-driver-contradicted-multiple-sources")
    contradictory_url = case.expected_claims[0].expected_contradicting_source_urls[0]

    result = retrieval_metrics(case.relevant_source_urls, [contradictory_url], [1])

    assert result["precision_at_k"]["1"] == 1.0
    assert result["recall_at_k"]["1"] == pytest.approx(1 / 2)


def test_retrieval_completely_irrelevant_results_score_zero():
    result = retrieval_metrics(
        {"https://example.test/relevant"},
        ["https://example.test/other"],
        [1, 3],
    )
    assert result["precision_at_k"] == {"1": 0.0, "3": 0.0}
    assert result["recall_at_k"] == {"1": 0.0, "3": 0.0}
    assert result["hit_rate_at_k"] == {"1": 0.0, "3": 0.0}
    assert result["mrr"] == 0.0


def test_retrieval_partial_results_and_multiple_cutoffs():
    result = retrieval_metrics(
        {"https://example.test/a", "https://example.test/b"},
        ["https://example.test/x", "https://example.test/b"],
        [1, 2],
    )
    assert result["precision_at_k"] == {"1": 0.0, "2": 0.5}
    assert result["recall_at_k"] == {"1": 0.0, "2": 0.5}
    assert result["hit_rate_at_k"] == {"1": 0.0, "2": 1.0}
    assert result["mrr"] == 0.5


def test_retrieval_deduplicates_canonical_urls_before_ranking():
    result = retrieval_metrics(
        {"https://example.test/a", "https://example.test/b"},
        [
            "https://example.test/x",
            "https://example.test/a/?utm_source=test#section",
            "https://example.test/a",
        ],
        [2],
    )
    assert result["retrieved_unique_source_count"] == 2
    assert result["precision_at_k"]["2"] == 0.5
    assert result["mrr"] == 0.5


def test_empty_retrieval_is_zero_when_ground_truth_exists():
    result = retrieval_metrics({"https://example.test/a"}, [], [1, 3])
    assert result["retrieved_unique_source_count"] == 0
    assert result["precision_at_k"] == {"1": 0.0, "3": 0.0}
    assert result["recall_at_k"] == {"1": 0.0, "3": 0.0}
    assert result["hit_rate_at_k"] == {"1": 0.0, "3": 0.0}
    assert result["mrr"] == 0.0


def test_retrieval_metrics_are_undefined_without_relevant_sources():
    result = retrieval_metrics(set(), ["https://example.test/a"], [1])
    assert result["precision_at_k"]["1"] is None
    assert result["recall_at_k"]["1"] is None
    assert result["hit_rate_at_k"]["1"] is None
    assert result["mrr"] is None


def test_invalid_k_values_are_rejected():
    with pytest.raises(ValueError, match="positive integers"):
        retrieval_metrics(set(), [], [0])
    with pytest.raises(ValueError, match="unique"):
        retrieval_metrics(set(), [], [1, 1])


def test_verification_handles_all_four_statuses_distinctly():
    expected_cases = [
        ("human-warming-supported", "verified"),
        ("solar-driver-contradicted-multiple-sources", "contradicted"),
        ("unrelated-retrieved-source", "unsupported"),
        ("eia-year-specific-total-energy-insufficient", "insufficient_evidence"),
    ]
    claims = [_case(case_id).expected_claims[0] for case_id, _ in expected_cases]
    predictions = [
        _prediction(claim, status) for claim, (_, status) in zip(claims, expected_cases)
    ]
    result = verification_metrics(claims, predictions)
    assert result["status_accuracy"] == 1.0
    for status in ("verified", "contradicted", "unsupported", "insufficient_evidence"):
        assert result["per_status"][status]["true_positive"] == 1
        assert result["confusion_matrix"][status][status] == 1


def test_false_verification_and_abstention_are_not_successes():
    expected_cases = [
        ("human-warming-supported", "insufficient_evidence"),
        ("solar-driver-contradicted-multiple-sources", "verified"),
        ("unrelated-retrieved-source", "insufficient_evidence"),
        ("eia-year-specific-total-energy-insufficient", "insufficient_evidence"),
    ]
    claims = [_case(case_id).expected_claims[0] for case_id, _ in expected_cases]
    predictions = [
        _prediction(claim, status) for claim, (_, status) in zip(claims, expected_cases)
    ]
    result = verification_metrics(claims, predictions)
    assert result["status_accuracy"] == 0.25
    assert result["verification_precision"] == 0.0
    assert result["verification_recall"] == 0.0
    assert result["verification_f1"] == 0.0
    assert result["false_discovery_rate"] == 1.0
    assert result["per_status"]["contradicted"]["false_negative"] == 1
    assert result["per_status"]["unsupported"]["false_negative"] == 1


def test_contradiction_detection_metrics():
    case = _case("solar-driver-contradicted-multiple-sources")
    result = verification_metrics(
        case.expected_claims,
        [_prediction(case.expected_claims[0], "contradicted")],
    )
    assert result["per_status"]["contradicted"]["precision"] == 1.0
    assert result["per_status"]["contradicted"]["recall"] == 1.0
    assert result["per_status"]["contradicted"]["f1"] == 1.0


def test_confusion_matrix_rows_are_actual_and_columns_are_predicted():
    actual_verified = _case("human-warming-supported").expected_claims[0]
    actual_contradicted = _case(
        "solar-driver-contradicted-multiple-sources"
    ).expected_claims[0]
    predictions = [
        _prediction(actual_verified, "contradicted"),
        _prediction(actual_contradicted, "verified"),
    ]

    result = verification_metrics(
        [actual_verified, actual_contradicted],
        predictions,
    )

    assert result["confusion_matrix"]["verified"]["contradicted"] == 1
    assert result["confusion_matrix"]["contradicted"]["verified"] == 1
    assert result["confusion_matrix"]["contradicted"]["contradicted"] == 0
    assert result["confusion_matrix"]["verified"]["verified"] == 0


def test_verification_with_no_predicted_positive_has_undefined_precision():
    case = _case("human-warming-supported")
    result = verification_metrics(
        case.expected_claims,
        [_prediction(case.expected_claims[0], "insufficient_evidence")],
    )
    assert result["verification_precision"] is None
    assert result["verification_recall"] == 0.0
    assert result["verification_f1"] == 0.0
    assert result["false_discovery_rate"] is None


def test_insufficient_evidence_is_not_collapsed_into_unsupported():
    case = _case("eia-year-specific-total-energy-insufficient")
    result = verification_metrics(
        case.expected_claims,
        [_prediction(case.expected_claims[0], "unsupported")],
    )
    assert result["status_accuracy"] == 0.0
    assert result["per_status"]["unsupported"]["false_positive"] == 1
    assert result["per_status"]["insufficient_evidence"]["false_negative"] == 1


def test_missing_claim_predictions_are_rejected():
    case = _case("human-warming-supported")
    with pytest.raises(ValueError, match="do not match benchmark claim IDs"):
        verification_metrics(case.expected_claims, [])


def test_relevant_but_contradictory_citation_is_relevant_not_supportive():
    case = _case("solar-driver-contradicted-multiple-sources")
    association = case.citation_associations[0]
    system_case = _system_case(
        case.case_id,
        {case.expected_claims[0].claim_id: "contradicted"},
        retrieved=[association.source_url],
        citations=[(association.claim_id, association.source_url)],
    )
    result = citation_metrics(case, system_case)
    assert result["citation_relevance_precision"] == 1.0
    assert result["citation_support_precision"] == 0.0
    assert result["citation_completeness"] == 0.5
    assert result["incorrect_association_rate"] == 0.0


def test_relevant_supportive_citation_scores_for_relevance_and_support():
    case = _case("human-warming-supported")
    association = case.citation_associations[0]
    system_case = _system_case(
        case.case_id,
        {case.expected_claims[0].claim_id: "verified"},
        retrieved=[association.source_url],
        citations=[(association.claim_id, association.source_url)],
    )
    result = citation_metrics(case, system_case)
    assert result["citation_relevance_precision"] == 1.0
    assert result["citation_support_precision"] == 1.0
    assert result["citation_completeness"] == 0.5
    assert result["incorrect_association_rate"] == 0.0


def test_duplicate_citations_and_canonical_duplicate_urls_count_once():
    case = _case("human-warming-supported")
    association = case.citation_associations[0]
    citation_url = association.source_url
    system_case = _system_case(
        case.case_id,
        {case.expected_claims[0].claim_id: "verified"},
        retrieved=[
            citation_url,
            citation_url + "?utm_source=duplicate#section",
        ],
        citations=[
            (association.claim_id, citation_url),
            (association.claim_id, citation_url),
        ],
    )

    result = citation_metrics(case, system_case)

    assert result["predicted_unique_association_count"] == 1
    assert result["citation_relevance_precision"] == 1.0
    assert result["citation_support_precision"] == 1.0


def test_citation_precision_counts_correct_and_incorrect_associations():
    case = _case("human-warming-supported")
    association = case.citation_associations[0]
    unrelated_url = "https://unrelated.example/source"
    system_case = _system_case(
        case.case_id,
        {case.expected_claims[0].claim_id: "verified"},
        retrieved=[association.source_url, unrelated_url],
        citations=[
            (association.claim_id, association.source_url),
            (association.claim_id, unrelated_url),
        ],
    )

    result = citation_metrics(case, system_case)

    assert result["citation_relevance_precision"] == 0.5
    assert result["citation_support_precision"] == 0.5
    assert result["incorrect_association_rate"] == 0.5


def test_unrelated_citation_is_an_incorrect_association():
    case = _case("unrelated-retrieved-source")
    association = case.citation_associations[0]
    system_case = _system_case(
        case.case_id,
        {case.expected_claims[0].claim_id: "unsupported"},
        retrieved=[association.source_url],
        citations=[(association.claim_id, association.source_url)],
    )
    result = citation_metrics(case, system_case)
    assert result["citation_relevance_precision"] == 0.0
    assert result["citation_support_precision"] == 0.0
    assert result["citation_completeness"] is None
    assert result["incorrect_association_rate"] == 1.0


def test_missing_citations_have_zero_completeness_and_undefined_precision():
    case = _case("human-warming-supported")
    system_case = _system_case(
        case.case_id,
        {case.expected_claims[0].claim_id: "verified"},
    )
    result = citation_metrics(case, system_case)
    assert result["citation_relevance_precision"] is None
    assert result["citation_support_precision"] is None
    assert result["citation_completeness"] == 0.0
    assert result["incorrect_association_rate"] is None


def test_unretrieved_but_known_citation_is_not_counted_as_grounded():
    case = _case("human-warming-supported")
    association = case.citation_associations[0]
    system_case = _system_case(
        case.case_id,
        {case.expected_claims[0].claim_id: "verified"},
        retrieved=[],
        citations=[(association.claim_id, association.source_url)],
    )
    result = citation_metrics(case, system_case)
    assert result["citation_relevance_precision"] == 0.0
    assert result["citation_support_precision"] == 0.0
    assert result["incorrect_association_rate"] == 1.0


def test_aggregation_reports_undefined_denominators_explicitly():
    benchmark = _subset_benchmark(
        "human-warming-supported",
        "unrelated-retrieved-source",
    )
    run = _run(
        _system_case(
            "human-warming-supported",
            {"claim-human-cause": "verified"},
            retrieved=[],
        ),
        _system_case(
            "unrelated-retrieved-source",
            {"claim-renewable-share": "unsupported"},
            retrieved=[],
        ),
    )
    report = evaluate_run(benchmark, run, [1])
    precision = report.aggregate["retrieval"]["precision_at_k"]["1"]
    assert report.input_hashes.hash_basis == "canonical_model_json"
    assert precision == {
        "value": 0.0,
        "defined_case_count": 1,
        "undefined_case_count": 1,
    }
    assert report.case_count == 2
    assert len(report.per_case) == 2


def test_aggregate_citation_completeness_and_missing_denominators():
    benchmark = _subset_benchmark(
        "human-warming-supported",
        "unrelated-retrieved-source",
    )
    run = _run(
        _system_case(
            "human-warming-supported",
            {"claim-human-cause": "verified"},
        ),
        _system_case(
            "unrelated-retrieved-source",
            {"claim-renewable-share": "unsupported"},
        ),
    )
    report = evaluate_run(benchmark, run, [1])
    metric = report.aggregate["citations"]["citation_completeness"]
    assert metric == {
        "value": 0.0,
        "defined_case_count": 1,
        "undefined_case_count": 1,
    }


def test_aggregation_is_undefined_when_every_case_has_no_relevant_sources():
    benchmark = _subset_benchmark("unrelated-retrieved-source")
    run = _run(
        _system_case(
            "unrelated-retrieved-source",
            {"claim-renewable-share": "unsupported"},
        )
    )

    report = evaluate_run(benchmark, run, [1])

    retrieval_metric = report.aggregate["retrieval"]["precision_at_k"]["1"]
    citation_metric = report.aggregate["citations"]["citation_completeness"]
    assert retrieval_metric == {
        "value": None,
        "defined_case_count": 0,
        "undefined_case_count": 1,
    }
    assert citation_metric == {
        "value": None,
        "defined_case_count": 0,
        "undefined_case_count": 1,
    }


def test_incomplete_or_extra_run_cases_are_rejected():
    benchmark = _subset_benchmark("human-warming-supported")
    missing = _run(
        _system_case(
            "unrelated-retrieved-source",
            {"claim-renewable-share": "unsupported"},
        )
    )
    with pytest.raises(ValueError, match="missing"):
        evaluate_run(benchmark, missing)
    extra = _run(
        _system_case(
            "human-warming-supported",
            {"claim-human-cause": "verified"},
        ),
        _system_case(
            "unrelated-retrieved-source",
            {"claim-renewable-share": "unsupported"},
        ),
    )
    with pytest.raises(ValueError, match="extra"):
        evaluate_run(benchmark, extra)


def test_run_claim_ids_must_cover_benchmark_claims():
    benchmark = _subset_benchmark("human-warming-supported")
    case = SystemCaseOutput(
        case_id="human-warming-supported",
        retrieved_source_urls=[],
        claims=[],
        unmatched_claims=[],
        citations=[],
    )
    with pytest.raises(ValueError, match="missing"):
        evaluate_run(benchmark, _run(case))


def test_run_evaluation_reads_separate_inputs_and_optional_output(tmp_path):
    benchmark = _subset_benchmark("human-warming-supported")
    benchmark_path = tmp_path / "benchmark.json"
    benchmark_path.write_text(
        json.dumps(benchmark.model_dump(mode="json")),
        encoding="utf-8",
    )
    run = _run(
        _system_case(
            "human-warming-supported",
            {"claim-human-cause": "verified"},
            retrieved=["https://science.nasa.gov/climate-change/evidence/"],
        )
    )
    run_path = tmp_path / "system-run.json"
    run_path.write_text(json.dumps(run.model_dump(mode="json")), encoding="utf-8")
    result_path = tmp_path / "metrics.json"

    report = run_evaluation(benchmark_path, run_path, result_path, [1])

    assert report["run_id"] == "deterministic-test-run"
    assert report["benchmark_schema_version"] == 2
    assert report["input_hashes"] == {
        "hash_basis": "raw_file_bytes",
        "benchmark_sha256": hashlib.sha256(benchmark_path.read_bytes()).hexdigest(),
        "system_run_sha256": hashlib.sha256(run_path.read_bytes()).hexdigest(),
        "adjudications_sha256": None,
        "adjudications_file_supplied": False,
    }
    assert result_path.exists()
    assert json.loads(result_path.read_text(encoding="utf-8")) == report


def test_run_evaluation_loads_manual_adjudications_from_separate_file(tmp_path):
    case = _case("human-warming-supported")
    benchmark = _subset_benchmark(case.case_id)
    benchmark_path = tmp_path / "benchmark.json"
    benchmark_path.write_text(
        json.dumps(benchmark.model_dump(mode="json")),
        encoding="utf-8",
    )
    unmatched = UnmatchedSystemClaim(
        unmatched_claim_id="generated-claim-1",
        claim="An additional generated claim.",
        status="unsupported",
        source_urls=[],
        evidence_excerpt="",
        rationale="Not aligned with a benchmark claim.",
    )
    run = _run(
        _system_case(
            case.case_id,
            {"claim-human-cause": "verified"},
            unmatched_claims=[unmatched],
        )
    )
    run_path = tmp_path / "system-run.json"
    run_path.write_text(json.dumps(run.model_dump(mode="json")), encoding="utf-8")
    adjudications = EvaluationAdjudications(
        run_id=run.run_id,
        adjudications=[
            UnmatchedClaimAdjudication(
                case_id=case.case_id,
                unmatched_claim_id="generated-claim-1",
                claim_content_sha256=claim_content_sha256(unmatched.claim),
                expected_status="unsupported",
                adjudicator="reviewer-1",
                rationale="Human reviewed the claim against its evidence.",
            )
        ],
    )
    adjudications_path = tmp_path / "adjudications.json"
    adjudications_path.write_text(
        json.dumps(adjudications.model_dump(mode="json")),
        encoding="utf-8",
    )

    report = run_evaluation(
        benchmark_path,
        run_path,
        k_values=[1],
        adjudications_path=adjudications_path,
    )

    assert report["complete"] is True
    assert report["input_hashes"]["adjudications_file_supplied"] is True
    assert (
        report["input_hashes"]["adjudications_sha256"]
        == hashlib.sha256(adjudications_path.read_bytes()).hexdigest()
    )
    assert report["adjudications_applied"][0]["unmatched_claim_id"] == (
        "generated-claim-1"
    )
    assert report["per_case"][0]["verification"]["status_accuracy"] == 1.0


def test_empty_adjudication_file_is_distinct_from_absent_file(tmp_path):
    case = _case("human-warming-supported")
    benchmark = _subset_benchmark(case.case_id)
    benchmark_path = tmp_path / "benchmark.json"
    benchmark_path.write_text(
        json.dumps(benchmark.model_dump(mode="json")),
        encoding="utf-8",
    )
    run = _run(
        _system_case(
            case.case_id,
            {"claim-human-cause": "verified"},
        )
    )
    run_path = tmp_path / "system-run.json"
    run_path.write_text(json.dumps(run.model_dump(mode="json")), encoding="utf-8")
    adjudications_path = tmp_path / "empty-adjudications.json"
    adjudications_path.write_text(
        json.dumps({"run_id": run.run_id, "adjudications": []}),
        encoding="utf-8",
    )

    report = run_evaluation(
        benchmark_path,
        run_path,
        k_values=[1],
        adjudications_path=adjudications_path,
    )

    assert report["input_hashes"]["adjudications_file_supplied"] is True
    assert (
        report["input_hashes"]["adjudications_sha256"]
        == hashlib.sha256(adjudications_path.read_bytes()).hexdigest()
    )
    assert report["adjudications_applied"] == []


def test_ground_truth_file_cannot_be_used_as_system_run(tmp_path):
    benchmark = _subset_benchmark("human-warming-supported")
    benchmark_path = tmp_path / "benchmark.json"
    benchmark_path.write_text(
        json.dumps(benchmark.model_dump(mode="json")),
        encoding="utf-8",
    )
    with pytest.raises(ValidationError):
        EvaluationRun.model_validate(benchmark.model_dump(mode="json"))


def test_evaluator_requires_an_explicit_system_run(monkeypatch):
    monkeypatch.setattr(
        "sys.argv",
        ["evaluation.evaluate", "--benchmark", str(BENCHMARK_PATH)],
    )

    with pytest.raises(SystemExit) as error:
        main()

    assert error.value.code == 2
    with pytest.raises(TypeError):
        run_evaluation(BENCHMARK_PATH)
