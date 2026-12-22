import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from evaluation.aligned_evaluate import run_aligned_evaluation
from evaluation.alignment import (
    AlignmentReview,
    AlignmentReviewCase,
    ClaimAlignmentArtifact,
    ExpectedClaimDecision,
    GeneratedClaimDecision,
    artifact_sha256,
    canonical_json_bytes,
    create_alignment_draft,
    create_review_template,
    deterministic_generated_claim_ref,
    finalize_alignment,
    load_alignment,
    revise_alignment,
    revision_sha256,
    sha256_bytes,
    validate_alignment_sources,
    write_json,
)
from evaluation.benchmark import (
    BenchmarkCase,
    EvaluationBenchmark,
    load_benchmark,
)
from evaluation.provider_readiness import (
    PilotTelemetryReadinessError,
    pilot_readiness_errors,
    validate_pilot_readiness,
)
from evaluation.raw_capture import (
    RawCaptureRequest,
    RawRuntimeMetadata,
    RawWorkflowRun,
    capture_run,
)
from evaluation.run_schemas import (
    EvaluationAdjudications,
    EvaluationRun,
    UnmatchedClaimAdjudication,
    claim_content_sha256,
)
from graph.state import AnalysisOutput, Claim, ReportOutput, VerificationOutput
from src.provider_telemetry import (
    perform_provider_request,
    provider_operation,
    provider_telemetry_scope,
)
from tools.search import Source

BENCHMARK_PATH = Path(__file__).parents[1] / "evaluation" / "test-cases.json"
REVIEWED_AT = datetime(2026, 12, 21, 12, 0, tzinfo=UTC)
REVIEWER = "test-reviewer"


def _runtime_fixture() -> RawRuntimeMetadata:
    origins = {
        "groq_model": "configured",
        "search_provider": "configured",
        "search_max_results": "unavailable",
        "search_timeout_seconds": "unavailable",
        "groq_temperature": "unavailable",
        "groq_timeout_seconds": "unavailable",
        "groq_max_retries": "unavailable",
        "max_research_iterations": "unavailable",
    }
    return RawRuntimeMetadata(
        python_version="3.14.0",
        python_implementation="CPython",
        package_versions={},
        git_revision=None,
        git_worktree_dirty=None,
        llm_configured=True,
        model_identifier="fixture-model",
        model_identifier_origin="configured",
        search_provider="duckduckgo",
        search_provider_origin="configured",
        search_max_results=None,
        search_timeout_seconds=None,
        groq_temperature=None,
        groq_timeout_seconds=None,
        groq_max_retries=None,
        configured_max_research_iterations=None,
        settings_origins=origins,
    )


def _workflow_state(
    case: BenchmarkCase,
    query: str,
    research_id: str | None,
    generated_claims: list[tuple[str, str]],
    outcome: str,
) -> dict:
    with provider_telemetry_scope() as collector:
        for stage in ("supervisor", "analysis", "verification", "report"):
            with provider_operation(
                provider="groq",
                operation="structured_llm_invocation",
                stage=stage,
                max_attempts=3,
            ):
                perform_provider_request(lambda: SimpleNamespace(status_code=200))
        with provider_operation(
            provider="duckduckgo",
            operation="web_search",
            stage="research",
            max_attempts=3,
        ):
            perform_provider_request(lambda: SimpleNamespace(status_code=200))
    provider_telemetry = collector.snapshot().model_dump(mode="json")
    claims = [
        Claim(
            claim=text,
            status=status,
            source_urls=[],
            evidence_excerpt=f"Fixture evidence {index}",
            source_title=f"Fixture source {index}",
            rationale="Synthetic unit-test output.",
        )
        for index, (text, status) in enumerate(generated_claims)
    ]
    sources = [
        Source(
            url=case.sources[0].url,
            title=case.sources[0].title,
            snippet="Synthetic source fixture.",
            provider="fixture",
            metadata={"fixture": "true"},
        )
    ]
    base = {
        "research_id": research_id,
        "query": query,
        "status": "completed",
        "search_queries": [],
        "executed_queries": ["Fixture research query"],
        "executed_query_keys": ["fixture research query"],
        "sources": sources,
        "last_iteration_added_sources": 1,
        "stop_reason": "Fixture complete",
        "analysis": AnalysisOutput(executive_summary="Fixture analysis"),
        "verification": VerificationOutput(claims=claims),
        "report": ReportOutput(
            title="Fixture report",
            executive_summary="Synthetic test report.",
            markdown="# Fixture",
            references=[],
        ),
        "research_iteration": 1,
        "max_research_iterations": 2,
        "trace": [
            {"agent": "supervisor"},
            {"agent": "research"},
            {"agent": "analysis"},
            {"agent": "verification"},
            {"agent": "report"},
        ],
        "error": None,
        "started_at": "2026-12-21T00:00:00+00:00",
        "provider_telemetry": provider_telemetry,
    }
    if outcome == "completed":
        return base
    if outcome == "failed":
        return {
            "research_id": research_id,
            "query": query,
            "status": "failed",
            "error": "Synthetic workflow failure.",
            "sources": [],
            "trace": [],
            "provider_telemetry": provider_telemetry,
        }
    if outcome == "incomplete":
        return {
            **base,
            "status": "analyzing",
            "report": None,
        }
    if outcome == "capture_error":
        return {**base, "extra_unserializable": object()}
    raise ValueError(f"Unknown test outcome: {outcome}")


def _context(
    monkeypatch,
    case_ids: tuple[str, ...] = ("human-warming-supported",),
    generated: dict[str, list[tuple[str, str]]] | None = None,
    outcomes: dict[str, str] | None = None,
    benchmark: EvaluationBenchmark | None = None,
):
    source_benchmark = load_benchmark(BENCHMARK_PATH)
    benchmark = benchmark or EvaluationBenchmark(
        schema_version=source_benchmark.schema_version,
        cases=[case for case in source_benchmark.cases if case.case_id in case_ids],
    )
    generated = generated or {}
    outcomes = outcomes or {}
    cases_by_id = {case.case_id: case for case in benchmark.cases}
    cases_by_question = {case.research_question: case for case in benchmark.cases}

    def fake_run_research(query, research_id=None, max_iterations=None):
        case = cases_by_question[query]
        outcome = outcomes.get(case.case_id, "completed")
        if outcome == "exception":
            raise RuntimeError("Synthetic workflow exception.")
        claims = generated.get(
            case.case_id,
            [(case.expected_claims[0].text, "verified")],
        )
        return _workflow_state(case, query, research_id, claims, outcome)

    monkeypatch.setattr(
        "evaluation.raw_capture._runtime_metadata",
        _runtime_fixture,
    )
    monkeypatch.setattr("evaluation.raw_capture.run_research", fake_run_research)
    raw_run = capture_run(
        [
            RawCaptureRequest(
                case_id=case_id,
                research_question=cases_by_id[case_id].research_question,
            )
            for case_id in cases_by_id
        ],
        capture_id="synthetic-capture",
        max_iterations=2,
    )
    raw_bytes = json.dumps(
        raw_run.model_dump(mode="json"),
        indent=2,
        ensure_ascii=False,
    ).encode("utf-8")
    benchmark_bytes = json.dumps(
        benchmark.model_dump(mode="json"),
        indent=2,
        ensure_ascii=False,
    ).encode("utf-8")
    artifact = create_alignment_draft(
        raw_run,
        benchmark,
        raw_sha256=sha256_bytes(raw_bytes),
        benchmark_sha256=sha256_bytes(benchmark_bytes),
        hash_basis="exact_file_bytes",
        alignment_id="synthetic-alignment",
        created_at=REVIEWED_AT,
    )
    return raw_run, benchmark, raw_bytes, benchmark_bytes, artifact


def test_pilot_readiness_accepts_complete_configured_provider_operations(monkeypatch):
    raw_run, *_ = _context(monkeypatch)

    validate_pilot_readiness(raw_run)
    assert pilot_readiness_errors(raw_run) == []


@pytest.mark.parametrize(
    ("status", "errors"),
    [
        ("incomplete", ["attempt_recording_failed"]),
        ("unavailable", ["workflow_telemetry_missing"]),
        ("not_started", []),
    ],
)
def test_pilot_readiness_rejects_noncomplete_telemetry(
    monkeypatch,
    status,
    errors,
):
    _raw_run, _benchmark, raw_bytes, *_ = _context(monkeypatch)
    payload = json.loads(raw_bytes)
    telemetry = payload["cases"][0]["provider_telemetry"]
    if status in {"unavailable", "not_started"}:
        telemetry["operations"] = []
        telemetry["attempts"] = []
        payload["cases"][0]["captured_state"]["provider_telemetry"] = telemetry
    telemetry["collection_status"] = status
    telemetry["collection_error_categories"] = errors
    payload["cases"][0]["captured_state"]["provider_telemetry"] = telemetry
    invalid_run = RawWorkflowRun.model_validate(payload)

    with pytest.raises(PilotTelemetryReadinessError, match=status):
        validate_pilot_readiness(invalid_run)


def test_pilot_readiness_rejects_missing_configured_operation(monkeypatch):
    _raw_run, _benchmark, raw_bytes, *_ = _context(monkeypatch)
    payload = json.loads(raw_bytes)
    telemetry = payload["cases"][0]["provider_telemetry"]
    report_operation = next(
        operation
        for operation in telemetry["operations"]
        if operation["provider"] == "groq" and operation["stage"] == "report"
    )
    telemetry["operations"].remove(report_operation)
    telemetry["attempts"] = [
        attempt
        for attempt in telemetry["attempts"]
        if attempt["operation_id"] != report_operation["operation_id"]
    ]
    payload["cases"][0]["captured_state"]["provider_telemetry"] = telemetry
    invalid_run = RawWorkflowRun.model_validate(payload)

    errors = pilot_readiness_errors(invalid_run)
    assert any(
        "stage report expected 1 Groq operations, observed 0" in error
        for error in errors
    )


def test_aligned_evaluator_blocks_incomplete_v3_telemetry(monkeypatch, tmp_path):
    _raw_run, benchmark, raw_bytes, benchmark_bytes, _artifact = _context(monkeypatch)
    payload = json.loads(raw_bytes)
    telemetry = payload["cases"][0]["provider_telemetry"]
    telemetry["collection_status"] = "incomplete"
    telemetry["collection_error_categories"] = ["attempt_recording_failed"]
    payload["cases"][0]["captured_state"]["provider_telemetry"] = telemetry
    raw_bytes = json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")
    raw_run = RawWorkflowRun.model_validate_json(raw_bytes)
    draft = create_alignment_draft(
        raw_run,
        benchmark,
        raw_sha256=sha256_bytes(raw_bytes),
        benchmark_sha256=sha256_bytes(benchmark_bytes),
        hash_basis="exact_file_bytes",
        alignment_id="incomplete-telemetry-alignment",
        created_at=REVIEWED_AT,
    )
    finalized = _finalized(draft)
    alignment_bytes = json.dumps(
        finalized.model_dump(mode="json"),
        indent=2,
        ensure_ascii=False,
    ).encode("utf-8")

    with pytest.raises(PilotTelemetryReadinessError, match="incomplete"):
        run_aligned_evaluation(
            _write_tmp_json(tmp_path, raw_bytes),
            _write_tmp_json(tmp_path, benchmark_bytes),
            _write_tmp_json(tmp_path, alignment_bytes),
        )


def _review(
    artifact: ClaimAlignmentArtifact,
    *,
    generated_overrides: dict[str, list[GeneratedClaimDecision]] | None = None,
    expected_overrides: dict[str, list[ExpectedClaimDecision]] | None = None,
) -> AlignmentReview:
    generated_overrides = generated_overrides or {}
    expected_overrides = expected_overrides or {}
    template = create_review_template(artifact)
    cases = []
    source_by_ref = {
        template_case.case_ref: source
        for source, template_case in zip(
            artifact.cases,
            template.cases,
            strict=True,
        )
    }
    for template_case in template.cases:
        source = source_by_ref[template_case.case_ref]
        case_id = source.case_id
        if case_id in generated_overrides:
            generated_decisions = generated_overrides[case_id]
        elif source.workflow_outcome != "completed":
            generated_decisions = template_case.generated_claims
        else:
            generated_decisions = []
            for index, claim in enumerate(source.generated_claims):
                if index < len(source.expected_claims):
                    target = source.expected_claims[index]
                    generated_decisions.append(
                        GeneratedClaimDecision(
                            generated_claim_ref=claim.generated_claim_ref,
                            generated_claim_text=claim.claim_text,
                            decision="matched",
                            expected_claim_ref=target.expected_claim_ref,
                            reviewer=REVIEWER,
                            rationale="The claim text expresses the same proposition.",
                            decided_at=REVIEWED_AT,
                        )
                    )
                else:
                    generated_decisions.append(
                        GeneratedClaimDecision(
                            generated_claim_ref=claim.generated_claim_ref,
                            generated_claim_text=claim.claim_text,
                            decision="unmatched",
                            reviewer=REVIEWER,
                            rationale="No benchmark claim expresses this proposition.",
                            decided_at=REVIEWED_AT,
                        )
                    )

        if case_id in expected_overrides:
            expected_decisions = expected_overrides[case_id]
        elif source.workflow_outcome != "completed":
            expected_decisions = template_case.expected_claims
        else:
            expected_decisions = []
            for index, expected in enumerate(source.expected_claims):
                if index < len(source.generated_claims):
                    generated_claim = source.generated_claims[index]
                    expected_decisions.append(
                        ExpectedClaimDecision(
                            expected_claim_ref=expected.expected_claim_ref,
                            expected_claim_text=expected.claim_text,
                            decision="matched",
                            generated_claim_ref=generated_claim.generated_claim_ref,
                            reviewer=REVIEWER,
                            rationale="A generated claim expresses this proposition.",
                            decided_at=REVIEWED_AT,
                        )
                    )
                else:
                    expected_decisions.append(
                        ExpectedClaimDecision(
                            expected_claim_ref=expected.expected_claim_ref,
                            expected_claim_text=expected.claim_text,
                            decision="missing",
                            reviewer=REVIEWER,
                            rationale="No generated claim expresses this proposition.",
                            decided_at=REVIEWED_AT,
                        )
                    )
        cases.append(
            AlignmentReviewCase(
                case_ref=template_case.case_ref,
                generated_claims=generated_decisions,
                expected_claims=expected_decisions,
            )
        )
    return AlignmentReview(
        alignment_id=artifact.alignment_id,
        base_artifact_sha256=artifact.artifact_sha256,
        cases=cases,
    )


def _finalized(artifact, review=None):
    review = review or _review(artifact)
    review_bytes = json.dumps(
        review.model_dump(mode="json"),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return finalize_alignment(
        artifact,
        review,
        review_input_sha256=sha256_bytes(review_bytes),
        created_at=REVIEWED_AT,
    )


def test_deterministic_claim_refs_bind_capture_case_index_and_content():
    raw_hash = "a" * 64
    first = deterministic_generated_claim_ref(raw_hash, "case-1", 0, "Ａ claim")

    assert first == deterministic_generated_claim_ref(
        raw_hash,
        "case-1",
        0,
        "A   claim",
    )
    assert first != deterministic_generated_claim_ref(
        raw_hash,
        "case-1",
        1,
        "A   claim",
    )
    assert first != deterministic_generated_claim_ref(
        "b" * 64,
        "case-1",
        0,
        "A   claim",
    )
    assert claim_content_sha256("A\nclaim") == claim_content_sha256("A  claim")
    with pytest.raises(ValueError, match="negative"):
        deterministic_generated_claim_ref(raw_hash, "case-1", -1, "claim")
    with pytest.raises(ValueError, match="nonblank"):
        deterministic_generated_claim_ref(raw_hash, "case-1", 0, "  ")


def test_prepared_artifact_has_exact_hash_references_and_text_only_review(monkeypatch):
    _, _, raw_bytes, benchmark_bytes, artifact = _context(monkeypatch)
    review = create_review_template(artifact)
    serialized_review = review.model_dump(mode="json")

    assert artifact.raw_capture.sha256 == sha256_bytes(raw_bytes)
    assert artifact.benchmark.sha256 == sha256_bytes(benchmark_bytes)
    assert review.review_schema_version == 2
    assert artifact.cases[0].generated_claims[0].claim_index == 0
    assert artifact.cases[0].generated_claims[0].claim_text
    assert artifact.cases[0].expected_claims[0].claim_id == "claim-human-cause"
    assert serialized_review["cases"][0]["generated_claims"][0]["generated_claim_text"]
    assert serialized_review["cases"][0]["generated_claims"][0]["decision"] == "pending"
    assert serialized_review["cases"][0]["expected_claims"][0]["expected_claim_text"]
    assert serialized_review["cases"][0]["case_ref"].startswith("case_")
    assert len(serialized_review["cases"][0]["case_ref"]) == 69
    assert "case_id" not in serialized_review["cases"][0]
    assert "human-warming-supported" not in json.dumps(serialized_review)
    assert "What evidence identifies the primary cause" not in json.dumps(
        serialized_review
    )
    encoded_review = json.dumps(serialized_review)
    for forbidden in (
        "expected_status",
        "evidence_excerpt",
        "source_url",
        "citation_relevant",
        "label_rationale",
    ):
        assert forbidden not in encoded_review
    validate_alignment_sources(artifact, raw_bytes, benchmark_bytes)


def test_artifact_integrity_rejects_bad_schema_extra_and_changed_claim_text(
    monkeypatch,
):
    _, _, _, _, artifact = _context(monkeypatch)
    payload = artifact.model_dump(mode="json")

    with pytest.raises(ValidationError):
        ClaimAlignmentArtifact.model_validate({**payload, "schema_version": 2})
    with pytest.raises(ValidationError, match="Extra inputs"):
        ClaimAlignmentArtifact.model_validate(
            {**payload, "expected_status": "verified"}
        )

    altered = json.loads(json.dumps(payload))
    altered["cases"][0]["generated_claims"][0]["claim_text"] = "Altered text."
    with pytest.raises(ValidationError, match="digest"):
        ClaimAlignmentArtifact.model_validate(altered)

    bad_hash = dict(payload)
    bad_hash["artifact_sha256"] = "0" * 64
    with pytest.raises(ValidationError, match="artifact hash"):
        ClaimAlignmentArtifact.model_validate(bad_hash)


def test_raw_capture_and_alignment_artifacts_are_not_evaluation_runs(monkeypatch):
    raw_run, _, _, _, artifact = _context(monkeypatch)

    with pytest.raises(ValidationError):
        EvaluationRun.model_validate(raw_run.model_dump(mode="json"))
    with pytest.raises(ValidationError):
        EvaluationRun.model_validate(artifact.model_dump(mode="json"))


def test_source_file_hash_mismatch_is_rejected(monkeypatch):
    _, _, raw_bytes, benchmark_bytes, artifact = _context(monkeypatch)

    with pytest.raises(ValueError, match="Raw capture hash"):
        validate_alignment_sources(artifact, raw_bytes + b" ", benchmark_bytes)
    with pytest.raises(ValueError, match="Benchmark hash"):
        validate_alignment_sources(artifact, raw_bytes, benchmark_bytes + b" ")


def test_raw_case_question_must_match_its_benchmark_case(monkeypatch):
    raw_run, benchmark, _, _, artifact = _context(monkeypatch)
    mismatched_case = raw_run.cases[0].model_copy(
        update={"research_question": "A different research question."}
    )
    mismatched_run = raw_run.model_copy(update={"cases": [mismatched_case]})

    with pytest.raises(ValueError, match="research question"):
        create_alignment_draft(
            mismatched_run,
            benchmark,
            raw_sha256=artifact.raw_capture.sha256,
            benchmark_sha256=artifact.benchmark.sha256,
        )


def test_canonical_json_hash_basis_accepts_equivalent_raw_json(monkeypatch):
    raw_run, benchmark, _raw_bytes, benchmark_bytes, _ = _context(monkeypatch)
    canonical_raw_bytes = canonical_json_bytes(raw_run)
    artifact = create_alignment_draft(
        raw_run,
        benchmark,
        raw_sha256=sha256_bytes(canonical_raw_bytes),
        benchmark_sha256=sha256_bytes(benchmark_bytes),
        hash_basis="canonical_json",
        alignment_id="canonical-alignment",
        created_at=REVIEWED_AT,
    )
    reformatted_raw_bytes = json.dumps(
        raw_run.model_dump(mode="json"),
        ensure_ascii=True,
        separators=(",", ":"),
    ).encode()

    validate_alignment_sources(artifact, reformatted_raw_bytes, benchmark_bytes)
    assert artifact.raw_capture.sha256 == sha256_bytes(canonical_raw_bytes)
    assert artifact.raw_capture.hash_basis == "canonical_json"


def test_one_to_one_match_and_missing_prediction_finalize(monkeypatch):
    generated = {
        "human-warming-supported": [
            ("Human activities are the primary cause of recent warming.", "verified")
        ]
    }
    _, _, _, _, artifact = _context(monkeypatch, generated=generated)
    finalized = _finalized(artifact)

    assert finalized.finalized
    assert finalized.revisions[0].revision == 1
    assert finalized.revisions[0].case_decisions[0].case_id == (
        "human-warming-supported"
    )
    assert finalized.revisions[0].previous_revision_sha256 == (
        artifact.source_snapshot_sha256
    )
    assert (
        finalized.cases[0].generated_claims[0].claim_text
        == (generated["human-warming-supported"][0][0])
    )


def test_ambiguous_decisions_are_finalized_but_remain_unresolved(
    monkeypatch,
    tmp_path,
):
    benchmark = load_benchmark(BENCHMARK_PATH)
    first = next(
        case for case in benchmark.cases if case.case_id == "human-warming-supported"
    )
    clone = first.expected_claims[0].model_copy(
        update={
            "claim_id": "claim-human-cause-alt",
            "text": "Human activity drives recent global warming.",
        }
    )
    case_data = first.model_dump(mode="json")
    case_data["expected_claims"].append(clone.model_dump(mode="json"))
    case_data["citation_associations"].extend(
        {
            **association.model_dump(mode="json"),
            "claim_id": clone.claim_id,
        }
        for association in first.citation_associations
    )
    two_claim_case = BenchmarkCase.model_validate(case_data)
    two_claim_benchmark = EvaluationBenchmark(
        schema_version=2,
        cases=[two_claim_case],
    )
    _, _, raw_bytes, benchmark_bytes, artifact = _context(
        monkeypatch,
        benchmark=two_claim_benchmark,
        generated={
            first.case_id: [
                ("Human activities cause recent global warming.", "verified")
            ]
        },
    )
    source = artifact.cases[0]
    generated_ref = source.generated_claims[0].generated_claim_ref
    expected_refs = [claim.expected_claim_ref for claim in source.expected_claims]
    generated_decisions = [
        GeneratedClaimDecision(
            generated_claim_ref=source.generated_claims[0].generated_claim_ref,
            generated_claim_text=source.generated_claims[0].claim_text,
            decision="ambiguous",
            candidate_expected_refs=expected_refs,
            reviewer=REVIEWER,
            rationale="Both candidates express a similar proposition.",
            decided_at=REVIEWED_AT,
        )
    ]
    expected_decisions = [
        ExpectedClaimDecision(
            expected_claim_ref=claim.expected_claim_ref,
            expected_claim_text=claim.claim_text,
            decision="unresolved",
            candidate_generated_refs=[generated_ref],
            reviewer=REVIEWER,
            rationale="The generated statement may map to this claim.",
            decided_at=REVIEWED_AT,
        )
        for claim in source.expected_claims
    ]
    review = _review(
        artifact,
        generated_overrides={first.case_id: generated_decisions},
        expected_overrides={first.case_id: expected_decisions},
    )

    finalized = _finalized(artifact, review)

    assert finalized.revisions[0].case_decisions[0].generated_claims[0].decision == (
        "ambiguous"
    )
    report = run_aligned_evaluation(
        _write_tmp_json(tmp_path, raw_bytes),
        _write_tmp_json(tmp_path, benchmark_bytes),
        _write_tmp_json(
            tmp_path,
            json.dumps(finalized.model_dump(mode="json")).encode(),
        ),
    )
    assert report["complete"] is False
    assert report["per_case"][0]["verification"] is None


def test_duplicate_is_preserved_and_cannot_take_second_expected_match(monkeypatch):
    case_id = "human-warming-supported"
    generated_text = "Human activity causes recent global warming."
    _, _, _, _, artifact = _context(
        monkeypatch,
        generated={
            case_id: [(generated_text, "verified"), (generated_text, "verified")]
        },
    )
    source = artifact.cases[0]
    expected_ref = source.expected_claims[0].expected_claim_ref
    first_ref = source.generated_claims[0].generated_claim_ref
    first = GeneratedClaimDecision(
        generated_claim_ref=first_ref,
        generated_claim_text=generated_text,
        decision="matched",
        expected_claim_ref=expected_ref,
        reviewer=REVIEWER,
        rationale="Same proposition.",
        decided_at=REVIEWED_AT,
    )
    duplicate = GeneratedClaimDecision(
        generated_claim_ref=source.generated_claims[1].generated_claim_ref,
        generated_claim_text=generated_text,
        decision="duplicate",
        duplicate_of_generated_ref=first_ref,
        reviewer=REVIEWER,
        rationale="Repeated output of the first claim.",
        decided_at=REVIEWED_AT,
    )
    expected = ExpectedClaimDecision(
        expected_claim_ref=expected_ref,
        expected_claim_text=source.expected_claims[0].claim_text,
        decision="matched",
        generated_claim_ref=first_ref,
        reviewer=REVIEWER,
        rationale="Matched to the first occurrence.",
        decided_at=REVIEWED_AT,
    )
    finalized = _finalized(
        artifact,
        _review(
            artifact,
            generated_overrides={case_id: [first, duplicate]},
            expected_overrides={case_id: [expected]},
        ),
    )

    assert len(finalized.cases[0].generated_claims) == 2
    assert [claim.claim_text for claim in finalized.cases[0].generated_claims] == [
        generated_text,
        generated_text,
    ]
    assert (
        finalized.cases[0].generated_claims[0].generated_claim_ref
        != finalized.cases[0].generated_claims[1].generated_claim_ref
    )
    assert finalized.revisions[0].case_decisions[0].generated_claims[1].decision == (
        "duplicate"
    )
    invalid = _review(
        artifact,
        generated_overrides={
            case_id: [
                first,
                first.model_copy(
                    update={
                        "generated_claim_ref": source.generated_claims[
                            1
                        ].generated_claim_ref
                    }
                ),
            ]
        },
        expected_overrides={case_id: [expected]},
    )
    with pytest.raises(ValueError, match="unique existing expected"):
        _finalized(artifact, invalid)


def test_every_expected_claim_must_be_accounted_for(monkeypatch):
    _, _, _, _, artifact = _context(monkeypatch)
    review = create_review_template(artifact)
    invalid = review.model_copy(
        update={"cases": [review.cases[0].model_copy(update={"expected_claims": []})]}
    )

    with pytest.raises(ValueError, match="every expected claim"):
        _finalized(artifact, invalid)


def test_missing_reviewer_or_rationale_prevents_finalization(monkeypatch):
    _, _, _, _, artifact = _context(monkeypatch)
    review = _review(artifact)
    case = review.cases[0]
    generated = case.generated_claims[0].model_copy(update={"reviewer": None})
    missing_reviewer = review.model_copy(
        update={"cases": [case.model_copy(update={"generated_claims": [generated]})]}
    )

    with pytest.raises(ValueError, match="reviewer, rationale"):
        _finalized(artifact, missing_reviewer)


def test_stale_review_and_non_utc_revision_time_are_rejected(monkeypatch):
    _, _, _, _, artifact = _context(monkeypatch)
    review = _review(artifact)
    stale = review.model_copy(update={"base_artifact_sha256": "f" * 64})
    with pytest.raises(ValueError, match="stale"):
        _finalized(artifact, stale)

    with pytest.raises(ValueError, match="timezone-aware UTC"):
        finalize_alignment(
            artifact,
            review,
            review_input_sha256="a" * 64,
            created_at=datetime(2026, 12, 21, 12, 0),
        )
    with pytest.raises(ValueError, match="must be UTC"):
        finalize_alignment(
            artifact,
            review,
            review_input_sha256="a" * 64,
            created_at=datetime.fromisoformat("2026-12-21T12:00:00+01:00"),
        )

    wrong_case_ref = review.model_copy(
        update={
            "cases": [
                review.cases[0].model_copy(update={"case_ref": f"case_{'f' * 64}"})
            ]
        }
    )
    with pytest.raises(ValueError, match="blinded review record"):
        _finalized(artifact, wrong_case_ref)


def test_revision_is_append_only_and_chain_tampering_is_rejected(monkeypatch):
    _, _, _, _, artifact = _context(monkeypatch)
    finalized = _finalized(artifact)
    previous_decisions = finalized.revisions[0].case_decisions[0]
    review_template = create_review_template(finalized)
    revised_cases = [
        AlignmentReviewCase(
            case_ref=review_template.cases[0].case_ref,
            generated_claims=[
                decision.model_copy(
                    update={
                        "reviewer": "reviewer-2",
                        "rationale": "Second reviewer confirmed the match.",
                        "decided_at": REVIEWED_AT,
                    }
                )
                for decision in previous_decisions.generated_claims
            ],
            expected_claims=[
                decision.model_copy(
                    update={
                        "reviewer": "reviewer-2",
                        "rationale": "Second reviewer confirmed the match.",
                        "decided_at": REVIEWED_AT,
                    }
                )
                for decision in previous_decisions.expected_claims
            ],
        )
    ]
    second_review = AlignmentReview(
        alignment_id=finalized.alignment_id,
        base_artifact_sha256=finalized.artifact_sha256,
        cases=revised_cases,
    )
    second_bytes = json.dumps(
        second_review.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    revised = revise_alignment(
        finalized,
        second_review,
        review_input_sha256=sha256_bytes(second_bytes),
        created_at=REVIEWED_AT,
    )

    assert len(revised.revisions) == 2
    assert revised.revisions[0] == finalized.revisions[0]
    assert revised.revisions[1].previous_revision_sha256 == (
        finalized.revisions[0].revision_sha256
    )

    tampered = revised.model_dump(mode="json")
    tampered["revisions"][1]["previous_revision_sha256"] = "f" * 64
    tampered["revisions"][1]["revision_sha256"] = revision_sha256(
        tampered["revisions"][1]
    )
    tampered["artifact_sha256"] = artifact_sha256(tampered)
    with pytest.raises(ValidationError, match="chain is broken"):
        ClaimAlignmentArtifact.model_validate(tampered)


@pytest.mark.parametrize(
    "outcome", ["failed", "incomplete", "exception", "capture_error"]
)
def test_noncompleted_capture_marks_expected_claims_not_assessed(
    monkeypatch,
    outcome,
):
    _, _, _, _, artifact = _context(
        monkeypatch,
        outcomes={"human-warming-supported": outcome},
        generated={
            "human-warming-supported": [("Observed partial claim.", "unsupported")]
        },
    )
    review = create_review_template(artifact)
    finalized = _finalized(artifact, review)

    assert finalized.revisions[0].case_decisions[0].expected_claims[0].decision == (
        "not_assessed"
    )
    generated_decisions = finalized.revisions[0].case_decisions[0].generated_claims
    if outcome == "incomplete":
        assert len(generated_decisions) == 1
        assert generated_decisions[0].decision == "not_assessed"
    else:
        assert generated_decisions == []


def test_evaluator_represents_missing_prediction_as_no_prediction(
    monkeypatch,
    tmp_path,
):
    generated = {"human-warming-supported": []}
    _raw_run, _benchmark, raw_bytes, benchmark_bytes, artifact = _context(
        monkeypatch,
        generated=generated,
    )
    finalized = _finalized(artifact)
    alignment_bytes = json.dumps(
        finalized.model_dump(mode="json"),
        indent=2,
        ensure_ascii=False,
    ).encode()

    report = run_aligned_evaluation(
        _write_tmp_json(tmp_path, raw_bytes),
        _write_tmp_json(tmp_path, benchmark_bytes),
        _write_tmp_json(tmp_path, alignment_bytes),
    )
    case_report = report["per_case"][0]

    assert case_report["eligible_for_claim_scoring"] is True
    assert case_report["missing_prediction_count"] == 1
    assert case_report["verification"]["no_prediction_count"] == 1
    assert (
        case_report["verification"]["confusion_matrix"]["verified"]["no_prediction"]
        == 1
    )
    assert report["complete"] is True
    assert report["claim_coverage"] == 0.0
    assert case_report["citation_alignment"]["status"] == "not_implemented"


def _write_tmp_json(tmp_path: Path, content: bytes) -> str:
    path = tmp_path / f"{len(list(tmp_path.iterdir()))}.json"
    path.write_bytes(content)
    return str(path)


def test_unmatched_claims_require_separate_content_bound_adjudication(
    monkeypatch,
    tmp_path,
):
    case_id = "human-warming-supported"
    generated = {
        case_id: [
            (
                "Human activities are the primary cause of recent global warming.",
                "verified",
            ),
            ("An additional unsupported proposition.", "unsupported"),
        ]
    }
    _raw_run, _benchmark, raw_bytes, benchmark_bytes, artifact = _context(
        monkeypatch,
        generated=generated,
    )
    finalized = _finalized(artifact)
    unmatched = finalized.revisions[0].case_decisions[0].generated_claims[1]
    adjudication_id = f"{finalized.alignment_id}:r1:{finalized.artifact_sha256}"
    adjudications = EvaluationAdjudications(
        run_id=adjudication_id,
        adjudications=[
            UnmatchedClaimAdjudication(
                case_id=case_id,
                unmatched_claim_id=unmatched.generated_claim_ref,
                claim_content_sha256=claim_content_sha256(
                    unmatched.generated_claim_text
                ),
                expected_status="unsupported",
                adjudicator=REVIEWER,
                rationale="Separately reviewed as an additional claim.",
            )
        ],
    )
    alignment_bytes = json.dumps(
        finalized.model_dump(mode="json"),
        indent=2,
        ensure_ascii=False,
    ).encode()
    adjudications_bytes = json.dumps(
        adjudications.model_dump(mode="json"),
        indent=2,
    ).encode()

    report = run_aligned_evaluation(
        _write_tmp_json(tmp_path, raw_bytes),
        _write_tmp_json(tmp_path, benchmark_bytes),
        _write_tmp_json(tmp_path, alignment_bytes),
        adjudications_path=_write_tmp_json(tmp_path, adjudications_bytes),
    )

    assert report["per_case"][0]["unmatched_generated_claim_count"] == 1
    assert report["per_case"][0]["verification"]["claim_count"] == 2
    assert report["adjudications_applied"][0]["adjudicator"] == REVIEWER


def test_partial_unmatched_adjudication_keeps_metrics_undefined(
    monkeypatch,
    tmp_path,
):
    case_id = "human-warming-supported"
    _, _, raw_bytes, benchmark_bytes, artifact = _context(
        monkeypatch,
        generated={
            case_id: [
                (
                    "Human activities are the primary cause of recent global warming.",
                    "verified",
                ),
                ("First unmatched proposition.", "unsupported"),
                ("Second unmatched proposition.", "unsupported"),
            ]
        },
    )
    finalized = _finalized(artifact)
    unmatched = finalized.revisions[0].case_decisions[0].generated_claims[1:]
    adjudications = EvaluationAdjudications(
        run_id=(f"{finalized.alignment_id}:r1:{finalized.artifact_sha256}"),
        adjudications=[
            UnmatchedClaimAdjudication(
                case_id=case_id,
                unmatched_claim_id=unmatched[0].generated_claim_ref,
                claim_content_sha256=claim_content_sha256(
                    unmatched[0].generated_claim_text
                ),
                expected_status="unsupported",
                adjudicator=REVIEWER,
                rationale="Reviewed first unmatched claim.",
            )
        ],
    )
    alignment_bytes = json.dumps(finalized.model_dump(mode="json")).encode()
    adjudications_bytes = json.dumps(adjudications.model_dump(mode="json")).encode()

    report = run_aligned_evaluation(
        _write_tmp_json(tmp_path, raw_bytes),
        _write_tmp_json(tmp_path, benchmark_bytes),
        _write_tmp_json(tmp_path, alignment_bytes),
        adjudications_path=_write_tmp_json(tmp_path, adjudications_bytes),
    )

    assert report["per_case"][0]["verification"] is None
    assert report["complete"] is False
    assert "need adjudication" in report["incomplete_reasons"][0] or any(
        "need adjudication" in reason for reason in report["incomplete_reasons"]
    )


@pytest.mark.parametrize("mismatch", ["run_id", "digest"])
def test_unmatched_adjudication_mismatch_is_rejected(
    monkeypatch,
    tmp_path,
    mismatch,
):
    case_id = "human-warming-supported"
    _, _, raw_bytes, benchmark_bytes, artifact = _context(
        monkeypatch,
        generated={
            case_id: [
                (
                    "Human activities are the primary cause of recent global warming.",
                    "verified",
                ),
                ("Unmatched proposition.", "unsupported"),
            ]
        },
    )
    finalized = _finalized(artifact)
    unmatched = finalized.revisions[0].case_decisions[0].generated_claims[1]
    adjudications = EvaluationAdjudications(
        run_id=(
            "wrong-run"
            if mismatch == "run_id"
            else f"{finalized.alignment_id}:r1:{finalized.artifact_sha256}"
        ),
        adjudications=[
            UnmatchedClaimAdjudication(
                case_id=case_id,
                unmatched_claim_id=unmatched.generated_claim_ref,
                claim_content_sha256=(
                    "0" * 64
                    if mismatch == "digest"
                    else claim_content_sha256(unmatched.generated_claim_text)
                ),
                expected_status="unsupported",
                adjudicator=REVIEWER,
                rationale="Synthetic mismatch test.",
            )
        ],
    )
    alignment_bytes = json.dumps(finalized.model_dump(mode="json")).encode()
    adjudications_bytes = json.dumps(adjudications.model_dump(mode="json")).encode()

    with pytest.raises(ValueError, match="run_id|digest"):
        run_aligned_evaluation(
            _write_tmp_json(tmp_path, raw_bytes),
            _write_tmp_json(tmp_path, benchmark_bytes),
            _write_tmp_json(tmp_path, alignment_bytes),
            adjudications_path=_write_tmp_json(tmp_path, adjudications_bytes),
        )


def test_duplicate_adjudications_and_invalid_labels_are_rejected():
    item = {
        "case_id": "case-1",
        "unmatched_claim_id": "gen-1",
        "claim_content_sha256": "a" * 64,
        "expected_status": "unsupported",
        "adjudicator": "reviewer",
        "rationale": "Reviewed.",
    }
    with pytest.raises(ValidationError, match="must be unique"):
        EvaluationAdjudications.model_validate(
            {"run_id": "run-1", "adjudications": [item, item]}
        )
    with pytest.raises(ValidationError, match="expected_status"):
        UnmatchedClaimAdjudication.model_validate(
            {**item, "expected_status": "probably true"}
        )


def test_failed_capture_is_incomplete_and_has_no_claim_metrics(
    monkeypatch,
    tmp_path,
):
    case_id = "human-warming-supported"
    _, _, raw_bytes, benchmark_bytes, artifact = _context(
        monkeypatch,
        outcomes={case_id: "failed"},
        generated={case_id: [("Partial claim.", "unsupported")]},
    )
    finalized = _finalized(artifact)

    assert finalized.revisions[0].case_decisions[0].expected_claims[0].decision == (
        "not_assessed"
    )
    assert finalized.revisions[0].case_decisions[0].generated_claims == []
    report = run_aligned_evaluation(
        _write_tmp_json(tmp_path, raw_bytes),
        _write_tmp_json(tmp_path, benchmark_bytes),
        _write_tmp_json(
            tmp_path,
            json.dumps(finalized.model_dump(mode="json")).encode(),
        ),
    )
    assert report["complete"] is False
    assert report["per_case"][0]["eligible_for_claim_scoring"] is False
    assert report["per_case"][0]["verification"] is None


def test_changing_ground_truth_does_not_change_text_alignment_inputs(monkeypatch):
    _, benchmark, raw_bytes, _, artifact = _context(monkeypatch)
    original_case = benchmark.cases[0]
    changed = original_case.model_dump(mode="json")
    claim = changed["expected_claims"][0]
    urls = [
        source["url"].replace("science.nasa.gov", "replacement.example")
        for source in changed["sources"]
    ]
    url_map = {
        source["url"]: new_url
        for source, new_url in zip(changed["sources"], urls, strict=True)
    }
    excerpts = []
    for source in changed["sources"]:
        source["url"] = url_map[source["url"]]
        source["evidence_excerpts"] = [
            excerpt + " revised fixture" for excerpt in source["evidence_excerpts"]
        ]
        excerpts.extend(source["evidence_excerpts"])
    claim["expected_status"] = "contradicted"
    claim["expected_supporting_source_urls"] = []
    claim["expected_contradicting_source_urls"] = urls
    claim["label_rationale"] = "Changed synthetic ground truth."
    for item, new_excerpt, new_url in zip(
        claim["evidence"],
        excerpts,
        urls,
        strict=True,
    ):
        item["excerpt"] = new_excerpt
        item["source_url"] = new_url
        item["relation"] = "contradicts"
    for association in changed["citation_associations"]:
        association["source_url"] = url_map[association["source_url"]]
        association["cited_excerpt"] += " revised fixture"
        association["expected_relation"] = "contradicts"
        association["citation_supports_claim"] = False
    changed_case = BenchmarkCase.model_validate(changed)
    changed_benchmark = EvaluationBenchmark(
        schema_version=2,
        cases=[changed_case],
    )
    changed_benchmark_bytes = json.dumps(
        changed_benchmark.model_dump(mode="json"),
        ensure_ascii=False,
        indent=2,
    ).encode()
    from evaluation.raw_capture import RawWorkflowRun

    raw_run = RawWorkflowRun.model_validate_json(raw_bytes)
    changed_artifact = create_alignment_draft(
        raw_run,
        changed_benchmark,
        raw_sha256=artifact.raw_capture.sha256,
        benchmark_sha256=sha256_bytes(changed_benchmark_bytes),
        hash_basis="exact_file_bytes",
        alignment_id=artifact.alignment_id,
        created_at=artifact.created_at,
    )

    assert changed_artifact.cases == artifact.cases
    assert (
        create_review_template(changed_artifact).cases
        == create_review_template(artifact).cases
    )
    assert changed_artifact.benchmark.sha256 != artifact.benchmark.sha256


def test_prepare_finalize_and_validate_cli_round_trip(tmp_path, monkeypatch):
    _, _, raw_bytes, benchmark_bytes, _ = _context(monkeypatch)
    raw_path = tmp_path / "raw.json"
    benchmark_path = tmp_path / "benchmark.json"
    draft_path = tmp_path / "draft.json"
    review_path = tmp_path / "review.json"
    final_path = tmp_path / "final.json"
    environment = os.environ.copy()
    project_root = str(Path(__file__).parents[1])
    environment["PYTHONPATH"] = os.pathsep.join(
        [project_root, environment.get("PYTHONPATH", "")]
    )
    raw_path.write_bytes(raw_bytes)
    benchmark_path.write_bytes(benchmark_bytes)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "evaluation.alignment",
            "prepare",
            "--raw",
            str(raw_path),
            "--benchmark",
            str(benchmark_path),
            "--draft",
            str(draft_path),
            "--review-template",
            str(review_path),
        ],
        capture_output=True,
        text=True,
        check=False,
        env=environment,
    )
    assert result.returncode == 0, result.stderr
    draft, _ = load_alignment(draft_path)
    review = _review(draft)
    write_json(review_path, review)

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "evaluation.alignment",
            "finalize",
            "--draft",
            str(draft_path),
            "--review",
            str(review_path),
            "--output",
            str(final_path),
        ],
        capture_output=True,
        text=True,
        check=False,
        env=environment,
    )
    assert result.returncode == 0, result.stderr
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "evaluation.alignment",
            "validate",
            "--artifact",
            str(final_path),
            "--raw",
            str(raw_path),
            "--benchmark",
            str(benchmark_path),
        ],
        capture_output=True,
        text=True,
        check=False,
        env=environment,
    )
    assert result.returncode == 0, result.stderr
