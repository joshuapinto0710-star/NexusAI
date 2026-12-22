"""Human-reviewed, text-only claim alignment for immutable raw captures."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from evaluation.benchmark import EvaluationBenchmark
from evaluation.raw_capture import RawWorkflowRun
from evaluation.run_schemas import claim_content_sha256

HashBasis = Literal["exact_file_bytes", "canonical_json"]
RawOutcome = Literal["completed", "failed", "incomplete", "exception", "capture_error"]
GeneratedDecision = Literal[
    "pending", "matched", "unmatched", "ambiguous", "duplicate", "not_assessed"
]
ExpectedDecision = Literal[
    "pending", "matched", "missing", "unresolved", "not_assessed"
]
_SHA256 = r"^[0-9a-f]{64}$"


def canonical_json_bytes(value: object) -> bytes:
    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json")
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _canonical_sha256(value: object) -> str:
    return sha256_bytes(canonical_json_bytes(value))


def deterministic_generated_claim_ref(
    raw_capture_sha256: str,
    case_id: str,
    claim_index: int,
    claim_text: str,
) -> str:
    if not _is_sha256(raw_capture_sha256):
        raise ValueError("Raw capture hash must be a lowercase SHA-256 digest.")
    if not case_id.strip():
        raise ValueError("Case ID must be nonblank.")
    if claim_index < 0:
        raise ValueError("Claim index cannot be negative.")
    if not claim_text.strip():
        raise ValueError("Claim text must be nonblank.")
    content_digest = claim_content_sha256(claim_text)
    identity = _canonical_sha256(
        [raw_capture_sha256, case_id, claim_index, content_digest]
    )
    return f"gen_{identity}"


def _is_sha256(value: str) -> bool:
    return len(value) == 64 and all(char in "0123456789abcdef" for char in value)


class RawCaptureReference(BaseModel):
    model_config = ConfigDict(extra="forbid")

    capture_id: str = Field(min_length=1)
    schema_version: Literal[2, 3]
    sha256: str = Field(pattern=_SHA256)
    hash_basis: HashBasis

    @field_validator("capture_id")
    @classmethod
    def require_capture_id(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("capture_id must be nonblank.")
        return value


class BenchmarkReference(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[2]
    sha256: str = Field(pattern=_SHA256)


class GeneratedClaimText(BaseModel):
    model_config = ConfigDict(extra="forbid")

    generated_claim_ref: str = Field(min_length=1)
    claim_index: int = Field(ge=0)
    claim_text: str = Field(min_length=1)
    normalized_text_sha256: str = Field(pattern=_SHA256)

    @field_validator("claim_text")
    @classmethod
    def require_claim_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Generated claim text must be nonblank.")
        return value

    @model_validator(mode="after")
    def validate_digest(self) -> GeneratedClaimText:
        if self.normalized_text_sha256 != claim_content_sha256(self.claim_text):
            raise ValueError("Generated claim digest does not match claim text.")
        return self


class ExpectedClaimText(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expected_claim_ref: str = Field(min_length=1)
    claim_id: str = Field(min_length=1)
    claim_text: str = Field(min_length=1)
    normalized_text_sha256: str = Field(pattern=_SHA256)

    @field_validator("claim_id", "claim_text")
    @classmethod
    def require_nonblank_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Expected claim identifiers and text must be nonblank.")
        return value

    @model_validator(mode="after")
    def validate_digest(self) -> ExpectedClaimText:
        if self.normalized_text_sha256 != claim_content_sha256(self.claim_text):
            raise ValueError("Expected claim digest does not match claim text.")
        return self


class AlignmentCaseSource(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(min_length=1)
    workflow_outcome: RawOutcome
    generated_claims: list[GeneratedClaimText]
    expected_claims: list[ExpectedClaimText]

    @model_validator(mode="after")
    def validate_unique_references(self) -> AlignmentCaseSource:
        generated_refs = [claim.generated_claim_ref for claim in self.generated_claims]
        if len(generated_refs) != len(set(generated_refs)):
            raise ValueError("Generated claim references must be unique.")
        indexes = [claim.claim_index for claim in self.generated_claims]
        if len(indexes) != len(set(indexes)):
            raise ValueError("Generated claim indexes must be unique per case.")
        expected_refs = [claim.expected_claim_ref for claim in self.expected_claims]
        if len(expected_refs) != len(set(expected_refs)):
            raise ValueError("Expected claim references must be unique.")
        claim_ids = [claim.claim_id for claim in self.expected_claims]
        if len(claim_ids) != len(set(claim_ids)):
            raise ValueError("Expected claim IDs must be unique per case.")
        return self


class AlignmentSourceCaseDecisions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(min_length=1)
    generated_claims: list[GeneratedClaimDecision]
    expected_claims: list[ExpectedClaimDecision]

    @model_validator(mode="after")
    def validate_unique_candidate_references(self) -> AlignmentSourceCaseDecisions:
        for decision in self.generated_claims:
            if len(decision.candidate_expected_refs) != len(
                set(decision.candidate_expected_refs)
            ):
                raise ValueError("Ambiguous expected-claim candidates must be unique.")
        for decision in self.expected_claims:
            if len(decision.candidate_generated_refs) != len(
                set(decision.candidate_generated_refs)
            ):
                raise ValueError(
                    "Unresolved generated-claim candidates must be unique."
                )
        return self


class _ReviewedDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reviewer: str | None = None
    rationale: str | None = None
    decided_at: datetime | None = None

    @field_validator("reviewer", "rationale")
    @classmethod
    def require_nonblank_when_present(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("Reviewer and rationale must be nonblank when supplied.")
        return value

    @field_validator("decided_at")
    @classmethod
    def require_utc_timestamp(cls, value: datetime | None) -> datetime | None:
        if value is not None and (
            value.tzinfo is None
            or value.utcoffset() is None
            or value.utcoffset().total_seconds() != 0
        ):
            raise ValueError("Decision timestamps must be timezone-aware UTC.")
        return value


class GeneratedClaimDecision(_ReviewedDecision):
    generated_claim_ref: str = Field(min_length=1)
    generated_claim_text: str = Field(min_length=1)
    decision: GeneratedDecision
    expected_claim_ref: str | None = None
    candidate_expected_refs: list[str] = Field(default_factory=list)
    duplicate_of_generated_ref: str | None = None

    @field_validator("generated_claim_text")
    @classmethod
    def require_generated_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Generated claim text must be nonblank.")
        return value


class ExpectedClaimDecision(_ReviewedDecision):
    expected_claim_ref: str = Field(min_length=1)
    expected_claim_text: str = Field(min_length=1)
    decision: ExpectedDecision
    generated_claim_ref: str | None = None
    candidate_generated_refs: list[str] = Field(default_factory=list)

    @field_validator("expected_claim_text")
    @classmethod
    def require_expected_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Expected claim text must be nonblank.")
        return value


class AlignmentReviewCase(BaseModel):
    """Blinded reviewer view for one case in the source snapshot."""

    model_config = ConfigDict(extra="forbid")

    case_ref: str = Field(pattern=r"^case_[0-9a-f]{64}$")
    generated_claims: list[GeneratedClaimDecision]
    expected_claims: list[ExpectedClaimDecision]

    @model_validator(mode="after")
    def validate_unique_candidate_references(self) -> AlignmentReviewCase:
        for decision in self.generated_claims:
            if len(decision.candidate_expected_refs) != len(
                set(decision.candidate_expected_refs)
            ):
                raise ValueError("Ambiguous expected-claim candidates must be unique.")
        for decision in self.expected_claims:
            if len(decision.candidate_generated_refs) != len(
                set(decision.candidate_generated_refs)
            ):
                raise ValueError(
                    "Unresolved generated-claim candidates must be unique."
                )
        return self


AlignmentSourceCaseDecisions.model_rebuild()


class AlignmentReview(BaseModel):
    """Reviewer-authored decisions, separate from the immutable source snapshot."""

    model_config = ConfigDict(extra="forbid")

    review_schema_version: Literal[2] = 2
    alignment_id: str = Field(min_length=1)
    base_artifact_sha256: str = Field(pattern=_SHA256)
    cases: list[AlignmentReviewCase] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_unique_case_refs(self) -> AlignmentReview:
        case_refs = [case.case_ref for case in self.cases]
        if len(case_refs) != len(set(case_refs)):
            raise ValueError("Review case references must be unique.")
        return self


class AlignmentRevision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    revision: int = Field(ge=1)
    previous_revision_sha256: str = Field(pattern=_SHA256)
    review_input_sha256: str = Field(pattern=_SHA256)
    created_at: datetime
    case_decisions: list[AlignmentSourceCaseDecisions] = Field(min_length=1)
    revision_sha256: str = Field(pattern=_SHA256)

    @field_validator("created_at")
    @classmethod
    def require_utc_created_at(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("Revision timestamp must include a timezone.")
        if value.utcoffset().total_seconds() != 0:
            raise ValueError("Revision timestamp must be UTC.")
        return value

    @model_validator(mode="after")
    def validate_revision_hash(self) -> AlignmentRevision:
        if self.revision_sha256 != revision_sha256(self):
            raise ValueError("Revision hash does not match revision content.")
        return self


class ClaimAlignmentArtifact(BaseModel):
    model_config = ConfigDict(extra="forbid")

    record_type: Literal["nexusai_claim_alignment"] = "nexusai_claim_alignment"
    schema_version: Literal[1] = 1
    policy_version: Literal["human_one_to_one_text_v1"] = "human_one_to_one_text_v1"
    alignment_id: str = Field(min_length=1)
    created_at: datetime
    raw_capture: RawCaptureReference
    benchmark: BenchmarkReference
    cases: list[AlignmentCaseSource] = Field(min_length=1)
    source_snapshot_sha256: str = Field(pattern=_SHA256)
    revisions: list[AlignmentRevision] = Field(default_factory=list)
    artifact_sha256: str = Field(pattern=_SHA256)

    @field_validator("alignment_id")
    @classmethod
    def require_alignment_id(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("alignment_id must be nonblank.")
        return value

    @field_validator("created_at")
    @classmethod
    def require_utc_created_at(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("Artifact timestamp must include a timezone.")
        if value.utcoffset().total_seconds() != 0:
            raise ValueError("Artifact timestamp must be UTC.")
        return value

    @model_validator(mode="after")
    def validate_artifact_integrity(self) -> ClaimAlignmentArtifact:
        if self.source_snapshot_sha256 != source_snapshot_sha256(self):
            raise ValueError("Alignment source snapshot hash is invalid.")
        case_ids = [case.case_id for case in self.cases]
        if len(case_ids) != len(set(case_ids)):
            raise ValueError("Alignment case IDs must be unique.")
        previous_hash = self.source_snapshot_sha256
        for expected_revision, revision in enumerate(self.revisions, start=1):
            if revision.revision != expected_revision:
                raise ValueError("Alignment revisions must be consecutively numbered.")
            if revision.previous_revision_sha256 != previous_hash:
                raise ValueError("Alignment revision chain is broken.")
            _validate_revision_decisions(self.cases, revision.case_decisions)
            previous_hash = revision.revision_sha256
        if self.artifact_sha256 != artifact_sha256(self):
            raise ValueError("Alignment artifact hash is invalid.")
        for case in self.cases:
            for generated in case.generated_claims:
                expected_ref = deterministic_generated_claim_ref(
                    self.raw_capture.sha256,
                    case.case_id,
                    generated.claim_index,
                    generated.claim_text,
                )
                if generated.generated_claim_ref != expected_ref:
                    raise ValueError(
                        "Generated claim reference does not match its raw identity."
                    )
            for expected in case.expected_claims:
                if expected.expected_claim_ref != _opaque_expected_ref(
                    case.case_id,
                    expected.claim_id,
                ):
                    raise ValueError(
                        "Expected claim reference does not match benchmark identity."
                    )
        return self

    @property
    def finalized(self) -> bool:
        return bool(self.revisions)


def _source_snapshot_payload(artifact: ClaimAlignmentArtifact | dict) -> dict:
    if isinstance(artifact, BaseModel):
        payload = artifact.model_dump(mode="json")
    else:
        payload = artifact
    return {
        key: payload[key]
        for key in (
            "record_type",
            "schema_version",
            "policy_version",
            "alignment_id",
            "created_at",
            "raw_capture",
            "benchmark",
            "cases",
        )
    }


def source_snapshot_sha256(artifact: ClaimAlignmentArtifact | dict) -> str:
    return _canonical_sha256(_source_snapshot_payload(artifact))


def revision_sha256(revision: AlignmentRevision | dict) -> str:
    payload = (
        revision.model_dump(mode="json")
        if isinstance(revision, BaseModel)
        else dict(revision)
    )
    payload.pop("revision_sha256", None)
    return _canonical_sha256(payload)


def artifact_sha256(artifact: ClaimAlignmentArtifact | dict) -> str:
    payload = (
        artifact.model_dump(mode="json")
        if isinstance(artifact, BaseModel)
        else dict(artifact)
    )
    payload.pop("artifact_sha256", None)
    return _canonical_sha256(payload)


def _build_artifact(payload: dict) -> ClaimAlignmentArtifact:
    payload["source_snapshot_sha256"] = source_snapshot_sha256(payload)
    payload["artifact_sha256"] = artifact_sha256(payload)
    return ClaimAlignmentArtifact.model_validate(payload)


def _decision_payload(decision: BaseModel) -> dict:
    return decision.model_dump(mode="json")


def _validate_reviewed_decision(decision: _ReviewedDecision) -> None:
    if not decision.reviewer or not decision.rationale or decision.decided_at is None:
        raise ValueError(
            "Finalized alignment decisions require reviewer, rationale, and UTC time."
        )


def _utc_timestamp(value: datetime | None, label: str) -> datetime:
    timestamp = value or datetime.now(UTC)
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise ValueError(f"{label} must be timezone-aware UTC.")
    if timestamp.utcoffset().total_seconds() != 0:
        raise ValueError(f"{label} must be UTC.")
    return timestamp


def _utc_isoformat(value: datetime) -> str:
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _validate_revision_decisions(
    sources: list[AlignmentCaseSource],
    decision_cases: list[AlignmentSourceCaseDecisions],
) -> None:
    source_by_case = {case.case_id: case for case in sources}
    decision_by_case = {case.case_id: case for case in decision_cases}
    if len(decision_by_case) != len(decision_cases):
        raise ValueError("Alignment decision case IDs must be unique.")
    if source_by_case.keys() != decision_by_case.keys():
        raise ValueError("Every source case must have exactly one decision record.")

    for case_id, source in source_by_case.items():
        decisions = decision_by_case[case_id]
        generated_by_ref = {
            claim.generated_claim_ref: claim for claim in source.generated_claims
        }
        expected_by_ref = {
            claim.expected_claim_ref: claim for claim in source.expected_claims
        }
        generated_decisions = {
            item.generated_claim_ref: item for item in decisions.generated_claims
        }
        expected_decisions = {
            item.expected_claim_ref: item for item in decisions.expected_claims
        }
        if len(generated_decisions) != len(decisions.generated_claims):
            raise ValueError("Generated claim decisions must be unique.")
        if len(expected_decisions) != len(decisions.expected_claims):
            raise ValueError("Expected claim decisions must be unique.")
        if generated_decisions.keys() != generated_by_ref.keys():
            raise ValueError(
                f"{case_id}: every generated claim must have one decision."
            )
        if expected_decisions.keys() != expected_by_ref.keys():
            raise ValueError(
                f"{case_id}: every expected claim must have one coverage decision."
            )

        used_expected: set[str] = set()
        used_generated: set[str] = set()
        for ref, decision in generated_decisions.items():
            if decision.generated_claim_text != generated_by_ref[ref].claim_text:
                raise ValueError("Decision claim text differs from raw claim snapshot.")
            if decision.decision == "pending":
                raise ValueError(
                    "Finalized revisions cannot contain pending decisions."
                )
            if source.workflow_outcome != "completed":
                if (
                    decision.decision != "not_assessed"
                    or decision.expected_claim_ref is not None
                    or decision.candidate_expected_refs
                    or decision.duplicate_of_generated_ref is not None
                ):
                    raise ValueError(
                        f"{case_id}: non-completed workflow claims are not assessed."
                    )
                continue
            _validate_reviewed_decision(decision)
            if decision.decision == "not_assessed":
                raise ValueError(
                    f"{case_id}: completed workflow claims require a decision."
                )
            if decision.decision == "matched":
                expected_ref = decision.expected_claim_ref
                if expected_ref not in expected_by_ref or expected_ref in used_expected:
                    raise ValueError(
                        "A generated claim must match one unique existing expected claim."
                    )
                if (
                    decision.candidate_expected_refs
                    or decision.duplicate_of_generated_ref is not None
                ):
                    raise ValueError("Matched decisions cannot have other targets.")
                used_expected.add(expected_ref)
            elif decision.decision == "ambiguous":
                if (
                    decision.expected_claim_ref is not None
                    or not decision.candidate_expected_refs
                    or not set(decision.candidate_expected_refs)
                    <= expected_by_ref.keys()
                    or decision.duplicate_of_generated_ref is not None
                ):
                    raise ValueError(
                        "Ambiguous decisions require valid candidates only."
                    )
            elif decision.decision == "duplicate":
                duplicate_ref = decision.duplicate_of_generated_ref
                if (
                    duplicate_ref not in generated_by_ref
                    or duplicate_ref == ref
                    or decision.expected_claim_ref is not None
                    or decision.candidate_expected_refs
                ):
                    raise ValueError(
                        "Duplicate decisions must reference another claim."
                    )
                target_decision = generated_decisions[duplicate_ref]
                if target_decision.decision in {"duplicate", "not_assessed"}:
                    raise ValueError("Duplicate target must be a non-duplicate claim.")
            elif decision.decision == "unmatched" and (
                decision.expected_claim_ref is not None
                or decision.candidate_expected_refs
                or decision.duplicate_of_generated_ref is not None
            ):
                raise ValueError(
                    "Unmatched decisions cannot reference expected claims."
                )

        for expected_ref, decision in expected_decisions.items():
            if decision.expected_claim_text != expected_by_ref[expected_ref].claim_text:
                raise ValueError("Decision claim text differs from benchmark snapshot.")
            if decision.decision == "pending":
                raise ValueError(
                    "Finalized revisions cannot contain pending decisions."
                )
            if source.workflow_outcome != "completed":
                if (
                    decision.decision != "not_assessed"
                    or decision.generated_claim_ref is not None
                    or decision.candidate_generated_refs
                ):
                    raise ValueError(
                        f"{case_id}: expected claims in non-completed cases "
                        "must be not_assessed."
                    )
                continue
            _validate_reviewed_decision(decision)
            if decision.decision == "not_assessed":
                raise ValueError(
                    f"{case_id}: completed workflow claims require coverage decisions."
                )
            if decision.decision == "matched":
                generated_ref = decision.generated_claim_ref
                generated_decision = generated_decisions.get(generated_ref)
                if (
                    generated_ref not in generated_by_ref
                    or generated_ref in used_generated
                    or generated_decision is None
                    or generated_decision.decision != "matched"
                    or generated_decision.expected_claim_ref != expected_ref
                    or decision.candidate_generated_refs
                ):
                    raise ValueError("Expected and generated match decisions disagree.")
                used_generated.add(generated_ref)
            elif decision.decision == "missing":
                if (
                    decision.generated_claim_ref is not None
                    or decision.candidate_generated_refs
                ):
                    raise ValueError(
                        "Missing predictions cannot reference generated claims."
                    )
            elif decision.decision == "unresolved":
                if (
                    decision.generated_claim_ref is not None
                    or not decision.candidate_generated_refs
                    or not set(decision.candidate_generated_refs)
                    <= generated_by_ref.keys()
                ):
                    raise ValueError("Unresolved decisions require valid candidates.")
                for generated_ref in decision.candidate_generated_refs:
                    generated_decision = generated_decisions[generated_ref]
                    if (
                        generated_decision.decision != "ambiguous"
                        or expected_ref
                        not in generated_decision.candidate_expected_refs
                    ):
                        raise ValueError(
                            "Unresolved expected claims must mirror ambiguous "
                            "generated-claim decisions."
                        )

        for ref, decision in generated_decisions.items():
            if source.workflow_outcome != "completed":
                continue
            if decision.decision == "matched":
                expected_decision = expected_decisions[decision.expected_claim_ref]
                if (
                    expected_decision.decision != "matched"
                    or expected_decision.generated_claim_ref != ref
                ):
                    raise ValueError("Generated and expected match decisions disagree.")
            if decision.decision == "ambiguous":
                for expected_ref in decision.candidate_expected_refs:
                    expected_decision = expected_decisions[expected_ref]
                    if (
                        expected_decision.decision != "unresolved"
                        or ref not in expected_decision.candidate_generated_refs
                    ):
                        raise ValueError(
                            "Ambiguous decisions must be mirrored by unresolved "
                            "expected-claim decisions."
                        )


def _raw_claim_texts(raw_case) -> list[str]:
    claims = raw_case.verification_claims
    if claims is None:
        return []
    if not isinstance(claims, list):
        raise TypeError(f"{raw_case.case_id}: verification claims must be a list.")
    texts: list[str] = []
    for index, claim in enumerate(claims):
        if not isinstance(claim, dict) or not isinstance(claim.get("claim"), str):
            raise TypeError(
                f"{raw_case.case_id}: generated claim at index {index} "
                "has no text field."
            )
        if not claim["claim"].strip():
            raise ValueError(
                f"{raw_case.case_id}: generated claim at index {index} is blank."
            )
        texts.append(claim["claim"])
    return texts


def _opaque_expected_ref(case_id: str, claim_id: str) -> str:
    return f"exp_{_canonical_sha256([case_id, claim_id])}"


def _review_case_ref(alignment_id: str, case_id: str) -> str:
    return f"case_{_canonical_sha256([alignment_id, case_id])}"


def create_alignment_draft(
    raw_run: RawWorkflowRun,
    benchmark: EvaluationBenchmark,
    *,
    raw_sha256: str,
    benchmark_sha256: str,
    hash_basis: HashBasis = "canonical_json",
    alignment_id: str | None = None,
    created_at: datetime | None = None,
) -> ClaimAlignmentArtifact:
    """Create an immutable text-only source snapshot; no decisions are inferred."""
    if not _is_sha256(raw_sha256) or not _is_sha256(benchmark_sha256):
        raise ValueError("Raw and benchmark references require SHA-256 hashes.")
    raw_cases = {case.case_id: case for case in raw_run.cases}
    benchmark_cases = {case.case_id: case for case in benchmark.cases}
    if raw_cases.keys() != benchmark_cases.keys():
        raise ValueError("Raw capture and benchmark case IDs must match exactly.")

    source_cases: list[AlignmentCaseSource] = []
    for benchmark_case in benchmark.cases:
        case_id = benchmark_case.case_id
        raw_case = raw_cases[case_id]
        if raw_case.research_question != benchmark_case.research_question:
            raise ValueError(
                f"{case_id}: raw research question does not match the benchmark."
            )
        generated_claims = []
        for index, text in enumerate(_raw_claim_texts(raw_case)):
            generated_claims.append(
                GeneratedClaimText(
                    generated_claim_ref=deterministic_generated_claim_ref(
                        raw_sha256,
                        case_id,
                        index,
                        text,
                    ),
                    claim_index=index,
                    claim_text=text,
                    normalized_text_sha256=claim_content_sha256(text),
                )
            )
        expected_claims = [
            ExpectedClaimText(
                expected_claim_ref=_opaque_expected_ref(case_id, claim.claim_id),
                claim_id=claim.claim_id,
                claim_text=claim.text,
                normalized_text_sha256=claim_content_sha256(claim.text),
            )
            for claim in benchmark_case.expected_claims
        ]
        source_cases.append(
            AlignmentCaseSource(
                case_id=case_id,
                workflow_outcome=raw_case.outcome,
                generated_claims=generated_claims,
                expected_claims=expected_claims,
            )
        )

    timestamp = created_at or datetime.now(UTC)
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise ValueError("Alignment creation time must be timezone-aware.")
    payload = {
        "record_type": "nexusai_claim_alignment",
        "schema_version": 1,
        "policy_version": "human_one_to_one_text_v1",
        "alignment_id": alignment_id or str(uuid4()),
        "created_at": _utc_isoformat(timestamp),
        "raw_capture": {
            "capture_id": raw_run.capture_id,
            "schema_version": raw_run.schema_version,
            "sha256": raw_sha256,
            "hash_basis": hash_basis,
        },
        "benchmark": {
            "schema_version": benchmark.schema_version,
            "sha256": benchmark_sha256,
        },
        "cases": [case.model_dump(mode="json") for case in source_cases],
        "revisions": [],
    }
    return _build_artifact(payload)


def create_review_template(
    artifact: ClaimAlignmentArtifact,
) -> AlignmentReview:
    prior = (
        {case.case_id: case for case in artifact.revisions[-1].case_decisions}
        if artifact.revisions
        else {}
    )
    source_by_case = {case.case_id: case for case in artifact.cases}
    cases = []
    for source in artifact.cases:
        previous = prior.get(source.case_id)
        if previous is not None:
            cases.append(
                AlignmentReviewCase(
                    case_ref=_review_case_ref(artifact.alignment_id, source.case_id),
                    generated_claims=[
                        GeneratedClaimDecision(
                            generated_claim_ref=item.generated_claim_ref,
                            generated_claim_text=next(
                                claim.claim_text
                                for claim in source_by_case[
                                    source.case_id
                                ].generated_claims
                                if claim.generated_claim_ref == item.generated_claim_ref
                            ),
                            decision=item.decision,
                            expected_claim_ref=item.expected_claim_ref,
                            candidate_expected_refs=item.candidate_expected_refs,
                            duplicate_of_generated_ref=item.duplicate_of_generated_ref,
                        )
                        for item in previous.generated_claims
                    ],
                    expected_claims=[
                        ExpectedClaimDecision(
                            expected_claim_ref=item.expected_claim_ref,
                            expected_claim_text=next(
                                claim.claim_text
                                for claim in source_by_case[
                                    source.case_id
                                ].expected_claims
                                if claim.expected_claim_ref == item.expected_claim_ref
                            ),
                            decision=item.decision,
                            generated_claim_ref=item.generated_claim_ref,
                            candidate_generated_refs=item.candidate_generated_refs,
                        )
                        for item in previous.expected_claims
                    ],
                )
            )
        else:
            is_completed = source.workflow_outcome == "completed"
            cases.append(
                AlignmentReviewCase(
                    case_ref=_review_case_ref(artifact.alignment_id, source.case_id),
                    generated_claims=[
                        GeneratedClaimDecision(
                            generated_claim_ref=claim.generated_claim_ref,
                            generated_claim_text=claim.claim_text,
                            decision="pending" if is_completed else "not_assessed",
                        )
                        for claim in source.generated_claims
                    ],
                    expected_claims=[
                        ExpectedClaimDecision(
                            expected_claim_ref=claim.expected_claim_ref,
                            expected_claim_text=claim.claim_text,
                            decision="pending" if is_completed else "not_assessed",
                        )
                        for claim in source.expected_claims
                    ],
                )
            )
    return AlignmentReview(
        alignment_id=artifact.alignment_id,
        base_artifact_sha256=artifact.artifact_sha256,
        cases=cases,
    )


def _validate_review(
    artifact: ClaimAlignmentArtifact,
    review: AlignmentReview,
) -> list[AlignmentSourceCaseDecisions]:
    if review.alignment_id != artifact.alignment_id:
        raise ValueError("Review alignment_id does not match the source artifact.")
    if review.base_artifact_sha256 != artifact.artifact_sha256:
        raise ValueError("Review is stale; base artifact hash does not match.")
    review_by_ref = {case.case_ref: case for case in review.cases}
    expected_case_refs = {
        _review_case_ref(artifact.alignment_id, source.case_id): source
        for source in artifact.cases
    }
    if review_by_ref.keys() != expected_case_refs.keys():
        raise ValueError(
            "Every source case must have exactly one blinded review record."
        )
    decisions = [
        AlignmentSourceCaseDecisions(
            case_id=source.case_id,
            generated_claims=review_by_ref[case_ref].generated_claims,
            expected_claims=review_by_ref[case_ref].expected_claims,
        )
        for case_ref, source in expected_case_refs.items()
    ]
    _validate_revision_decisions(artifact.cases, decisions)
    return decisions


def finalize_alignment(
    artifact: ClaimAlignmentArtifact,
    review: AlignmentReview,
    *,
    review_input_sha256: str,
    created_at: datetime | None = None,
) -> ClaimAlignmentArtifact:
    if artifact.revisions:
        raise ValueError("Use revise_alignment for an already finalized artifact.")
    case_decisions = _validate_review(artifact, review)
    timestamp = _utc_timestamp(created_at, "Revision timestamp")
    revision_payload = {
        "revision": 1,
        "previous_revision_sha256": artifact.source_snapshot_sha256,
        "review_input_sha256": review_input_sha256,
        "created_at": _utc_isoformat(timestamp),
        "case_decisions": [case.model_dump(mode="json") for case in case_decisions],
    }
    revision_payload["revision_sha256"] = revision_sha256(revision_payload)
    revisions = [revision_payload]
    return _build_artifact(
        {
            **_source_snapshot_payload(artifact),
            "raw_capture": artifact.raw_capture.model_dump(mode="json"),
            "benchmark": artifact.benchmark.model_dump(mode="json"),
            "cases": [case.model_dump(mode="json") for case in artifact.cases],
            "source_snapshot_sha256": artifact.source_snapshot_sha256,
            "revisions": revisions,
            "artifact_sha256": "",
        }
    )


def revise_alignment(
    artifact: ClaimAlignmentArtifact,
    review: AlignmentReview,
    *,
    review_input_sha256: str,
    created_at: datetime | None = None,
) -> ClaimAlignmentArtifact:
    if not artifact.revisions:
        raise ValueError("Finalize a draft before creating a revision.")
    case_decisions = _validate_review(artifact, review)
    timestamp = _utc_timestamp(created_at, "Revision timestamp")
    revision_payload = {
        "revision": len(artifact.revisions) + 1,
        "previous_revision_sha256": artifact.revisions[-1].revision_sha256,
        "review_input_sha256": review_input_sha256,
        "created_at": _utc_isoformat(timestamp),
        "case_decisions": [case.model_dump(mode="json") for case in case_decisions],
    }
    revision_payload["revision_sha256"] = revision_sha256(revision_payload)
    return _build_artifact(
        {
            **_source_snapshot_payload(artifact),
            "raw_capture": artifact.raw_capture.model_dump(mode="json"),
            "benchmark": artifact.benchmark.model_dump(mode="json"),
            "cases": [case.model_dump(mode="json") for case in artifact.cases],
            "source_snapshot_sha256": artifact.source_snapshot_sha256,
            "revisions": [
                *[revision.model_dump(mode="json") for revision in artifact.revisions],
                revision_payload,
            ],
            "artifact_sha256": "",
        }
    )


def load_alignment(path: str | Path) -> tuple[ClaimAlignmentArtifact, bytes]:
    content = Path(path).read_bytes()
    artifact = ClaimAlignmentArtifact.model_validate_json(content)
    return artifact, content


def validate_alignment_sources(
    artifact: ClaimAlignmentArtifact,
    raw_bytes: bytes,
    benchmark_bytes: bytes,
) -> None:
    raw_run = RawWorkflowRun.model_validate_json(raw_bytes)
    actual_raw_hash = (
        sha256_bytes(raw_bytes)
        if artifact.raw_capture.hash_basis == "exact_file_bytes"
        else sha256_bytes(canonical_json_bytes(raw_run))
    )
    if actual_raw_hash != artifact.raw_capture.sha256:
        raise ValueError("Raw capture hash does not match alignment reference.")
    if sha256_bytes(benchmark_bytes) != artifact.benchmark.sha256:
        raise ValueError("Benchmark hash does not match alignment reference.")

    benchmark = load_benchmark_data(benchmark_bytes)
    if raw_run.capture_id != artifact.raw_capture.capture_id:
        raise ValueError("Raw capture ID does not match alignment reference.")
    expected = create_alignment_draft(
        raw_run,
        benchmark,
        raw_sha256=artifact.raw_capture.sha256,
        benchmark_sha256=artifact.benchmark.sha256,
        hash_basis=artifact.raw_capture.hash_basis,
        alignment_id=artifact.alignment_id,
        created_at=artifact.created_at,
    )
    if (
        expected.cases != artifact.cases
        or expected.raw_capture != artifact.raw_capture
        or expected.benchmark != artifact.benchmark
        or expected.source_snapshot_sha256 != artifact.source_snapshot_sha256
    ):
        raise ValueError("Alignment source snapshot does not match source files.")


def load_benchmark_data(content: bytes) -> EvaluationBenchmark:
    return EvaluationBenchmark.model_validate(json.loads(content.decode("utf-8")))


def write_json(path: str | Path, value: BaseModel) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(value.model_dump(mode="json"), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def _read_raw_and_benchmark(
    raw_path: str | Path,
    benchmark_path: str | Path,
) -> tuple[RawWorkflowRun, EvaluationBenchmark, bytes, bytes]:
    raw_bytes = Path(raw_path).read_bytes()
    benchmark_bytes = Path(benchmark_path).read_bytes()
    raw_run = RawWorkflowRun.model_validate_json(raw_bytes)
    benchmark = load_benchmark_data(benchmark_bytes)
    return raw_run, benchmark, raw_bytes, benchmark_bytes


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare and validate human-reviewed claim alignments."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser("prepare")
    prepare.add_argument("--raw", required=True)
    prepare.add_argument("--benchmark", default="evaluation/test-cases.json")
    prepare.add_argument("--draft", required=True)
    prepare.add_argument("--review-template", required=True)

    template = subparsers.add_parser("review-template")
    template.add_argument("--artifact", required=True)
    template.add_argument("--output", required=True)

    finalize = subparsers.add_parser("finalize")
    finalize.add_argument("--draft", required=True)
    finalize.add_argument("--review", required=True)
    finalize.add_argument("--output", required=True)

    revise = subparsers.add_parser("revise")
    revise.add_argument("--previous", required=True)
    revise.add_argument("--review", required=True)
    revise.add_argument("--output", required=True)

    validate = subparsers.add_parser("validate")
    validate.add_argument("--artifact", required=True)
    validate.add_argument("--raw", required=True)
    validate.add_argument("--benchmark", default="evaluation/test-cases.json")

    args = parser.parse_args()
    if args.command == "prepare":
        raw_run, benchmark, raw_bytes, benchmark_bytes = _read_raw_and_benchmark(
            args.raw,
            args.benchmark,
        )
        artifact = create_alignment_draft(
            raw_run,
            benchmark,
            raw_sha256=sha256_bytes(raw_bytes),
            benchmark_sha256=sha256_bytes(benchmark_bytes),
            hash_basis="exact_file_bytes",
        )
        write_json(args.draft, artifact)
        write_json(args.review_template, create_review_template(artifact))
    elif args.command == "review-template":
        artifact, _ = load_alignment(args.artifact)
        write_json(args.output, create_review_template(artifact))
    elif args.command in {"finalize", "revise"}:
        previous_path = args.draft if args.command == "finalize" else args.previous
        artifact, _ = load_alignment(previous_path)
        review_bytes = Path(args.review).read_bytes()
        review = AlignmentReview.model_validate_json(review_bytes)
        if args.command == "finalize":
            result = finalize_alignment(
                artifact,
                review,
                review_input_sha256=sha256_bytes(review_bytes),
            )
        else:
            result = revise_alignment(
                artifact,
                review,
                review_input_sha256=sha256_bytes(review_bytes),
            )
        write_json(args.output, result)
    else:
        artifact, _ = load_alignment(args.artifact)
        raw_bytes = Path(args.raw).read_bytes()
        benchmark_bytes = Path(args.benchmark).read_bytes()
        validate_alignment_sources(artifact, raw_bytes, benchmark_bytes)
        print(f"Valid alignment artifact {artifact.alignment_id}")


if __name__ == "__main__":
    main()
