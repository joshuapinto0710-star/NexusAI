"""Strict schemas for system-generated evaluation inputs and metric reports."""

import hashlib
import unicodedata
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    field_validator,
    model_validator,
)

from evaluation.benchmark import VerificationStatus


def normalized_claim_content(claim: str) -> str:
    """Normalize Unicode compatibility forms and collapse whitespace only."""
    return " ".join(unicodedata.normalize("NFKC", claim).split())


def claim_content_sha256(claim: str) -> str:
    """Hash normalized UTF-8 claim text; case and punctuation are preserved."""
    normalized = normalized_claim_content(claim)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


class SystemClaimPrediction(BaseModel):
    """One production claim mapped to a benchmark claim ID by the run adapter."""

    model_config = ConfigDict(extra="forbid")

    claim_id: str = Field(min_length=1)
    claim: str = Field(min_length=1)
    status: VerificationStatus
    source_urls: list[HttpUrl]
    evidence_excerpt: str
    rationale: str

    @field_validator("claim_id", "claim")
    @classmethod
    def require_non_whitespace_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Field must contain non-whitespace text.")
        return value


class SystemCitationPrediction(BaseModel):
    """A report citation associated with a predicted claim, without gold labels."""

    model_config = ConfigDict(extra="forbid")

    claim_id: str | None = None
    unmatched_claim_id: str | None = None
    source_url: HttpUrl

    @model_validator(mode="after")
    def validate_claim_reference(self) -> "SystemCitationPrediction":
        if (self.claim_id is None) == (self.unmatched_claim_id is None):
            raise ValueError(
                "A citation must reference exactly one mapped or unmatched claim."
            )
        claim_reference = self.claim_id or self.unmatched_claim_id
        if claim_reference is None or not claim_reference.strip():
            raise ValueError("Claim reference must contain non-whitespace text.")
        return self


class UnmatchedSystemClaim(BaseModel):
    """System-generated claim not mapped to any benchmark claim."""

    model_config = ConfigDict(extra="forbid")

    unmatched_claim_id: str = Field(min_length=1)
    claim: str = Field(min_length=1)
    status: VerificationStatus
    source_urls: list[HttpUrl]
    evidence_excerpt: str
    rationale: str

    @field_validator("unmatched_claim_id", "claim")
    @classmethod
    def require_non_whitespace_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Field must contain non-whitespace text.")
        return value


class UnmatchedClaimAdjudication(BaseModel):
    """Human-supplied label kept separate from system-generated run output."""

    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(min_length=1)
    unmatched_claim_id: str = Field(min_length=1)
    claim_content_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    expected_status: VerificationStatus
    adjudicator: str = Field(min_length=1)
    rationale: str = Field(min_length=1)

    @field_validator("case_id", "unmatched_claim_id", "adjudicator", "rationale")
    @classmethod
    def require_non_whitespace_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Field must contain non-whitespace text.")
        return value


class EvaluationAdjudications(BaseModel):
    """Optional independent labels for unmatched claims in one system run."""

    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(min_length=1)
    adjudications: list[UnmatchedClaimAdjudication] = Field(default_factory=list)

    @field_validator("run_id")
    @classmethod
    def require_non_whitespace_run_id(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Run ID must contain non-whitespace text.")
        return value

    @model_validator(mode="after")
    def validate_unique_adjudications(self) -> "EvaluationAdjudications":
        keys = [(item.case_id, item.unmatched_claim_id) for item in self.adjudications]
        if len(keys) != len(set(keys)):
            raise ValueError("Unmatched claim adjudications must be unique.")
        return self


class SystemCaseOutput(BaseModel):
    """System-produced data for one benchmark case; empty lists are observable output."""

    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(min_length=1)
    retrieved_source_urls: list[HttpUrl]
    claims: list[SystemClaimPrediction]
    unmatched_claims: list[UnmatchedSystemClaim]
    citations: list[SystemCitationPrediction]

    @field_validator("case_id")
    @classmethod
    def require_non_whitespace_case_id(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Case ID must contain non-whitespace text.")
        return value

    @model_validator(mode="after")
    def validate_claim_mapping(self) -> "SystemCaseOutput":
        claim_ids = [claim.claim_id for claim in self.claims]
        if len(claim_ids) != len(set(claim_ids)):
            raise ValueError("System claim predictions must have unique claim IDs.")
        unmatched_ids = [claim.unmatched_claim_id for claim in self.unmatched_claims]
        if len(unmatched_ids) != len(set(unmatched_ids)):
            raise ValueError("Unmatched system claim IDs must be unique.")
        if set(claim_ids) & set(unmatched_ids):
            raise ValueError("Mapped and unmatched claim IDs must be distinct.")
        known_claim_ids = set(claim_ids)
        known_unmatched_ids = set(unmatched_ids)
        unknown_mapped_citations = {
            citation.claim_id
            for citation in self.citations
            if citation.claim_id is not None
            and citation.claim_id not in known_claim_ids
        }
        unknown_unmatched_citations = {
            citation.unmatched_claim_id
            for citation in self.citations
            if citation.unmatched_claim_id is not None
            and citation.unmatched_claim_id not in known_unmatched_ids
        }
        if unknown_mapped_citations or unknown_unmatched_citations:
            raise ValueError(
                "System citations reference missing claim predictions: "
                f"mapped={sorted(unknown_mapped_citations)}, "
                f"unmatched={sorted(unknown_unmatched_citations)}"
            )
        return self


class EvaluationRun(BaseModel):
    """System output input, deliberately separate from benchmark ground truth."""

    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(min_length=1)
    benchmark_schema_version: Literal[2]
    cases: list[SystemCaseOutput] = Field(min_length=1)

    @field_validator("run_id")
    @classmethod
    def require_non_whitespace_run_id(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Run ID must contain non-whitespace text.")
        return value

    @model_validator(mode="after")
    def validate_unique_case_outputs(self) -> "EvaluationRun":
        case_ids = [case.case_id for case in self.cases]
        if len(case_ids) != len(set(case_ids)):
            raise ValueError("Evaluation run case IDs must be unique.")
        return self


class EvaluationInputHashes(BaseModel):
    """Hashes of exact file bytes or canonical JSON for in-memory inputs."""

    model_config = ConfigDict(extra="forbid")

    hash_basis: Literal["raw_file_bytes", "canonical_model_json"]
    benchmark_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    system_run_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    adjudications_sha256: str | None = Field(
        default=None,
        pattern=r"^[0-9a-f]{64}$",
    )
    adjudications_file_supplied: bool

    @model_validator(mode="after")
    def validate_adjudication_hash_presence(self) -> "EvaluationInputHashes":
        if self.adjudications_file_supplied != (self.adjudications_sha256 is not None):
            raise ValueError(
                "Adjudication input presence must match the adjudication hash."
            )
        return self


class EvaluationReport(BaseModel):
    """Computed metric report; it is not itself a system run."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    benchmark_schema_version: Literal[2]
    k_values: list[int]
    aggregation_policy: Literal["macro_mean_over_defined_cases"]
    case_count: int = Field(ge=1)
    complete: bool
    incomplete_reasons: list[str]
    adjudications_applied: list[dict[str, object]]
    input_hashes: EvaluationInputHashes
    per_case: list[dict[str, object]]
    aggregate: dict[str, object]
