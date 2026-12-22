"""Schemas and loading helpers for the frozen, ground-truth benchmark."""

import json
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

VerificationStatus = Literal[
    "verified",
    "contradicted",
    "unsupported",
    "insufficient_evidence",
]
EvidenceRelation = Literal["supports", "contradicts", "insufficient", "unrelated"]


def _validate_http_url(value: str) -> str:
    if (
        not value
        or value != value.strip()
        or any(character.isspace() for character in value)
    ):
        raise ValueError("URL must be a valid absolute HTTP(S) URL.")
    try:
        parsed = urlsplit(value)
        hostname = parsed.hostname
        _ = parsed.port
    except ValueError as exc:
        raise ValueError("URL must be a valid absolute HTTP(S) URL.") from exc
    if (
        parsed.scheme.lower() not in {"http", "https"}
        or not parsed.netloc
        or parsed.netloc.endswith(":")
        or not hostname
        or parsed.username is not None
        or parsed.password is not None
    ):
        raise ValueError("URL must be a valid absolute HTTP(S) URL.")
    return value


class BenchmarkSource(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    url: str
    publisher: str = Field(min_length=1)
    provenance_note: str = Field(min_length=1)
    evidence_excerpts: list[str] = Field(min_length=1)

    @field_validator("source_id", "title", "publisher", "provenance_note")
    @classmethod
    def require_non_whitespace_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Field must contain non-whitespace text.")
        return value

    @field_validator("url")
    @classmethod
    def require_http_url(cls, value: str) -> str:
        return _validate_http_url(value)

    @field_validator("evidence_excerpts")
    @classmethod
    def require_nonempty_excerpts(cls, values: list[str]) -> list[str]:
        if any(not excerpt.strip() for excerpt in values):
            raise ValueError("Evidence excerpts must contain non-whitespace text.")
        return values


class ClaimEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_url: str
    excerpt: str = Field(min_length=1)
    relation: EvidenceRelation

    @field_validator("source_url")
    @classmethod
    def require_http_url(cls, value: str) -> str:
        return _validate_http_url(value)

    @field_validator("excerpt")
    @classmethod
    def require_non_whitespace_excerpt(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Evidence excerpt must contain non-whitespace text.")
        return value


class ExpectedClaim(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim_id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    expected_status: VerificationStatus
    expected_supporting_source_urls: list[str] = Field(default_factory=list)
    expected_contradicting_source_urls: list[str] = Field(default_factory=list)
    evidence: list[ClaimEvidence] = Field(min_length=1)
    label_rationale: str = Field(min_length=1)

    @field_validator("claim_id", "text", "label_rationale")
    @classmethod
    def require_non_whitespace_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Field must contain non-whitespace text.")
        return value

    @field_validator(
        "expected_supporting_source_urls",
        "expected_contradicting_source_urls",
    )
    @classmethod
    def validate_source_urls(cls, values: list[str]) -> list[str]:
        return [_validate_http_url(value) for value in values]

    @model_validator(mode="after")
    def validate_status_evidence_consistency(self) -> "ExpectedClaim":
        supporting = set(self.expected_supporting_source_urls)
        contradicting = set(self.expected_contradicting_source_urls)
        if supporting & contradicting:
            raise ValueError(
                "A source URL cannot be both supporting and contradicting."
            )

        evidence_supporting = {
            item.source_url for item in self.evidence if item.relation == "supports"
        }
        evidence_contradicting = {
            item.source_url for item in self.evidence if item.relation == "contradicts"
        }
        if supporting != evidence_supporting:
            raise ValueError(
                "Supporting source URLs must match evidence labeled supports."
            )
        if contradicting != evidence_contradicting:
            raise ValueError(
                "Contradicting source URLs must match evidence labeled contradicts."
            )
        if self.expected_status == "verified" and not supporting:
            raise ValueError("A verified claim requires supporting source evidence.")
        if self.expected_status == "verified" and contradicting:
            raise ValueError(
                "A verified claim cannot have contradicting source evidence."
            )
        if self.expected_status == "contradicted" and not contradicting:
            raise ValueError(
                "A contradicted claim requires contradicting source evidence."
            )
        if self.expected_status == "unsupported" and (supporting or contradicting):
            raise ValueError(
                "An unsupported claim cannot have supporting or contradicting "
                "source evidence."
            )
        return self


class CitationAssociation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim_id: str = Field(min_length=1)
    source_url: str
    cited_excerpt: str = Field(min_length=1)
    expected_relation: EvidenceRelation
    citation_relevant: bool = Field(
        description="Whether the cited evidence is materially relevant to the claim."
    )
    citation_supports_claim: bool = Field(
        description="Whether the cited evidence supports the claim as stated."
    )

    @field_validator("claim_id")
    @classmethod
    def require_non_whitespace_claim_id(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Claim ID must contain non-whitespace text.")
        return value

    @field_validator("source_url")
    @classmethod
    def require_http_url(cls, value: str) -> str:
        return _validate_http_url(value)

    @field_validator("cited_excerpt")
    @classmethod
    def require_non_whitespace_excerpt(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Cited excerpt must contain non-whitespace text.")
        return value

    @model_validator(mode="after")
    def validate_citation_semantics(self) -> "CitationAssociation":
        expected_relevant = self.expected_relation != "unrelated"
        expected_support = self.expected_relation == "supports"
        if self.citation_relevant != expected_relevant:
            raise ValueError(
                "citation_relevant must match the annotated evidence relation."
            )
        if self.citation_supports_claim != expected_support:
            raise ValueError(
                "citation_supports_claim must be true only for supporting evidence."
            )
        return self


class CitationExclusion(BaseModel):
    """Evidence intentionally excluded from citation scoring, with a reason."""

    model_config = ConfigDict(extra="forbid")

    claim_id: str = Field(min_length=1)
    source_url: str
    excerpt: str = Field(min_length=1)
    rationale: str = Field(min_length=1)

    @field_validator("claim_id", "rationale")
    @classmethod
    def require_non_whitespace_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Field must contain non-whitespace text.")
        return value

    @field_validator("source_url")
    @classmethod
    def require_http_url(cls, value: str) -> str:
        return _validate_http_url(value)

    @field_validator("excerpt")
    @classmethod
    def require_non_whitespace_excerpt(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Excerpt must contain non-whitespace text.")
        return value


class BenchmarkCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(min_length=1)
    research_question: str = Field(min_length=1)
    categories: list[str] = Field(min_length=1)
    sources: list[BenchmarkSource] = Field(min_length=1)
    expected_claims: list[ExpectedClaim] = Field(min_length=1)
    citation_associations: list[CitationAssociation] = Field(default_factory=list)
    citation_exclusions: list[CitationExclusion] = Field(default_factory=list)
    adjudication_policy: str | None = None

    @property
    def relevant_source_urls(self) -> set[str]:
        """Sources with evidence relevant to a claim, including contradictions."""
        return {
            evidence.source_url
            for claim in self.expected_claims
            for evidence in claim.evidence
            if evidence.relation != "unrelated"
        }

    @field_validator("case_id", "research_question")
    @classmethod
    def require_non_whitespace_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Field must contain non-whitespace text.")
        return value

    @field_validator("categories")
    @classmethod
    def require_nonempty_categories(cls, values: list[str]) -> list[str]:
        if any(not category.strip() for category in values):
            raise ValueError("Categories must contain non-whitespace text.")
        if len(set(values)) != len(values):
            raise ValueError("Categories must be unique within a case.")
        return values

    @model_validator(mode="after")
    def validate_references(self) -> "BenchmarkCase":
        source_by_url = {source.url: source for source in self.sources}
        if len(source_by_url) != len(self.sources):
            raise ValueError("Source URLs must be unique within a case.")

        claim_by_id = {claim.claim_id: claim for claim in self.expected_claims}
        if len(claim_by_id) != len(self.expected_claims):
            raise ValueError("Claim IDs must be unique within a case.")

        for claim in self.expected_claims:
            source_urls = set(claim.expected_supporting_source_urls)
            source_urls.update(claim.expected_contradicting_source_urls)
            source_urls.update(item.source_url for item in claim.evidence)
            unknown_urls = source_urls - source_by_url.keys()
            if unknown_urls:
                raise ValueError(
                    f"Claim {claim.claim_id!r} references source URLs absent "
                    f"from this case: {sorted(unknown_urls)}"
                )
            for item in claim.evidence:
                source = source_by_url[item.source_url]
                if item.excerpt not in source.evidence_excerpts:
                    raise ValueError(
                        f"Claim {claim.claim_id!r} evidence excerpt is not present "
                        f"in source {item.source_id!r}."
                    )

        for claim in self.expected_claims:
            relations = {item.relation for item in claim.evidence}
            has_conflict = {"supports", "contradicts"}.issubset(relations)
            if has_conflict and not (
                self.adjudication_policy and self.adjudication_policy.strip()
            ):
                raise ValueError(
                    "Cases with conflicting evidence require an adjudication policy."
                )

        evidence_relations: dict[tuple[str, str, str], EvidenceRelation] = {}
        for claim in self.expected_claims:
            for item in claim.evidence:
                key = (claim.claim_id, item.source_url, item.excerpt)
                if key in evidence_relations:
                    raise ValueError(
                        "Claim evidence annotations must be unique by claim, "
                        "source URL, and excerpt."
                    )
                evidence_relations[key] = item.relation

        seen_associations: set[tuple[str, str, str]] = set()
        for association in self.citation_associations:
            claim = claim_by_id.get(association.claim_id)
            if claim is None:
                raise ValueError(
                    f"Citation association references unknown claim "
                    f"{association.claim_id!r}."
                )
            source = source_by_url.get(association.source_url)
            if source is None:
                raise ValueError(
                    f"Citation association references source URL not present "
                    f"in this case: {association.source_url!r}."
                )
            if association.cited_excerpt not in source.evidence_excerpts:
                raise ValueError(
                    f"Citation excerpt is not present in source {source.source_id!r}."
                )
            key = (
                association.claim_id,
                association.source_url,
                association.cited_excerpt,
            )
            if evidence_relations.get(key) != association.expected_relation:
                raise ValueError(
                    "Citation association relation must match the claim's "
                    "annotated evidence."
                )
            if key in seen_associations:
                raise ValueError("Citation associations must be unique.")
            seen_associations.add(key)

        seen_exclusions: set[tuple[str, str, str]] = set()
        for exclusion in self.citation_exclusions:
            key = (exclusion.claim_id, exclusion.source_url, exclusion.excerpt)
            if key not in evidence_relations:
                raise ValueError(
                    "Citation exclusions must reference existing claim evidence."
                )
            if key in seen_exclusions:
                raise ValueError("Citation exclusions must be unique.")
            seen_exclusions.add(key)

        overlap = seen_associations & seen_exclusions
        if overlap:
            raise ValueError(
                "Evidence cannot have both a citation annotation and an exclusion."
            )
        unaccounted_evidence = evidence_relations.keys() - (
            seen_associations | seen_exclusions
        )
        if unaccounted_evidence:
            raise ValueError(
                "Every claim evidence excerpt requires a citation association or "
                "an explicit citation exclusion."
            )
        return self


class EvaluationBenchmark(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[2]
    cases: list[BenchmarkCase] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_unique_case_ids(self) -> "EvaluationBenchmark":
        case_ids = [case.case_id for case in self.cases]
        if len(case_ids) != len(set(case_ids)):
            raise ValueError("Benchmark case IDs must be unique.")
        return self


def validate_benchmark_data(data: object) -> EvaluationBenchmark:
    """Validate benchmark data without substituting defaults for missing labels."""
    return EvaluationBenchmark.model_validate(data)


def load_benchmark(path: str | Path) -> EvaluationBenchmark:
    """Load and validate a JSON benchmark file."""
    return validate_benchmark_data(json.loads(Path(path).read_text(encoding="utf-8")))
