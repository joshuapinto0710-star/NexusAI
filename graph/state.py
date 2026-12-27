import operator
from hashlib import sha256
from typing import Annotated, Literal, TypedDict

from pydantic import BaseModel, Field

from src.provider_telemetry import ProviderTelemetry
from tools.search import Source


class Finding(BaseModel):
    summary: str
    evidence: list[str] = Field(default_factory=list)
    finding_id: str = ""


def stable_finding_id(index: int, summary: str, evidence: list[str]) -> str:
    """Return a deterministic opaque ID for a finding and its source association."""
    material = "\n".join((str(index), " ".join(summary.split()), *sorted(evidence)))
    return "finding_" + sha256(material.encode("utf-8")).hexdigest()[:20]


class Claim(BaseModel):
    claim: str
    status: Literal[
        "verified",
        "contradicted",
        "unsupported",
        "insufficient_evidence",
    ]
    source_urls: list[str] = Field(default_factory=list)
    evidence_excerpt: str = ""
    source_title: str = ""
    rationale: str = ""
    finding_id: str = ""
    eligible_source_urls: list[str] = Field(default_factory=list)

    attribution_method: Literal[
        "model_url", "exact_excerpt_recovery", "finding_association", "none"
    ] = "none"

    attribution_outcome: Literal[
        "accepted", "rejected", "ambiguous", "missing", "not_adjudicated"
    ] = "missing"

    evidence_validation: Literal[
        "accepted", "rejected", "missing", "not_adjudicated"
    ] = "missing"

    # Distinguishes a genuinely adjudicated claim from one retained
    # for reporting but never actually assessed by the verification model.
    adjudication_status: Literal["completed", "not_adjudicated"] = "completed"


class AnalysisOutput(BaseModel):
    executive_summary: str
    key_findings: list[Finding] = Field(default_factory=list)
    similarities: list[str] = Field(default_factory=list)
    differences: list[str] = Field(default_factory=list)
    conflicts: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class FollowUpQueryDiagnostics(BaseModel):
    """Safe counts explaining how verification follow-up suggestions were handled."""

    response_status: Literal[
        "parsed",
        "provider_failure",
        "structured_response_failure",
        "configuration_failure",
        "verification_failure",
        "provider_or_schema_failure",
        "not_configured",
        "not_run",
    ] = "not_run"
    additional_queries_field_present: bool | None = None
    suggestions_received: int = 0
    suggestions_accepted: int = 0
    rejected_blank: int = 0
    rejected_duplicate: int = 0
    rejected_original_query: int = 0
    rejected_irrelevant: int = 0
    rejected_already_executed: int = 0
    rejected_limit: int = 0
    no_unresolved_claims: bool = False
    iteration_limit_prevented_research: bool = False


class VerificationOutput(BaseModel):
    claims: list[Claim] = Field(default_factory=list)
    unsupported_count: int = Field(
        default=0,
        description=(
            "Aggregate unresolved claim count: includes both unsupported and "
            "insufficient_evidence statuses."
        ),
    )
    contradiction_count: int = 0
    needs_additional_research: bool = False
    additional_queries: list[str] = Field(default_factory=list)
    # Optional additive field keeps historical saved runs compatible.
    follow_up_query_diagnostics: FollowUpQueryDiagnostics = Field(
        default_factory=FollowUpQueryDiagnostics
    )
    # Additive fields: historical records without them remain valid.
    execution_status: Literal["completed", "not_adjudicated"] = "completed"
    failure_category: str | None = None


class ReportOutput(BaseModel):
    title: str
    executive_summary: str
    sections: list[dict[str, str]] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    unresolved_questions: list[str] = Field(default_factory=list)
    references: list[str] = Field(default_factory=list)
    markdown: str


class ResearchState(TypedDict, total=False):
    research_id: str
    query: str
    status: str
    search_queries: list[str]
    executed_queries: list[str]
    executed_query_keys: list[str]
    sources: list[Source]
    last_iteration_added_sources: int
    stop_reason: str | None
    analysis: AnalysisOutput | None
    verification: VerificationOutput | None
    report: ReportOutput | None
    research_iteration: int
    max_research_iterations: int
    trace: Annotated[list[dict[str, str]], operator.add]
    error: str | None
    started_at: str
    provider_telemetry: ProviderTelemetry | None
    retrieval_diagnostics: list[dict]
    retrieval_diagnostics_summary: dict[str, int]
