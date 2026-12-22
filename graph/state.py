import operator
from typing import Annotated, Literal, TypedDict

from pydantic import BaseModel, Field

from src.provider_telemetry import ProviderTelemetry
from tools.search import Source


class Finding(BaseModel):
    summary: str
    evidence: list[str] = Field(default_factory=list)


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


class AnalysisOutput(BaseModel):
    executive_summary: str
    key_findings: list[Finding] = Field(default_factory=list)
    similarities: list[str] = Field(default_factory=list)
    differences: list[str] = Field(default_factory=list)
    conflicts: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class VerificationOutput(BaseModel):
    claims: list[Claim] = Field(default_factory=list)
    unsupported_count: int = 0
    contradiction_count: int = 0
    needs_additional_research: bool = False
    additional_queries: list[str] = Field(default_factory=list)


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
