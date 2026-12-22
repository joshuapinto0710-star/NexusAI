from pydantic import BaseModel, Field

from graph.state import AnalysisOutput, ReportOutput, VerificationOutput
from tools.search import Source


class ResearchRequest(BaseModel):
    query: str = Field(min_length=3, max_length=1000)
    max_iterations: int | None = Field(default=None, ge=1, le=5)


class ResearchResponse(BaseModel):
    research_id: str
    status: str
    query: str
    sources: list[Source] = Field(default_factory=list)
    analysis: AnalysisOutput | None = None
    verification: VerificationOutput | None = None
    report: ReportOutput | None = None
    research_iteration: int = 0
    trace: list[dict[str, str]] = Field(default_factory=list)
    error: str | None = None
