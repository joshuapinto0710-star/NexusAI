from pydantic import BaseModel, ConfigDict, field_validator

from graph.state import AnalysisOutput, Finding, stable_finding_id
from src.config import get_settings
from src.llm import invoke_structured
from tools.retrieval import canonicalize_url
from tools.search import Source, source_evidence_text


class _FindingResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    summary: str
    evidence: list[str]

    @field_validator("summary")
    @classmethod
    def require_summary_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("A finding summary cannot be empty.")
        return value.strip()


class _AnalysisResponse(BaseModel):
    """Required JSON-mode fields, validated before public model conversion."""

    model_config = ConfigDict(extra="forbid", strict=True)

    executive_summary: str
    key_findings: list[_FindingResponse]
    similarities: list[str]
    differences: list[str]
    conflicts: list[str]
    limitations: list[str]

    @field_validator("executive_summary")
    @classmethod
    def require_executive_summary(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("The executive summary cannot be empty.")
        return value.strip()


def analyze(query: str, sources: list[Source]) -> AnalysisOutput:
    evidence_blocks = []
    for index, source in enumerate(sources, start=1):
        page_text = source_evidence_text(source)
        if source.metadata.get("page_content_status") == "fetched" and page_text:
            content_label = "FETCHED PAGE TEXT (eligible for exact evidence quotes)"
            content = page_text
        elif source.metadata.get("page_content_status"):
            content_label = "SEARCH SNIPPET (context only; not eligible as a quote)"
            content = source.snippet
        else:
            content_label = "SUPPLIED SOURCE TEXT"
            content = source.snippet
        evidence_blocks.append(
            f"SOURCE REF: source-{index}\nURL: {source.url}\nTITLE: {source.title}\n"
            f"{content_label}: {content}"
        )
    evidence = "\n\n".join(evidence_blocks)
    settings = get_settings()
    if getattr(settings, "gemini_api_key", None):
        response = invoke_structured(
            "Analyze only the supplied evidence and do not invent facts, citations, "
            "URLs, quotations, or support. Return exactly one valid JSON object, "
            "with no Markdown fences or text outside the JSON. Include every key: "
            "executive_summary (string), key_findings (array of objects with "
            "summary (string) and evidence (array of strings)), similarities "
            "(array of strings), differences (array of strings), conflicts "
            "(array of strings), and limitations (array of strings). Use empty "
            "arrays when a category has no supported content. For each finding, "
            "set evidence only to exact URLs of supplied sources that directly "
            "support it; do not put titles, quotations, or summaries in evidence. "
            "Leave evidence empty when no source directly supports the finding. "
            "State uncertainty and distinguish source-backed findings from inference. "
            "A finding's evidence must contain only exact URLs from the supplied source "
            "records; source references such as source-1 are not URLs. "
            "Keep each finding atomic and independently verifiable: assert one "
            "material fact or relationship per finding. Split compound statements "
            "joined by 'and', 'or', semicolons, or multiple causal steps into "
            "separate findings when each part can be checked independently. Do not "
            "combine separate causes, mechanisms, populations, or effects in one "
            "finding. "
            "Use only the scope and strength directly supported by its cited source; "
            "do not add plausible but uncited consequences.",
            f"Research query: {query}\n\nEvidence:\n{evidence}",
            _AnalysisResponse,
            stage="analysis",
            method="json_mode",
        )
        sources_by_url = {source.url: source for source in sources}
        sources_by_canonical_url = {
            canonicalize_url(source.url): source for source in sources
        }
        findings = [
            Finding(
                summary=finding.summary,
                evidence=list(
                    dict.fromkeys(
                        source.url
                        for candidate in finding.evidence
                        if isinstance(candidate, str)
                        and (
                            (source := sources_by_url.get(candidate))
                            or (
                                source := sources_by_canonical_url.get(
                                    canonicalize_url(candidate)
                                )
                            )
                        )
                    )
                ),
            )
            for finding in response.key_findings
        ]
        findings = [
            finding.model_copy(
                update={
                    "finding_id": stable_finding_id(
                        index, finding.summary, finding.evidence
                    )
                }
            )
            for index, finding in enumerate(findings, start=1)
        ]
        return AnalysisOutput(
            executive_summary=response.executive_summary,
            key_findings=findings,
            similarities=response.similarities,
            differences=response.differences,
            conflicts=response.conflicts,
            limitations=response.limitations,
        )
    findings = []
    for index, source in enumerate(sources[:8], start=1):
        summary = f"{source.title}: {source.snippet}".strip()
        findings.append(
            Finding(
                summary=summary,
                evidence=[source.url],
                finding_id=stable_finding_id(index, summary, [source.url]),
            )
        )
    return AnalysisOutput(
        executive_summary=f"Initial evidence was retrieved for: {query}.",
        key_findings=findings,
        limitations=["No LLM provider is configured; LLM synthesis is unavailable."],
    )
