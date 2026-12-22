from graph.state import AnalysisOutput, Finding
from src.config import get_settings
from src.llm import invoke_structured
from src.provider_telemetry import record_skipped_provider_fallback
from tools.search import Source


def analyze(query: str, sources: list[Source]) -> AnalysisOutput:
    evidence = "\n\n".join(
        f"URL: {source.url}\nTITLE: {source.title}\nSNIPPET: {source.snippet}"
        for source in sources
    )
    settings = get_settings()
    if settings.groq_api_key:
        return invoke_structured(
            "Analyze only the supplied evidence. Do not invent facts or URLs.",
            f"Research query: {query}\n\nEvidence:\n{evidence}",
            AnalysisOutput,
            stage="analysis",
        )
    record_skipped_provider_fallback(
        provider="groq",
        operation="structured_llm_invocation",
        stage="analysis",
        max_attempts=3 * (settings.groq_max_retries + 1),
        reason="credential_unconfigured",
    )
    findings = [
        Finding(
            summary=f"{source.title}: {source.snippet}".strip(), evidence=[source.url]
        )
        for source in sources[:8]
    ]
    return AnalysisOutput(
        executive_summary=f"Initial evidence was retrieved for: {query}.",
        key_findings=findings,
        limitations=["GROQ_API_KEY is not configured; LLM synthesis is unavailable."],
    )
