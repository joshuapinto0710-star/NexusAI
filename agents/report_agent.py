import re

from graph.state import ReportOutput
from src.config import get_settings
from src.llm import invoke_structured
from src.provider_telemetry import record_skipped_provider_fallback
from tools.search import Source


def validate_report_citations(
    report: ReportOutput,
    sources: list[Source],
    verification: object,
) -> ReportOutput:
    """Remove citations that cannot be tied to retrieved evidence."""
    retrieved_urls = {source.url for source in sources}
    validated_references = [url for url in report.references if url in retrieved_urls]

    markdown = report.markdown
    markdown_link = re.compile(r"\[([^\]]+)\]\((https?://[^)\s]+)\)")

    def replace_link(match: re.Match[str]) -> str:
        label, url = match.groups()
        return match.group(0) if url in retrieved_urls else label

    markdown = markdown_link.sub(replace_link, markdown)

    claims = getattr(verification, "claims", [])
    lines = markdown.splitlines()
    cleaned_lines = []
    for line in lines:
        should_remove_links = any(
            claim.claim
            and claim.claim in line
            and claim.status in {"unsupported", "insufficient_evidence"}
            for claim in claims
        )
        if should_remove_links:
            line = markdown_link.sub(lambda match: match.group(1), line)
        cleaned_lines.append(line)
    markdown = "\n".join(cleaned_lines)

    return report.model_copy(
        update={
            "references": validated_references,
            "markdown": markdown,
        }
    )


def generate_report(
    query: str,
    sources: list[Source],
    analysis: object,
    verification: object,
) -> ReportOutput:
    settings = get_settings()
    evidence_urls = [source.url for source in sources]
    if settings.groq_api_key:
        report = invoke_structured(
            "Write an evidence-backed research report. Cite only supplied source URLs.",
            f"Query: {query}\nAnalysis: {analysis.model_dump_json()}\n"
            f"Verification: {verification.model_dump_json()}\n"
            f"Source URLs: {' | '.join(evidence_urls)}",
            ReportOutput,
            stage="report",
        )
        return validate_report_citations(report, sources, verification)
    record_skipped_provider_fallback(
        provider="groq",
        operation="structured_llm_invocation",
        stage="report",
        max_attempts=3 * (settings.groq_max_retries + 1),
        reason="credential_unconfigured",
    )
    sections = [
        {
            "title": "Key Findings",
            "content": "\n".join(
                f"- {finding.summary} ({', '.join(finding.evidence)})"
                for finding in getattr(analysis, "key_findings", [])
            ),
        },
        {
            "title": "Verification",
            "content": "\n".join(
                f"- {claim.claim}: **{claim.status}**"
                + (f" — {', '.join(claim.source_urls)}" if claim.source_urls else "")
                for claim in getattr(verification, "claims", [])
            ),
        },
    ]
    markdown = f"# {query}\n\n## Executive Summary\n{getattr(analysis, 'executive_summary', '')}\n\n"
    for section in sections:
        markdown += f"## {section['title']}\n{section['content']}\n\n"
    markdown += "## References\n" + "\n".join(
        f"{index}. [{source.title}]({source.url})"
        for index, source in enumerate(sources, start=1)
    )
    report = ReportOutput(
        title=query,
        executive_summary=getattr(analysis, "executive_summary", ""),
        sections=sections,
        limitations=getattr(analysis, "limitations", []),
        unresolved_questions=[
            "LLM-assisted synthesis is pending GROQ_API_KEY configuration."
        ],
        references=evidence_urls,
        markdown=markdown,
    )
    return validate_report_citations(report, sources, verification)
