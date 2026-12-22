from agents.analysis_agent import analyze
from agents.report_agent import generate_report
from agents.supervisor import supervise
from agents.verification_agent import verify
from tools.search import Source


def test_supervisor_deterministic_fallback():
    queries, rationale = supervise("climate policy")
    assert queries
    assert "GROQ_API_KEY" in rationale


def test_analysis_and_verification_never_fabricate_support():
    source = Source(
        url="https://example.org/report",
        title="Example report",
        snippet="An evidence excerpt.",
        provider="duckduckgo",
    )
    analysis = analyze("evidence", [source])
    verification = verify("evidence", analysis, [source])
    assert analysis.key_findings
    assert all(
        claim.status
        in {
            "verified",
            "unsupported",
            "contradicted",
            "insufficient_evidence",
        }
        for claim in verification.claims
    )
    assert all(
        set(claim.source_urls).issubset({source.url}) for claim in verification.claims
    )


def test_report_references_only_retrieved_sources():
    source = Source(
        url="https://example.edu/study",
        title="Study",
        snippet="A result.",
        provider="duckduckgo",
    )
    analysis = analyze("study", [source])
    verification = verify("study", analysis, [source])
    report = generate_report("study", [source], analysis, verification)
    assert report.references == ["https://example.edu/study"]
