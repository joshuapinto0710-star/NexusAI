from agents.report_agent import validate_report_citations
from graph.state import Claim, ReportOutput, VerificationOutput
from tools.search import Source


def source():
    return Source(
        url="https://example.org/report",
        title="Example Report",
        snippet="Battery storage increases grid reliability.",
        provider="duckduckgo",
    )


def test_valid_retrieved_source_url_is_preserved():
    report = ReportOutput(
        title="Test",
        executive_summary="",
        markdown="Evidence [report](https://example.org/report)",
        references=[source().url],
    )
    verification = VerificationOutput(
        claims=[
            Claim(
                claim="Battery storage increases grid reliability.",
                status="verified",
                source_urls=[source().url],
                evidence_excerpt="Battery storage increases grid reliability.",
                source_title="Example Report",
            )
        ]
    )
    result = validate_report_citations(report, [source()], verification)
    assert result.references == [source().url]
    assert "https://example.org/report" in result.markdown


def test_fabricated_url_is_removed():
    report = ReportOutput(
        title="Test",
        executive_summary="",
        markdown="Evidence [fake](https://example.org/fabricated)",
        references=["https://example.org/fabricated"],
    )
    result = validate_report_citations(
        report,
        [source()],
        VerificationOutput(),
    )
    assert result.references == []
    assert "https://example.org/fabricated" not in result.markdown
    assert "[fake]" not in result.markdown


def test_unknown_inline_markdown_citation_is_removed():
    report = ReportOutput(
        title="Test",
        executive_summary="",
        markdown="A claim [source](https://unknown.example/source)",
        references=[],
    )
    result = validate_report_citations(
        report,
        [source()],
        VerificationOutput(),
    )
    assert "](" not in result.markdown
    assert "source" in result.markdown


def test_unsupported_claim_cited_as_verified_is_sanitized():
    report = ReportOutput(
        title="Test",
        executive_summary="",
        markdown="Unsupported claim: Battery storage cures all diseases. [source](https://example.org/report)",
        references=[source().url],
    )
    verification = VerificationOutput(
        claims=[
            Claim(
                claim="Battery storage cures all diseases.",
                status="unsupported",
                source_urls=[],
                evidence_excerpt="",
                source_title="",
            )
        ]
    )
    result = validate_report_citations(report, [source()], verification)
    assert "https://example.org/report" not in result.markdown


def test_report_with_no_references_is_valid():
    report = ReportOutput(
        title="Test",
        executive_summary="",
        markdown="No sources were available.",
        references=[],
    )
    result = validate_report_citations(
        report,
        [],
        VerificationOutput(),
    )
    assert result.references == []
