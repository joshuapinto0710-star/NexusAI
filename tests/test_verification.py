import pytest

from agents.verification_agent import validate_evidence, verify
from graph.state import AnalysisOutput, Claim, Finding
from src.config import get_settings
from tools.search import Source


def source():
    return Source(
        url="https://example.org/report",
        title="Example Report",
        snippet="Battery storage increases grid reliability and lowers peak demand.",
        provider="duckduckgo",
    )


def test_url_exists_but_snippet_does_not_support_claim():
    claim = Claim(
        claim="Battery storage cures all diseases.",
        status="verified",
        source_urls=[source().url],
        evidence_excerpt="Battery storage increases grid reliability",
        source_title="Example Report",
        rationale="Model said it is supported.",
    )
    result = validate_evidence(claim, [source()])
    assert result.status == "insufficient_evidence"


def test_url_exists_but_evidence_excerpt_is_absent():
    claim = Claim(
        claim="A claim",
        status="verified",
        source_urls=[source().url],
        evidence_excerpt="",
        source_title="",
    )
    result = validate_evidence(claim, [source()])
    assert result.status == "insufficient_evidence"
    assert result.evidence_excerpt == ""


def test_excerpt_not_in_retrieved_source_text():
    claim = Claim(
        claim="A claim",
        status="verified",
        source_urls=[source().url],
        evidence_excerpt="A quotation that was never retrieved.",
        source_title="Example Report",
    )
    result = validate_evidence(claim, [source()])
    assert result.status == "insufficient_evidence"
    assert result.evidence_excerpt == ""


def test_genuinely_supported_claim():
    claim = Claim(
        claim="Battery storage increases grid reliability.",
        status="verified",
        source_urls=[source().url],
        evidence_excerpt="Battery storage increases grid reliability",
        source_title="Example Report",
        rationale="The excerpt directly supports the claim.",
    )
    result = validate_evidence(claim, [source()])
    assert result.status == "verified"
    assert result.source_title == "Example Report"
    assert result.evidence_excerpt


def test_contradictory_evidence_with_exact_excerpt():
    claim = Claim(
        claim="Battery storage does not improve reliability.",
        status="contradicted",
        source_urls=[source().url],
        evidence_excerpt="Battery storage increases grid reliability",
        source_title="Example Report",
        rationale="The excerpt contradicts the claim.",
    )
    result = validate_evidence(claim, [source()])
    assert result.status == "contradicted"


def test_missing_source_information():
    claim = Claim(
        claim="A claim",
        status="verified",
        source_urls=["https://unknown.example/report"],
        evidence_excerpt="Battery storage increases grid reliability",
        source_title="",
    )
    result = validate_evidence(claim, [source()])
    assert result.status == "insufficient_evidence"
    assert result.source_urls == []


def test_malformed_groq_verification_is_abstained(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    get_settings.cache_clear()

    def malformed(*args, **kwargs):
        raise ValueError("malformed structured output")

    monkeypatch.setattr("agents.verification_agent.invoke_structured", malformed)
    analysis = AnalysisOutput(
        executive_summary="Test",
        key_findings=[
            Finding(
                summary="Battery storage increases grid reliability.",
                evidence=[source().url],
            )
        ],
    )
    result = verify("battery storage", analysis, [source()])
    assert result.claims
    assert all(claim.status == "insufficient_evidence" for claim in result.claims)


@pytest.mark.parametrize(
    ("claim_text", "evidence_excerpt"),
    [
        (
            "Battery storage improves grid reliability.",
            "Battery storage does not improve grid reliability.",
        ),
        (
            "A treatment reduces risk by 50%.",
            "A treatment reduces risk by 5%.",
        ),
        (
            "The technology is commercially available.",
            "The technology is still in experimental development.",
        ),
    ],
)
def test_adversarial_claims_are_never_verified(claim_text, evidence_excerpt):
    retrieved = Source(
        url="https://example.org/adversarial",
        title="Adversarial evidence",
        snippet=evidence_excerpt,
        provider="duckduckgo",
    )
    claim = Claim(
        claim=claim_text,
        status="verified",
        source_urls=[retrieved.url],
        evidence_excerpt=evidence_excerpt,
        source_title=retrieved.title,
    )
    result = validate_evidence(claim, [retrieved])
    assert result.status in {"contradicted", "insufficient_evidence"}
    assert result.status != "verified"


def test_genuinely_supporting_excerpt_is_verified():
    evidence = (
        "Battery storage can improve grid reliability by storing excess "
        "electricity and supplying it when needed."
    )
    retrieved = Source(
        url="https://example.org/storage",
        title="Grid reliability",
        snippet=evidence,
        provider="duckduckgo",
    )
    claim = Claim(
        claim="Battery storage can help improve grid reliability.",
        status="verified",
        source_urls=[retrieved.url],
        evidence_excerpt=("Battery storage can improve grid reliability"),
        source_title=retrieved.title,
    )
    result = validate_evidence(claim, [retrieved])
    assert result.status == "verified"
    assert result.evidence_excerpt


@pytest.mark.parametrize(
    ("claim_text", "evidence_excerpt"),
    [
        (
            "The service is currently available.",
            "The service is not currently available.",
        ),
        (
            "The study was completed in 2024.",
            "The study was completed in 2025.",
        ),
        (
            "The vehicle travels 100 kilometers.",
            "The vehicle travels 100 miles.",
        ),
        (
            "Vaccination causes a 20% risk reduction.",
            "Vaccination is associated with a 20% risk reduction.",
        ),
    ],
)
def test_changed_negation_dates_units_and_causality_abstain(
    claim_text,
    evidence_excerpt,
):
    retrieved = Source(
        url="https://example.org/edge",
        title="Edge case evidence",
        snippet=evidence_excerpt,
        provider="duckduckgo",
    )
    claim = Claim(
        claim=claim_text,
        status="verified",
        source_urls=[retrieved.url],
        evidence_excerpt=evidence_excerpt,
        source_title=retrieved.title,
    )
    result = validate_evidence(claim, [retrieved])
    assert result.status in {"contradicted", "insufficient_evidence"}
    assert result.status != "verified"


def test_unrelated_source_is_abstained():
    retrieved = Source(
        url="https://example.org/weather",
        title="Weather report",
        snippet="Temperatures reached a record high in the northern region.",
        provider="duckduckgo",
    )
    claim = Claim(
        claim="Battery storage improves grid reliability.",
        status="verified",
        source_urls=[retrieved.url],
        evidence_excerpt="Temperatures reached a record high",
        source_title=retrieved.title,
    )
    result = validate_evidence(claim, [retrieved])
    assert result.status == "insufficient_evidence"


def test_empty_source_snippet_is_abstained():
    retrieved = Source(
        url="https://example.org/empty",
        title="Empty evidence",
        snippet="",
        provider="duckduckgo",
    )
    claim = Claim(
        claim="Battery storage improves grid reliability.",
        status="verified",
        source_urls=[retrieved.url],
        evidence_excerpt="Battery storage improves grid reliability",
        source_title=retrieved.title,
    )
    result = validate_evidence(claim, [retrieved])
    assert result.status == "insufficient_evidence"
    assert result.evidence_excerpt == ""


def test_fabricated_excerpt_is_abstained():
    retrieved = Source(
        url="https://example.org/report",
        title="Real report",
        snippet="The system is capable of storing excess energy.",
        provider="duckduckgo",
    )
    claim = Claim(
        claim="The system eliminates all grid outages.",
        status="verified",
        source_urls=[retrieved.url],
        evidence_excerpt="The system eliminates all grid outages.",
        source_title=retrieved.title,
    )
    result = validate_evidence(claim, [retrieved])
    assert result.status == "insufficient_evidence"
    assert result.evidence_excerpt == ""


def test_multiple_sources_with_conflicting_evidence_abstain():
    supporting = Source(
        url="https://example.org/support",
        title="Supporting evidence",
        snippet="Battery storage improves grid reliability.",
        provider="duckduckgo",
    )
    conflicting = Source(
        url="https://example.org/conflict",
        title="Conflicting evidence",
        snippet="Battery storage does not improve grid reliability.",
        provider="duckduckgo",
    )
    claim = Claim(
        claim="Battery storage improves grid reliability.",
        status="verified",
        source_urls=[supporting.url, conflicting.url],
        evidence_excerpt="Battery storage improves grid reliability.",
        source_title=supporting.title,
    )
    result = validate_evidence(claim, [supporting, conflicting])
    assert result.status == "insufficient_evidence"
    assert set(result.source_urls) == {supporting.url, conflicting.url}
