from types import SimpleNamespace

import pytest

from agents import verification_agent
from agents.report_agent import generate_report
from agents.verification_agent import _contradiction_between, validate_evidence, verify
from graph.state import AnalysisOutput, Claim, Finding, VerificationOutput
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


def test_historical_verification_payload_defaults_to_completed():
    result = VerificationOutput.model_validate(
        {
            "claims": [],
            "unsupported_count": 0,
            "contradiction_count": 0,
            "needs_additional_research": False,
            "additional_queries": [],
        }
    )
    assert result.execution_status == "completed"
    assert result.failure_category is None
    assert result.follow_up_query_diagnostics.response_status == "not_run"


def test_malformed_gemini_verification_is_not_adjudicated(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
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
    assert result.execution_status == "not_adjudicated"
    assert result.failure_category == "invalid_response"
    assert (
        result.follow_up_query_diagnostics.response_status
        == "structured_response_failure"
    )


def test_provider_failure_keeps_explicit_verification_fallback_rationale(monkeypatch):
    monkeypatch.setattr(
        verification_agent,
        "get_settings",
        lambda: SimpleNamespace(gemini_api_key="fixture-key", gemini_max_retries=0),
    )
    monkeypatch.setattr(
        verification_agent,
        "invoke_structured",
        lambda *args, **kwargs: (_ for _ in ()).throw(ValueError("invalid response")),
    )
    analysis = AnalysisOutput(
        executive_summary="Fixture",
        key_findings=[Finding(summary="A claim", evidence=[])],
    )

    result = verify("fixture query", analysis, [source()])

    assert len(result.claims) == 1
    assert result.claims[0].status == "insufficient_evidence"
    assert "not adjudicated" in result.claims[0].rationale
    assert result.execution_status == "not_adjudicated"
    assert result.needs_additional_research is False


def test_provider_failure_preserves_only_retrieved_analysis_urls(monkeypatch):
    monkeypatch.setattr(
        verification_agent,
        "get_settings",
        lambda: SimpleNamespace(gemini_api_key="fixture-key", gemini_max_retries=0),
    )
    monkeypatch.setattr(
        verification_agent,
        "invoke_structured",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("offline")),
    )
    retrieved = source()
    analysis = AnalysisOutput(
        executive_summary="Fixture",
        key_findings=[
            Finding(
                summary="A claim",
                evidence=[retrieved.url, "https://unknown.example/not-retrieved"],
            )
        ],
    )
    result = verify("fixture query", analysis, [retrieved])
    assert result.claims[0].source_urls == []
    assert result.claims[0].eligible_source_urls == [retrieved.url]
    assert result.claims[0].evidence_excerpt == ""
    assert result.execution_status == "not_adjudicated"
    assert result.claims[0].attribution_outcome == "not_adjudicated"
    assert result.claims[0].evidence_validation == "not_adjudicated"


def test_missing_claim_url_and_excerpt_preserve_eligible_sources_separately(
    monkeypatch,
):
    retrieved = source()
    finding = Finding(
        summary="A finding about source evidence.", evidence=[retrieved.url]
    )
    response = VerificationOutput(
        claims=[
            Claim(
                claim=finding.summary,
                status="insufficient_evidence",
                rationale="No exact evidence was supplied.",
            )
        ]
    )
    monkeypatch.setattr(
        verification_agent,
        "get_settings",
        lambda: SimpleNamespace(gemini_api_key="fixture-key", gemini_max_retries=0),
    )
    monkeypatch.setattr(
        verification_agent, "invoke_structured", lambda *args, **kwargs: response
    )

    claim = verify(
        "fixture",
        AnalysisOutput(executive_summary="Fixture", key_findings=[finding]),
        [retrieved],
    ).claims[0]

    assert claim.finding_id.startswith("finding_")
    assert claim.eligible_source_urls == [retrieved.url]
    assert claim.source_urls == []
    assert claim.attribution_method == "finding_association"
    assert claim.attribution_outcome == "missing"
    assert claim.evidence_validation == "missing"
    assert claim.status == "insufficient_evidence"


def test_unmatched_model_claim_is_saved_without_attribution_or_verification(
    monkeypatch,
):
    retrieved = source()
    finding = Finding(summary="A matched finding.", evidence=[retrieved.url])
    response = VerificationOutput(
        claims=[
            Claim(
                claim=finding.summary,
                status="insufficient_evidence",
                rationale="The supplied evidence is inconclusive.",
            ),
            Claim(
                claim="An extra model claim with no finding.",
                status="verified",
                source_urls=[retrieved.url],
                evidence_excerpt=retrieved.snippet,
            ),
        ]
    )
    monkeypatch.setattr(
        verification_agent,
        "get_settings",
        lambda: SimpleNamespace(gemini_api_key="fixture-key", gemini_max_retries=0),
    )
    monkeypatch.setattr(
        verification_agent, "invoke_structured", lambda *args, **kwargs: response
    )

    result = verify(
        "fixture",
        AnalysisOutput(executive_summary="Fixture", key_findings=[finding]),
        [retrieved],
    )

    unmatched = result.claims[1]
    assert unmatched.claim == "An extra model claim with no finding."
    assert unmatched.status == "insufficient_evidence"
    assert unmatched.source_urls == []
    assert unmatched.evidence_excerpt == ""
    assert unmatched.finding_id == ""
    assert unmatched.attribution_outcome == "rejected"
    assert "not adjudicated" in unmatched.rationale


def test_ten_source_eight_claim_fixture_preserves_grounded_attribution(monkeypatch):
    sources = [
        Source(
            url=f"https://example.org/source-{index}",
            title=f"Fixture source {index}" if index < 9 else "",
            snippet=(
                "Solar panels convert sunlight into electricity for homes and buildings."
                if index == 0
                else "Battery systems can reduce short interruptions in power supply."
                if index == 1
                else "Wind turbines generate electricity from moving air."
                if index == 2
                else f"Independent fixture evidence item {index}."
                if index < 9
                else ""
            ),
            provider="fixture",
            metadata={"fixture": "synthetic"},
        )
        for index in range(10)
    ]
    analysis = AnalysisOutput(
        executive_summary="Synthetic source attribution regression fixture.",
        key_findings=[
            Finding(
                summary="Solar panels convert sunlight into electricity.",
                evidence=[sources[0].url],
            ),
            Finding(
                summary="Battery storage guarantees uninterrupted power.",
                evidence=[sources[1].url],
            ),
            Finding(summary="A claim without attributable evidence."),
            Finding(
                summary="Wind turbines do not generate electricity.",
                evidence=[sources[2].url],
            ),
            *[
                Finding(
                    summary=f"Unresolved fixture claim {index}.",
                    evidence=[sources[index + 2].url],
                )
                for index in range(4, 8)
            ],
        ],
    )
    candidate_claims = [
        Claim(
            claim="Solar panels convert sunlight into electricity.",
            status="verified",
            source_urls=[sources[0].url],
            evidence_excerpt="Solar panels convert sunlight into electricity",
        ),
        Claim(
            claim="Battery storage guarantees uninterrupted power.",
            status="verified",
            source_urls=[sources[1].url],
            evidence_excerpt="Battery systems can reduce short interruptions in power supply.",
        ),
        Claim(
            claim="A claim without attributable evidence.",
            status="verified",
            source_urls=[],
            evidence_excerpt="",
        ),
        Claim(
            claim="Wind turbines do not generate electricity.",
            status="contradicted",
            source_urls=[sources[2].url],
            evidence_excerpt="Wind turbines generate electricity from moving air.",
        ),
        *[
            Claim(
                claim=f"Unresolved fixture claim {index}.",
                status="insufficient_evidence",
                source_urls=[],
                evidence_excerpt="",
            )
            for index in range(4, 8)
        ],
    ]
    captured = {}

    def mocked_invoke(system_prompt, user_prompt, schema, *, stage, **kwargs):
        captured.update(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            schema=schema,
            stage=stage,
        )
        return VerificationOutput(claims=candidate_claims)

    monkeypatch.setattr(
        verification_agent,
        "get_settings",
        lambda: SimpleNamespace(gemini_api_key="fixture-key", gemini_max_retries=0),
    )
    monkeypatch.setattr(verification_agent, "invoke_structured", mocked_invoke)

    result = verify("synthetic fixture query", analysis, sources)

    assert len(sources) == 10 and len(analysis.key_findings) == 8
    assert all(
        source.model_validate(source.model_dump()) == source for source in sources
    )
    assert captured["stage"] == "verification"
    assert all(
        source.url in captured["user_prompt"]
        and source.title in captured["user_prompt"]
        and source.snippet in captured["user_prompt"]
        for source in [*sources[:3], *sources[6:]]
    )
    assert "exact supplied source URL" in captured["system_prompt"]
    assert "ELIGIBLE SOURCE IDS" in captured["user_prompt"]
    assert result.claims[0].status == "verified"
    assert result.claims[0].source_urls == [sources[0].url]
    assert result.claims[0].source_title == sources[0].title
    assert result.claims[1].status == "insufficient_evidence"
    assert result.claims[2].status == "insufficient_evidence"
    assert result.claims[3].status == "contradicted"
    assert all(
        set(claim.source_urls).issubset({source.url for source in sources})
        for claim in result.claims
    )
    assert sources[9].title == "" and sources[9].snippet == ""


def test_prompt_deduplicates_evidence_and_preserves_finding_source_ids(monkeypatch):
    shared_text = "Shared evidence supports the first finding and its details."
    shared = Source(
        url="https://example.org/shared",
        title="Shared source",
        snippet=shared_text,
        provider="fixture",
    )
    other = Source(
        url="https://example.org/other",
        title="Other source",
        snippet="Distinct evidence supports a separate finding.",
        provider="fixture",
    )
    findings = [
        Finding(summary="First finding.", evidence=[shared.url]),
        Finding(summary="Second finding.", evidence=[shared.url, other.url]),
        Finding(summary="Third finding.", evidence=[other.url]),
    ]
    captured = {}

    def mocked_invoke(system_prompt, user_prompt, schema, *, stage, **kwargs):
        captured["prompt"] = user_prompt
        return VerificationOutput(
            claims=[
                Claim(claim=finding.summary, status="insufficient_evidence")
                for finding in findings
            ]
        )

    monkeypatch.setattr(
        verification_agent,
        "get_settings",
        lambda: SimpleNamespace(gemini_api_key="fixture-key", gemini_max_retries=0),
    )
    monkeypatch.setattr(verification_agent, "invoke_structured", mocked_invoke)

    verify(
        "fixture",
        AnalysisOutput(executive_summary="Fixture", key_findings=findings),
        [shared, other],
    )

    prompt = captured["prompt"]
    assert prompt.count(shared_text) == 1
    assert prompt.count(other.snippet) == 1
    assert "SOURCE ID: S1\nURL: https://example.org/shared" in prompt
    assert "SOURCE ID: S2\nURL: https://example.org/other" in prompt
    assert "FINDING 1: First finding.\nELIGIBLE SOURCE IDS: S1" in prompt
    assert "FINDING 2: Second finding.\nELIGIBLE SOURCE IDS: S1, S2" in prompt
    assert "FINDING 3: Third finding.\nELIGIBLE SOURCE IDS: S2" in prompt
    assert "Do not use sources listed for another finding." in prompt


def test_verification_preserves_bounded_distinct_gemini_follow_up_queries(monkeypatch):
    retrieved = source()
    finding = Finding(
        summary="Battery storage can reduce fire risk.", evidence=[retrieved.url]
    )
    suggestions = [
        "Battery storage fire mitigation evidence",
        "Battery storage fire mitigation evidence!!!",
        "Battery storage thermal runaway prevention studies",
        "Battery storage incident rates by chemistry",
        "Battery storage fire code standards",
    ]
    response = VerificationOutput(
        claims=[
            Claim(
                claim=finding.summary,
                status="insufficient_evidence",
                source_urls=[],
                rationale="The source does not address this claim.",
            )
        ],
        additional_queries=suggestions,
    )
    monkeypatch.setattr(
        verification_agent,
        "get_settings",
        lambda: SimpleNamespace(gemini_api_key="fixture-key", gemini_max_retries=0),
    )
    monkeypatch.setattr(
        verification_agent, "invoke_structured", lambda *args, **kwargs: response
    )

    result = verify(
        "Battery storage research",
        AnalysisOutput(
            executive_summary="Battery storage evidence.", key_findings=[finding]
        ),
        [retrieved],
    )

    assert result.needs_additional_research is True
    assert result.additional_queries == suggestions[:1] + suggestions[2:4]
    assert result.follow_up_query_diagnostics.suggestions_received == 5
    assert result.follow_up_query_diagnostics.suggestions_accepted == 3
    assert result.follow_up_query_diagnostics.rejected_duplicate == 1
    assert result.follow_up_query_diagnostics.rejected_limit == 1


@pytest.mark.parametrize(
    ("include_field", "queries", "field_present"),
    [(False, None, False), (True, [], True)],
)
def test_verification_diagnostics_distinguish_omitted_and_empty_queries(
    monkeypatch, include_field, queries, field_present
):
    from agents.verification_agent import _VerificationResponse

    finding = Finding(
        summary="Battery storage can reduce fire risk.", evidence=[source().url]
    )
    payload = {
        "claims": [
            {
                "claim": finding.summary,
                "status": "insufficient_evidence",
                "source_urls": [],
                "evidence_excerpt": "",
                "source_title": "",
                "rationale": "The evidence is insufficient.",
            }
        ]
    }
    if include_field:
        payload["additional_queries"] = queries
    response = _VerificationResponse.model_validate(payload)
    monkeypatch.setattr(
        verification_agent,
        "get_settings",
        lambda: SimpleNamespace(gemini_api_key="fixture-key", gemini_max_retries=0),
    )
    monkeypatch.setattr(
        verification_agent, "invoke_structured", lambda *args, **kwargs: response
    )

    result = verify(
        "Battery storage research",
        AnalysisOutput(
            executive_summary="Battery storage evidence.", key_findings=[finding]
        ),
        [source()],
    )

    diagnostics = result.follow_up_query_diagnostics
    assert diagnostics.response_status == "parsed"
    assert diagnostics.additional_queries_field_present is field_present
    assert diagnostics.suggestions_received == 0
    assert diagnostics.suggestions_accepted == 0


def test_verification_diagnostics_count_each_local_rejection(monkeypatch):
    retrieved = source()
    finding = Finding(
        summary="Battery storage can reduce fire risk.", evidence=[retrieved.url]
    )
    response = VerificationOutput(
        claims=[
            Claim(
                claim=finding.summary,
                status="insufficient_evidence",
                rationale="The source does not address this claim.",
            )
        ],
        additional_queries=[
            "   ",
            "Battery storage research!!!",
            "Battery storage fire mitigation",
            "BATTERY STORAGE FIRE MITIGATION!!!",
            "Battery storage thermal runaway evidence",
            "Battery storage incident rates",
            "Battery storage chemistry effects",
            "Solar panel installation incentives",
        ],
    )
    monkeypatch.setattr(
        verification_agent,
        "get_settings",
        lambda: SimpleNamespace(gemini_api_key="fixture-key", gemini_max_retries=0),
    )
    monkeypatch.setattr(
        verification_agent, "invoke_structured", lambda *args, **kwargs: response
    )

    result = verify(
        "Battery storage research",
        AnalysisOutput(
            executive_summary="Battery storage evidence.", key_findings=[finding]
        ),
        [retrieved],
    )

    diagnostics = result.follow_up_query_diagnostics
    assert diagnostics.suggestions_received == 8
    assert diagnostics.suggestions_accepted == 3
    assert diagnostics.rejected_blank == 1
    assert diagnostics.rejected_original_query == 1
    assert diagnostics.rejected_duplicate == 1
    assert diagnostics.rejected_limit == 1
    assert diagnostics.rejected_irrelevant == 1


_SAVED_RUN_OCEAN_ACIDIFICATION_PAIRS = [
    (
        (
            "Ocean acidification is mainly caused by human activities such as burning "
            "fossil fuels and deforestation, which increase atmospheric carbon dioxide "
            "that dissolves into the ocean."
        ),
        (
            "Ocean acidification is the change in seawater chemistry due to the absorption "
            "of increasing carbon dioxide (CO 2 ) in the air from fossil fuels and "
            "deforestation."
        ),
        "https://www.aims.gov.au/research-topics/environmental-issues/ocean-acidification",
        "Ocean acidification - AIMS",
        "insufficient_evidence",
    ),
    (
        (
            "When carbon dioxide dissolves in seawater, it combines with water to form "
            "carbonic acid, which breaks apart into hydrogen ions and other ions, "
            "increasing acidity and decreasing pH."
        ),
        (
            "When CO 2 dissolves in seawater, it combines with water to form carbonic "
            "acid. This acid then breaks apart into H+ and another ion called bicarbonate. "
            "As more CO 2 is added to the ocean, there is a greater abundance of H+, and "
            "the water becomes more acidic."
        ),
        "https://climate.mit.edu/explainers/ocean-acidification",
        "Ocean Acidification - MIT Climate Portal",
        "verified",
    ),
    (
        (
            "Increased acidity and excess hydrogen ions reduce the availability of "
            "carbonate ions, which are essential building blocks for marine organisms "
            "to form calcium carbonate shells and skeletons."
        ),
        (
            "When CO 2 is absorbed by seawater, a series of chemical reactions occur "
            "resulting in the increased concentration of hydrogen ions. This increase "
            "causes the seawater to become more acidic and causes carbonate ions to be "
            "relatively less abundant. Carbonate ions are an important building block of "
            "structures such as sea shells and coral skeletons."
        ),
        "https://oceanservice.noaa.gov/facts/acidification.html",
        "What is Ocean Acidification?",
        "verified",
    ),
    (
        (
            "Ocean acidification harms calcifying organisms such as corals, oysters, "
            "clams, and sea urchins by slowing the growth of their calcium carbonate "
            "structures or dissolving them, and can also impact the behavior of "
            "non-calcifying organisms like fish."
        ),
        (
            "Decreases in carbonate ions can make building and maintaining shells and "
            "other calcium carbonate structures difficult for calcifying organisms such "
            "as oysters, clams, sea urchins, shallow water corals, deep sea corals, and "
            "calcareous plankton. These changes in ocean chemistry can affect the "
            "behavior of non-calcifying organisms as well. Certain fish's ability to "
            "detect predators is decreased in more acidic waters."
        ),
        "https://oceanservice.noaa.gov/facts/acidification.html",
        "What is Ocean Acidification?",
        "insufficient_evidence",
    ),
]


def test_saved_latest_run_ocean_acidification_claims_keep_safe_outcomes(monkeypatch):
    sources_by_url = {}
    for _, excerpt, url, title, _ in _SAVED_RUN_OCEAN_ACIDIFICATION_PAIRS:
        source_record = sources_by_url.get(url)
        if source_record is None:
            sources_by_url[url] = Source(
                url=url,
                title=title,
                snippet=excerpt,
                provider="fixture",
                metadata={"page_text": excerpt, "page_content_status": "fetched"},
            )
        else:
            combined_text = f"{source_record.metadata['page_text']} {excerpt}"
            source_record.metadata["page_text"] = combined_text
            source_record.snippet = combined_text
    findings = [
        Finding(summary=claim, evidence=[url])
        for claim, _, url, _, _ in _SAVED_RUN_OCEAN_ACIDIFICATION_PAIRS
    ]
    response = VerificationOutput(
        claims=[
            Claim(
                claim=claim,
                status="verified",
                source_urls=[url],
                evidence_excerpt=excerpt,
                source_title=title,
                rationale="The exact source excerpt supports the claim.",
            )
            for claim, excerpt, url, title, _ in _SAVED_RUN_OCEAN_ACIDIFICATION_PAIRS
        ],
        additional_queries=[
            "ocean acidification primary cause evidence",
            "carbonate ion availability shell formation ocean acidification",
        ],
    )
    monkeypatch.setattr(
        verification_agent,
        "get_settings",
        lambda: SimpleNamespace(gemini_api_key="fixture-key", gemini_max_retries=0),
    )
    monkeypatch.setattr(
        verification_agent, "invoke_structured", lambda *args, **kwargs: response
    )

    result = verify(
        "Ocean acidification effects",
        AnalysisOutput(
            executive_summary="Ocean acidification evidence.", key_findings=findings
        ),
        list(sources_by_url.values()),
    )

    assert [claim.status for claim in result.claims] == [
        expected for _, _, _, _, expected in _SAVED_RUN_OCEAN_ACIDIFICATION_PAIRS
    ]
    carbonate_claim = result.claims[2]
    assert carbonate_claim.source_urls == [
        "https://oceanservice.noaa.gov/facts/acidification.html"
    ]
    assert (
        carbonate_claim.evidence_excerpt == _SAVED_RUN_OCEAN_ACIDIFICATION_PAIRS[2][1]
    )
    assert carbonate_claim.evidence_validation == "accepted"
    assert result.additional_queries == response.additional_queries


def test_latest_saved_carbonate_chemistry_claim_verifies_exact_excerpt():
    claim_text = (
        "Dissolving CO2 in seawater triggers chemical reactions that reduce pH, "
        "increase acidity, and lower the relative abundance of carbonate ions."
    )
    excerpt = (
        "When CO 2 is absorbed by seawater, a series of chemical reactions occur "
        "resulting in the increased concentration of hydrogen ions. This increase "
        "causes the seawater to become more acidic and causes carbonate ions to be "
        "relatively less abundant."
    )
    retrieved = Source(
        url="https://oceanservice.noaa.gov/facts/acidification.html",
        title="What is Ocean Acidification?",
        snippet=excerpt,
        provider="fixture",
        metadata={"page_text": excerpt, "page_content_status": "fetched"},
    )

    result = validate_evidence(
        Claim(
            claim=claim_text,
            status="verified",
            source_urls=[retrieved.url],
            evidence_excerpt=excerpt,
            source_title=retrieved.title,
        ),
        [retrieved],
    )

    assert result.status == "verified"
    assert result.evidence_excerpt == excerpt
    assert result.source_urls == [retrieved.url]


def test_verification_keeps_one_claim_per_finding_and_restricts_sources(monkeypatch):
    retrieved = source()
    unrelated = Source(
        url="https://example.org/unrelated",
        title="Unrelated source",
        snippet="Battery storage increases grid reliability.",
        provider="fixture",
    )
    analysis = AnalysisOutput(
        executive_summary="Fixture summary.",
        key_findings=[
            Finding(summary="Finding one.", evidence=[retrieved.url]),
            Finding(summary="Finding two.", evidence=[retrieved.url]),
        ],
    )
    response = VerificationOutput(
        claims=[
            Claim(
                claim="Finding one.",
                status="verified",
                source_urls=[unrelated.url],
                evidence_excerpt=unrelated.snippet,
            ),
            Claim(claim="Invented extra claim.", status="verified"),
        ]
    )
    monkeypatch.setattr(
        verification_agent,
        "get_settings",
        lambda: SimpleNamespace(gemini_api_key="fixture-key", gemini_max_retries=0),
    )
    monkeypatch.setattr(
        verification_agent, "invoke_structured", lambda *args, **kwargs: response
    )

    result = verify("fixture", analysis, [retrieved, unrelated])

    assert [claim.claim for claim in result.claims] == [
        "Finding one.",
        "Finding two.",
        "Invented extra claim.",
    ]
    assert result.claims[0].status == "insufficient_evidence"
    assert result.claims[0].source_urls == []
    assert result.claims[1].status == "insufficient_evidence"
    assert result.claims[1].source_urls == []
    assert result.claims[1].eligible_source_urls == [retrieved.url]
    assert result.claims[2].status == "insufficient_evidence"
    assert result.claims[2].source_urls == []
    assert result.claims[2].finding_id == ""


def test_missing_model_url_is_recovered_only_from_unique_exact_associated_excerpt(
    monkeypatch, caplog
):
    import logging

    evidence = "Supervised learning trains on labeled examples to predict outcomes."
    retrieved = Source(
        url="https://example.org/supervised",
        title="Supervised learning overview",
        snippet=evidence,
        provider="fixture",
    )
    finding = Finding(summary=evidence, evidence=[retrieved.url])
    response = VerificationOutput(
        claims=[
            Claim(
                claim=finding.summary,
                status="verified",
                evidence_excerpt=evidence,
                rationale="The exact excerpt supports the claim.",
            )
        ]
    )
    monkeypatch.setattr(
        verification_agent,
        "get_settings",
        lambda: SimpleNamespace(gemini_api_key="fixture-key", gemini_max_retries=0),
    )
    monkeypatch.setattr(
        verification_agent, "invoke_structured", lambda *args, **kwargs: response
    )
    caplog.set_level(logging.WARNING, logger=verification_agent.__name__)

    result = verify(
        "supervised learning",
        AnalysisOutput(executive_summary="Fixture", key_findings=[finding]),
        [retrieved],
    )

    claim = result.claims[0]
    assert claim.status == "verified"
    assert claim.source_urls == [retrieved.url]
    assert claim.source_title == retrieved.title
    assert claim.evidence_excerpt == evidence
    serialized = result.model_dump(mode="json")["claims"][0]
    assert serialized["source_urls"] == [retrieved.url]
    assert serialized["evidence_excerpt"] == evidence
    assert serialized["finding_id"] == claim.finding_id
    assert serialized["eligible_source_urls"] == [retrieved.url]
    assert serialized["attribution_method"] == "exact_excerpt_recovery"
    assert serialized["attribution_outcome"] == "accepted"
    assert serialized["evidence_validation"] == "accepted"
    assert "claims_with_association_inferred_from_unique_exact_excerpt=1" in caplog.text
    assert "claims_accepted_with_valid_source_attribution=1" in caplog.text


@pytest.mark.parametrize("include_excerpt", [False, True])
def test_missing_url_is_not_recovered_without_unique_source_match(
    monkeypatch, include_excerpt
):
    evidence = "Supervised learning uses labeled examples to predict outcomes."
    first = Source(
        url="https://example.org/first",
        title="First source",
        snippet=evidence,
        provider="fixture",
    )
    sources = [first]
    evidence_excerpt = evidence if include_excerpt else ""
    if include_excerpt:
        second = Source(
            url="https://example.org/second",
            title="Second source",
            snippet=evidence,
            provider="fixture",
        )
        sources.append(second)
    finding = Finding(summary=evidence, evidence=[source.url for source in sources])
    response = VerificationOutput(
        claims=[
            Claim(
                claim=finding.summary,
                status="verified",
                evidence_excerpt=evidence_excerpt,
            )
        ]
    )
    monkeypatch.setattr(
        verification_agent,
        "get_settings",
        lambda: SimpleNamespace(gemini_api_key="fixture-key", gemini_max_retries=0),
    )
    monkeypatch.setattr(
        verification_agent, "invoke_structured", lambda *args, **kwargs: response
    )

    result = verify(
        "supervised learning",
        AnalysisOutput(executive_summary="Fixture", key_findings=[finding]),
        sources,
    )

    claim = result.claims[0]
    assert claim.status == "insufficient_evidence"
    assert claim.source_urls == []
    assert claim.source_title == ""
    assert claim.evidence_excerpt == ""


def test_exact_but_semantically_unaligned_excerpt_does_not_recover_url(monkeypatch):
    claim_text = "The moon is made of cheese."
    evidence = "The moon has craters and is made of rock."
    retrieved = Source(
        url="https://example.org/moon",
        title="Moon geology",
        snippet=evidence,
        provider="fixture",
    )
    finding = Finding(summary=claim_text, evidence=[retrieved.url])
    response = VerificationOutput(
        claims=[
            Claim(
                claim=claim_text,
                status="verified",
                evidence_excerpt=evidence,
            )
        ]
    )
    monkeypatch.setattr(
        verification_agent,
        "get_settings",
        lambda: SimpleNamespace(gemini_api_key="fixture-key", gemini_max_retries=0),
    )
    monkeypatch.setattr(
        verification_agent, "invoke_structured", lambda *args, **kwargs: response
    )

    result = verify(
        "moon geology",
        AnalysisOutput(executive_summary="Fixture", key_findings=[finding]),
        [retrieved],
    )

    assert result.claims[0].status == "insufficient_evidence"
    assert result.claims[0].source_urls == []
    assert result.claims[0].evidence_excerpt == ""


def test_unsupported_count_is_documented_as_aggregate_unresolved_count():
    description = VerificationOutput.model_json_schema()["properties"][
        "unsupported_count"
    ]["description"]
    assert "both unsupported and insufficient_evidence" in description


def test_unicode_dash_variants_do_not_cause_evidence_alignment_false_negative():
    retrieved = Source(
        url="https://example.org/keyword-search",
        title="Keyword search",
        snippet=(
            "Traditional keyword search relies on full-text indexing and keyword "
            "matching, often missing intent in unstructured data."
        ),
        provider="fixture",
    )
    claim = Claim(
        claim=(
            "Traditional keyword search relies on full\u2011text indexing and keyword "
            "matching, often missing intent in unstructured data."
        ),
        status="verified",
        source_urls=[retrieved.url],
        evidence_excerpt=retrieved.snippet,
    )

    result = validate_evidence(claim, [retrieved])

    assert result.status == "verified"
    assert result.source_title == retrieved.title
    assert result.evidence_excerpt == retrieved.snippet


def test_negation_variants_do_not_turn_supporting_evidence_into_contradiction():
    assert (
        _contradiction_between(
            "BM25 applies term-frequency saturation so repeated query terms do not dominate the score.",
            "with diminishing returns so that a single repeated keyword can't dominate the score",
        )
        != "contradiction"
    )
    assert (
        _contradiction_between(
            "BM25 and dense retrieval are complementary; each excels where the other fails.",
            "These approaches fail in complementary ways, making hybrid systems increasingly common.",
        )
        != "contradiction"
    )


def test_model_contradiction_without_conflicting_exact_excerpt_is_abstained():
    retrieved = Source(
        url="https://example.org/support",
        title="Supporting source",
        snippet="Battery storage improves grid reliability.",
        provider="fixture",
    )
    claim = Claim(
        claim="Battery storage improves grid reliability.",
        status="contradicted",
        source_urls=[retrieved.url],
        evidence_excerpt=retrieved.snippet,
        source_title=retrieved.title,
    )

    result = validate_evidence(claim, [retrieved])

    assert result.status == "insufficient_evidence"
    assert result.evidence_excerpt == ""
    assert "clear contradiction" in result.rationale


@pytest.mark.parametrize(
    ("claim_text", "evidence", "expected_status"),
    [
        (
            "Battery storage improves grid reliability.",
            "Battery storage improves grid reliability.",
            "verified",
        ),
        (
            "Battery storage improves grid reliability.",
            "Battery storage does not improve grid reliability.",
            "contradicted",
        ),
        (
            "Battery storage does not improve grid reliability.",
            "Battery storage does not improve grid reliability.",
            "verified",
        ),
        (
            "Battery storage does not improve grid reliability.",
            "Battery storage improves grid reliability.",
            "contradicted",
        ),
        (
            "Battery storage cannot improve grid reliability.",
            "Battery storage can't improve grid reliability.",
            "verified",
        ),
        (
            "Risk reduction was 20%.",
            "Risk reduction was 5%.",
            "contradicted",
        ),
        (
            "The rate was at least 10%.",
            "The rate was at least 8%.",
            "insufficient_evidence",
        ),
        (
            "The treatment reduced symptoms by 5%.",
            "The treatment reduced symptoms by 5%. A separate study improved scores by 20%.",
            "verified",
        ),
        (
            "The study completed in 2024.",
            "The study completed in 2025.",
            "contradicted",
        ),
        (
            "All participants improved after treatment.",
            "Some participants improved after treatment.",
            "insufficient_evidence",
        ),
        (
            "Children improved after treatment.",
            "Adults improved after treatment.",
            "insufficient_evidence",
        ),
        (
            "Battery storage cures diseases.",
            "Battery storage improves grid reliability.",
            "insufficient_evidence",
        ),
        (
            "Battery storage improves grid reliability and reduces electricity costs.",
            "Battery storage improves grid reliability.",
            "insufficient_evidence",
        ),
        (
            "Battery storage eliminates grid outages.",
            "Battery storage may help reduce some grid outages.",
            "insufficient_evidence",
        ),
        (
            "The service is currently available.",
            "The service was previously available.",
            "insufficient_evidence",
        ),
        (
            "The solar battery is commercially available.",
            "A different experimental therapy is not available.",
            "insufficient_evidence",
        ),
    ],
    ids=[
        "positive-support",
        "positive-opposition",
        "negative-support",
        "negative-opposition",
        "equivalent-negation-forms",
        "numeric-conflict",
        "inequality-is-not-contradiction",
        "unrelated-number-does-not-conflict",
        "temporal-conflict",
        "scope-mismatch",
        "population-mismatch",
        "similar-vocabulary-unrelated-meaning",
        "partial-multiclause-evidence",
        "modal-ambiguous-evidence",
        "temporal-qualification-mismatch",
        "unrelated-commercial-vocabulary",
    ],
)
def test_classification_audit_cases(claim_text, evidence, expected_status):
    retrieved = Source(
        url="https://example.org/classification-audit",
        title="Classification audit source",
        snippet=evidence,
        provider="fixture",
    )
    claim = Claim(
        claim=claim_text,
        status="verified",
        source_urls=[retrieved.url],
        evidence_excerpt=evidence,
    )

    result = validate_evidence(claim, [retrieved])

    assert result.status == expected_status
    if result.status in {"verified", "contradicted"}:
        assert result.source_urls == [retrieved.url]
        assert result.source_title == retrieved.title
        assert result.evidence_excerpt == evidence


def test_attribution_diagnostics_classify_sources_and_excerpt_outcomes_safely(
    monkeypatch, caplog
):
    import logging

    bm25 = Source(
        url="https://example.org/bm25",
        title="BM25 source title",
        snippet=(
            "BM25 ranks documents based on term frequency and inverse document frequency."
        ),
        provider="fixture",
    )
    dense = Source(
        url="https://example.org/dense",
        title="Dense source title",
        snippet=(
            "Dense retrieval compares query and document vectors using semantic similarity."
        ),
        provider="fixture",
    )
    findings = [
        Finding(summary="Missing URL finding.", evidence=[bm25.url]),
        Finding(
            summary=(
                "BM25 ranks documents based on term frequency and inverse document frequency."
            ),
            evidence=[bm25.url],
        ),
        Finding(summary="Different finding association.", evidence=[dense.url]),
        Finding(summary="Unknown URL finding.", evidence=[bm25.url]),
        Finding(
            summary=(
                "Dense retrieval compares query and document vectors using semantic similarity."
            ),
            evidence=[dense.url],
        ),
        Finding(summary="Missing excerpt finding.", evidence=[bm25.url]),
        Finding(summary="Mismatched excerpt finding.", evidence=[bm25.url]),
        Finding(summary="Semantic mismatch finding.", evidence=[bm25.url]),
    ]
    analysis = AnalysisOutput(
        executive_summary="PRIVATE_PROMPT_SENTINEL",
        key_findings=findings,
    )
    model_claims = [
        Claim(claim=findings[0].summary, status="insufficient_evidence"),
        Claim(
            claim=findings[1].summary,
            status="verified",
            source_urls=[bm25.url],
            evidence_excerpt=bm25.snippet,
            source_title=bm25.title,
        ),
        Claim(
            claim=findings[2].summary,
            status="verified",
            source_urls=[bm25.url],
            evidence_excerpt=bm25.snippet,
            source_title=bm25.title,
        ),
        Claim(
            claim=findings[3].summary,
            status="verified",
            source_urls=["https://unknown.example/private"],
            evidence_excerpt="PRIVATE_EXCERPT_SENTINEL",
        ),
        Claim(
            claim=findings[4].summary,
            status="verified",
            source_urls=["HTTPS://EXAMPLE.ORG/dense/?utm_source=fixture#fragment"],
            evidence_excerpt=dense.snippet,
            source_title="Incorrect model title",
        ),
        Claim(
            claim=findings[5].summary,
            status="verified",
            source_urls=[bm25.url],
            evidence_excerpt="",
        ),
        Claim(
            claim=findings[6].summary,
            status="verified",
            source_urls=[bm25.url],
            evidence_excerpt="PRIVATE_EXCERPT_SENTINEL",
        ),
        Claim(
            claim=findings[7].summary,
            status="verified",
            source_urls=[bm25.url],
            evidence_excerpt=bm25.snippet,
        ),
    ]
    monkeypatch.setattr(
        verification_agent,
        "get_settings",
        lambda: SimpleNamespace(
            gemini_api_key="PRIVATE_CREDENTIAL_SENTINEL", gemini_max_retries=0
        ),
    )
    monkeypatch.setattr(
        verification_agent,
        "invoke_structured",
        lambda *args, **kwargs: VerificationOutput(claims=model_claims),
    )
    caplog.set_level(logging.WARNING, logger=verification_agent.__name__)

    result = verify("PRIVATE_PROMPT_SENTINEL", analysis, [bm25, dense])

    assert result.claims[1].status == "verified"
    assert result.claims[1].source_title == bm25.title
    assert result.claims[1].evidence_excerpt == bm25.snippet
    assert result.claims[2].status == "insufficient_evidence"
    assert result.claims[2].source_urls == []
    assert result.claims[4].status == "verified"
    assert result.claims[4].source_urls == [dense.url]
    assert result.claims[4].source_title == dense.title
    assert result.claims[5].status == "insufficient_evidence"
    assert result.claims[6].status == "insufficient_evidence"
    assert result.claims[7].status == "insufficient_evidence"

    diagnostic = next(
        record.getMessage()
        for record in caplog.records
        if "verification_attribution_counts" in record.getMessage()
    )
    assert "model_claims_received=8" in diagnostic
    assert "claims_with_nonempty_source_url=7" in diagnostic
    assert "claims_with_exact_catalog_url=5" in diagnostic
    assert "claims_with_catalog_url=6" in diagnostic
    assert "claims_with_associated_url=5" in diagnostic
    assert "urls_rejected_by_finding_association=1" in diagnostic
    assert "claims_missing_or_invalid_url=2" in diagnostic
    assert "claims_with_nonempty_excerpt=6" in diagnostic
    assert "claims_missing_excerpt=2" in diagnostic
    assert "claims_rejected_by_exact_excerpt_validation=1" in diagnostic
    assert "claims_rejected_by_semantic_alignment=1" in diagnostic
    assert "claims_accepted_with_valid_source_attribution=2" in diagnostic
    for secret in (
        "PRIVATE_PROMPT_SENTINEL",
        "PRIVATE_EXCERPT_SENTINEL",
        "PRIVATE_CREDENTIAL_SENTINEL",
        bm25.snippet,
        "BM25 ranks documents based on term frequency",
    ):
        assert secret not in caplog.text


def test_attribution_diagnostic_failure_does_not_change_verification(monkeypatch):
    retrieved = source()
    finding = Finding(
        summary="Battery storage increases grid reliability.",
        evidence=[retrieved.url],
    )
    monkeypatch.setattr(
        verification_agent,
        "get_settings",
        lambda: SimpleNamespace(gemini_api_key="fixture-key", gemini_max_retries=0),
    )
    monkeypatch.setattr(
        verification_agent,
        "invoke_structured",
        lambda *args, **kwargs: VerificationOutput(
            claims=[
                Claim(
                    claim=finding.summary,
                    status="verified",
                    source_urls=[retrieved.url],
                    evidence_excerpt=retrieved.snippet,
                    source_title=retrieved.title,
                )
            ]
        ),
    )
    monkeypatch.setattr(
        verification_agent.logger,
        "warning",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("log failed")),
    )

    result = verify(
        "fixture query",
        AnalysisOutput(executive_summary="Fixture", key_findings=[finding]),
        [retrieved],
    )

    assert result.claims[0].status == "verified"
    assert result.claims[0].source_urls == [retrieved.url]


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
    ("claim_text", "evidence_excerpt", "expected_status"),
    [
        (
            "Ocean acidification is driven primarily by the ocean absorbing excess carbon dioxide from the atmosphere.",
            "Ocean acidification refers to a reduction in the pH of the ocean over an extended period of time, caused primarily by uptake of carbon dioxide (CO 2 ) from the atmosphere.",
            "verified",
        ),
        (
            "Dissolved carbon dioxide reacts with seawater to form carbonic acid, releasing hydrogen ions that lower pH and increase acidity.",
            "When CO 2 dissolves in seawater, it combines with water to form carbonic acid. This acid then breaks apart into H+ and another ion called bicarbonate. As more CO 2 is added to the ocean, there is a greater abundance of H+, and the water becomes more acidic.",
            "verified",
        ),
        (
            "The ocean absorbs approximately 25% to 30% of human-emitted carbon dioxide.",
            "Scientists calculate that the ocean currently absorbs about 30% of the CO 2 that humans are emitting.",
            "verified",
        ),
        (
            "Human activities, such as fossil fuel combustion, industrial processes, and deforestation, are the root causes of rising atmospheric carbon dioxide levels.",
            "Currently, the burning of fossil fuels such as coal, oil and gas for human industry is one of the major causes. Deforestation results in fewer trees to absorb the gas.",
            "insufficient_evidence",
        ),
    ],
)
def test_ocean_acidification_exact_excerpts_keep_conservative_alignment(
    claim_text, evidence_excerpt, expected_status
):
    retrieved = Source(
        url="https://example.org/ocean-acidification",
        title="Ocean acidification evidence",
        snippet="",
        provider="duckduckgo",
        metadata={"page_text": evidence_excerpt, "page_content_status": "fetched"},
    )
    result = validate_evidence(
        Claim(
            claim=claim_text,
            status="verified",
            source_urls=[retrieved.url],
            evidence_excerpt=evidence_excerpt,
            source_title=retrieved.title,
        ),
        [retrieved],
    )
    assert result.status == expected_status


_LATEST_OCEAN_ACIDIFICATION_PAIRS = [
    (
        (
            "Human activities, including fossil-fuel burning and land-use changes, are "
            "the primary cause of ocean acidification."
        ),
        (
            "For more than 200 years, or since the industrial revolution, the "
            "concentration of carbon dioxide (CO2) in the atmosphere has increased "
            "due to the burning of fossil fuels and land use change."
        ),
        "https://oceanservice.noaa.gov/facts/acidification.html",
        "insufficient_evidence",
    ),
    (
        "Global oceans absorb approximately 25% to 30% of atmospheric CO2.",
        (
            "The ocean absorbs about 30 percent of the CO2 that is released in the "
            "atmosphere."
        ),
        "https://oceanservice.noaa.gov/facts/acidification.html",
        "verified",
    ),
    (
        (
            "Dissolved CO2 forms carbonic acid, which breaks apart into hydrogen ions "
            "and bicarbonate, increasing acidity."
        ),
        (
            "When CO2 dissolves in seawater, it combines with water to form carbonic "
            "acid. This acid then breaks apart into H+ and another ion called "
            "bicarbonate. As more CO2 is added to the ocean, there is a greater "
            "abundance of H+, and the water becomes more acidic."
        ),
        "https://climate.mit.edu/explainers/ocean-acidification",
        "verified",
    ),
    (
        (
            "Ocean acidification reduces carbonate availability and makes shell and "
            "skeleton formation harder for marine organisms."
        ),
        (
            "When CO2 is absorbed by seawater, a series of chemical reactions occur "
            "resulting in the increased concentration of hydrogen ions. This increase "
            "causes the seawater to become more acidic and causes carbonate ions to be "
            "relatively less abundant. Carbonate ions are an important building block "
            "of structures such as sea shells and coral skeletons. Decreases in "
            "carbonate ions can make building and maintaining shells and other calcium "
            "carbonate structures difficult for calcifying organisms."
        ),
        "https://oceanservice.noaa.gov/facts/acidification.html",
        "verified",
    ),
]


@pytest.mark.parametrize(
    ("claim_text", "evidence_excerpt", "source_url", "expected_status"),
    _LATEST_OCEAN_ACIDIFICATION_PAIRS,
    ids=[
        "partial-causality",
        "supported-range",
        "chemical-process",
        "carbonate-impact",
    ],
)
def test_latest_ocean_acidification_claim_excerpt_pairs(
    claim_text, evidence_excerpt, source_url, expected_status
):
    retrieved = Source(
        url=source_url,
        title="Ocean acidification evidence",
        snippet=evidence_excerpt,
        provider="fixture",
        metadata={"page_text": evidence_excerpt, "page_content_status": "fetched"},
    )

    result = validate_evidence(
        Claim(
            claim=claim_text,
            status="verified",
            source_urls=[source_url],
            evidence_excerpt=evidence_excerpt,
            source_title=retrieved.title,
        ),
        [retrieved],
    )

    assert result.status == expected_status
    assert result.source_urls == [source_url]
    if expected_status == "verified":
        assert result.evidence_excerpt == evidence_excerpt
        assert result.source_title == retrieved.title
    else:
        assert result.evidence_excerpt == evidence_excerpt


def test_latest_ocean_acidification_results_survive_verify_and_report(
    monkeypatch, caplog
):
    import logging

    noaa_url = _LATEST_OCEAN_ACIDIFICATION_PAIRS[0][2]
    mit_url = _LATEST_OCEAN_ACIDIFICATION_PAIRS[2][2]
    noaa_text = "\n\n".join(
        pair[1] for pair in _LATEST_OCEAN_ACIDIFICATION_PAIRS if pair[2] == noaa_url
    )
    noaa = Source(
        url=noaa_url,
        title="NOAA Ocean Acidification",
        snippet=noaa_text,
        provider="fixture",
        metadata={"page_text": noaa_text, "page_content_status": "fetched"},
    )
    mit = Source(
        url=mit_url,
        title="MIT Climate Ocean Acidification",
        snippet=_LATEST_OCEAN_ACIDIFICATION_PAIRS[2][1],
        provider="fixture",
        metadata={
            "page_text": _LATEST_OCEAN_ACIDIFICATION_PAIRS[2][1],
            "page_content_status": "fetched",
        },
    )
    findings = [
        Finding(summary=claim, evidence=[url])
        for claim, _, url, _ in _LATEST_OCEAN_ACIDIFICATION_PAIRS
    ]
    analysis = AnalysisOutput(
        executive_summary="Ocean acidification evidence.", key_findings=findings
    )
    model_response = VerificationOutput(
        claims=[
            Claim(
                claim=claim,
                status="verified",
                source_urls=[url],
                evidence_excerpt=excerpt,
                source_title=source.title,
                rationale="The exact excerpt supports this finding.",
            )
            for (claim, excerpt, url, _), source in zip(
                _LATEST_OCEAN_ACIDIFICATION_PAIRS,
                [noaa, noaa, mit, noaa],
                strict=True,
            )
        ]
    )
    monkeypatch.setattr(
        verification_agent,
        "get_settings",
        lambda: SimpleNamespace(gemini_api_key="fixture-key", gemini_max_retries=0),
    )
    monkeypatch.setattr(
        verification_agent,
        "invoke_structured",
        lambda *args, **kwargs: model_response,
    )
    caplog.set_level(logging.WARNING, logger=verification_agent.__name__)

    result = verify("Ocean acidification", analysis, [noaa, mit])
    report = generate_report("Ocean acidification", [noaa, mit], analysis, result)

    assert [claim.status for claim in result.claims] == [
        "insufficient_evidence",
        "verified",
        "verified",
        "verified",
    ]
    assert result.claims[0].source_urls == [noaa_url]
    assert [claim.source_urls for claim in result.claims[1:]] == [
        [noaa_url],
        [mit_url],
        [noaa_url],
    ]
    assert "INSUFFICIENT EVIDENCE" in report.markdown
    assert report.markdown.count("**VERIFIED:**") == 3
    assert "rule=clause_coverage_below_threshold" in caplog.text
    assert all(
        claim not in caplog.text for claim, _, _, _ in _LATEST_OCEAN_ACIDIFICATION_PAIRS
    )


def test_saved_ocean_carbonate_claim_verifies_without_overstating_neighbor_claims(
    monkeypatch,
):
    mit_url = "https://climate.mit.edu/explainers/ocean-acidification"
    noaa_url = "https://oceanservice.noaa.gov/facts/acidification.html"
    saved_claims = [
        (
            (
                "Ocean acidification is primarily caused by human emissions of carbon "
                "dioxide from burning fossil fuels and deforestation, with oceans "
                "absorbing roughly 30 percent of these emissions."
            ),
            (
                "Since the start of the Industrial Revolution in the late 1700s, humans "
                "have caused the concentration of CO 2 in the atmosphere to rise by "
                "around 50%, through the large-scale burning of fossil fuels and other "
                "changes to the environment such as deforestation . A little less than "
                "half of this emitted CO 2 remains in the atmosphere, while the rest has "
                "been absorbed by the land and the ocean. Scientists calculate that the "
                "ocean currently absorbs about 30% of the CO 2 that humans are emitting."
            ),
            mit_url,
        ),
        (
            (
                "Increased acidity and higher hydrogen ion concentrations decrease the "
                "availability of carbonate ions in seawater."
            ),
            (
                "In addition to making the ocean water more acidic, extra H+ ions can "
                "also remove carbonate ions from seawater."
            ),
            mit_url,
        ),
        (
            (
                "Acidification makes it difficult for calcifying organisms, such as "
                "corals, oysters, and clams, to build and maintain calcium carbonate "
                "shells and skeletons, and can dissolve these structures under severe "
                "conditions."
            ),
            (
                "Decreases in carbonate ions can make building and maintaining shells "
                "and other calcium carbonate structures difficult for calcifying "
                "organisms such as oysters, clams, sea urchins, shallow water corals, "
                "deep sea corals, and calcareous plankton."
            ),
            noaa_url,
        ),
    ]
    mit_text = "\n\n".join(saved_claims[index][1] for index in (0, 1))
    sources = [
        Source(
            url=mit_url,
            title="MIT Climate Portal",
            snippet=mit_text,
            provider="fixture",
            metadata={"page_text": mit_text, "page_content_status": "fetched"},
        ),
        Source(
            url=noaa_url,
            title="NOAA Ocean Acidification",
            snippet=saved_claims[2][1],
            provider="fixture",
            metadata={
                "page_text": saved_claims[2][1],
                "page_content_status": "fetched",
            },
        ),
    ]
    analysis = AnalysisOutput(
        executive_summary="Ocean acidification evidence.",
        key_findings=[
            Finding(summary=claim, evidence=[url]) for claim, _, url in saved_claims
        ],
    )
    model_response = VerificationOutput(
        claims=[
            Claim(
                claim=claim,
                status="verified",
                source_urls=[url],
                evidence_excerpt=excerpt,
                source_title=next(
                    source.title for source in sources if source.url == url
                ),
            )
            for claim, excerpt, url in saved_claims
        ]
    )
    monkeypatch.setattr(
        verification_agent,
        "get_settings",
        lambda: SimpleNamespace(gemini_api_key="fixture-key", gemini_max_retries=0),
    )
    monkeypatch.setattr(
        verification_agent,
        "invoke_structured",
        lambda *args, **kwargs: model_response,
    )

    result = verify("Ocean acidification", analysis, sources)

    assert [claim.status for claim in result.claims] == [
        "insufficient_evidence",
        "verified",
        "insufficient_evidence",
    ]
    assert [claim.source_urls for claim in result.claims] == [
        [mit_url],
        [mit_url],
        [noaa_url],
    ]
    assert result.claims[1].evidence_excerpt == saved_claims[1][1]


@pytest.mark.parametrize("outside_value", ["20", "40"])
def test_percent_range_does_not_accept_source_value_outside_range(outside_value):
    claim_text = "Global oceans absorb approximately 25% to 30% of atmospheric CO2."
    excerpt = (
        f"The ocean absorbs about {outside_value} percent of the CO2 that is "
        "released in the atmosphere."
    )
    retrieved = Source(
        url="https://example.org/ocean-carbon",
        title="Ocean carbon",
        snippet=excerpt,
        provider="fixture",
    )

    result = validate_evidence(
        Claim(
            claim=claim_text,
            status="verified",
            source_urls=[retrieved.url],
            evidence_excerpt=excerpt,
        ),
        [retrieved],
    )

    assert result.status == "insufficient_evidence"
    assert "numeric value" in result.rationale


def test_broader_source_percent_range_does_not_establish_narrow_claim_range():
    claim_text = "Global oceans absorb approximately 25% to 30% of atmospheric CO2."
    excerpt = "The ocean absorbs about 20 to 40 percent of atmospheric CO2."
    retrieved = Source(
        url="https://example.org/ocean-carbon",
        title="Ocean carbon",
        snippet=excerpt,
        provider="fixture",
    )

    result = validate_evidence(
        Claim(
            claim=claim_text,
            status="verified",
            source_urls=[retrieved.url],
            evidence_excerpt=excerpt,
        ),
        [retrieved],
    )

    assert result.status == "insufficient_evidence"
    assert "numeric value" in result.rationale


def test_supported_clause_does_not_verify_unsupported_compound_claim():
    excerpt = _LATEST_OCEAN_ACIDIFICATION_PAIRS[3][1]
    claim_text = (
        "Ocean acidification reduces carbonate availability and increases "
        "marine biodiversity."
    )
    retrieved = Source(
        url=_LATEST_OCEAN_ACIDIFICATION_PAIRS[3][2],
        title="Ocean acidification evidence",
        snippet=excerpt,
        provider="fixture",
    )

    result = validate_evidence(
        Claim(
            claim=claim_text,
            status="verified",
            source_urls=[retrieved.url],
            evidence_excerpt=excerpt,
        ),
        [retrieved],
    )

    assert result.status == "insufficient_evidence"
    assert result.evidence_excerpt == excerpt
    assert result.rationale == (
        "The excerpt does not adequately support every meaningful claim clause."
    )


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


def test_failed_fetch_snippet_cannot_become_validated_evidence(monkeypatch):
    blocked = Source(
        url="https://example.org/blocked",
        title="Blocked page",
        snippet="Battery storage increases grid reliability.",
        provider="duckduckgo",
        metadata={"page_content_status": "http_403"},
    )
    finding = Finding(
        summary="Battery storage increases grid reliability.", evidence=[blocked.url]
    )
    captured = {}
    response = VerificationOutput(
        claims=[
            Claim(
                claim=finding.summary,
                status="verified",
                source_urls=[blocked.url],
                evidence_excerpt=blocked.snippet,
                source_title=blocked.title,
            )
        ]
    )

    def mocked_invoke(system_prompt, user_prompt, schema, *, stage, **kwargs):
        captured["prompt"] = user_prompt
        return response

    monkeypatch.setattr(
        verification_agent,
        "get_settings",
        lambda: SimpleNamespace(gemini_api_key="fixture-key", gemini_max_retries=0),
    )
    monkeypatch.setattr(verification_agent, "invoke_structured", mocked_invoke)

    result = verify(
        "battery storage",
        AnalysisOutput(executive_summary="Fixture", key_findings=[finding]),
        [blocked],
    )

    assert (
        "NO VALIDATED SOURCE TEXT; search-result snippet is context only"
        in captured["prompt"]
    )
    claim = result.claims[0]
    assert claim.status == "insufficient_evidence"
    assert claim.evidence_excerpt == ""
