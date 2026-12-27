from types import SimpleNamespace

from agents import analysis_agent, report_agent, verification_agent
from agents.analysis_agent import analyze
from agents.report_agent import MAX_KEY_FINDINGS, generate_report
from agents.supervisor import supervise
from agents.verification_agent import verify
from graph.state import AnalysisOutput, Claim, Finding, VerificationOutput
from tools.search import Source


def test_analysis_prompt_preserves_source_identity(monkeypatch):
    retrieved = Source(
        url="https://example.org/source-identity",
        title="Source identity fixture",
        snippet="A specific finding is stated in the source snippet.",
        provider="duckduckgo",
        metadata={"fixture": "synthetic"},
    )
    captured = {}

    def mocked_invoke(system_prompt, user_prompt, schema, *, stage, method):
        captured.update(
            system_prompt=system_prompt, user_prompt=user_prompt, stage=stage
        )
        captured["method"] = method
        captured["schema"] = schema
        return AnalysisOutput(executive_summary="Fixture", key_findings=[])

    monkeypatch.setattr(
        analysis_agent,
        "get_settings",
        lambda: SimpleNamespace(gemini_api_key="fixture-key", gemini_max_retries=0),
    )
    monkeypatch.setattr(analysis_agent, "invoke_structured", mocked_invoke)

    analyze("fixture query", [retrieved])

    assert retrieved.url in captured["user_prompt"]
    assert retrieved.title in captured["user_prompt"]
    assert retrieved.snippet in captured["user_prompt"]
    assert "exact URLs of supplied sources" in captured["system_prompt"]
    assert (
        "Keep each finding atomic and independently verifiable"
        in captured["system_prompt"]
    )
    assert "Split compound statements" in captured["system_prompt"]
    assert captured["stage"] == "analysis"
    assert captured["method"] == "json_mode"


def test_analysis_json_mode_preserves_valid_unicode(monkeypatch):
    from agents.analysis_agent import _AnalysisResponse, _FindingResponse

    text = "Retrieval‑augmented search, keyword‑based indexing, café — 0 ·"
    response = _AnalysisResponse(
        executive_summary=text,
        key_findings=[_FindingResponse(summary=text, evidence=[])],
        similarities=[],
        differences=[],
        conflicts=[],
        limitations=[],
    )
    monkeypatch.setattr(
        analysis_agent,
        "get_settings",
        lambda: SimpleNamespace(gemini_api_key="fixture-key", gemini_max_retries=0),
    )
    monkeypatch.setattr(analysis_agent, "invoke_structured", lambda *a, **k: response)

    result = analyze("fixture query", [])

    assert result.executive_summary == text
    assert result.key_findings[0].summary == text


def test_supervisor_deterministic_fallback():
    queries, rationale = supervise("climate policy")
    assert queries
    assert "GEMINI_API_KEY" in rationale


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


def test_verification_receives_valid_analysis_and_preserves_exact_evidence(monkeypatch):
    source = Source(
        url="https://example.org/analysis-evidence",
        title="Evidence source",
        snippet="The measured system completed the migration in two stages.",
        provider="fixture",
    )
    settings = SimpleNamespace(gemini_api_key="fixture-key", gemini_max_retries=1)
    monkeypatch.setattr(analysis_agent, "get_settings", lambda: settings)
    monkeypatch.setattr(verification_agent, "get_settings", lambda: settings)
    monkeypatch.setattr(
        analysis_agent,
        "invoke_structured",
        lambda *args, **kwargs: AnalysisOutput(
            executive_summary="The source describes a two-stage migration.",
            key_findings=[
                Finding(summary="The migration had two stages.", evidence=[source.url])
            ],
        ),
    )
    captured = {}

    def verify_invoke(system_prompt, user_prompt, schema, *, stage, **kwargs):
        captured.update(
            system_prompt=system_prompt, user_prompt=user_prompt, stage=stage
        )
        return VerificationOutput(
            claims=[
                Claim(
                    claim="The migration had two stages.",
                    status="verified",
                    source_urls=[source.url],
                    evidence_excerpt=source.snippet,
                    rationale="The exact excerpt supports the finding.",
                )
            ]
        )

    monkeypatch.setattr(verification_agent, "invoke_structured", verify_invoke)

    analysis = analyze("How many migration stages?", [source])
    verification = verify("How many migration stages?", analysis, [source])

    assert "The migration had two stages." in captured["user_prompt"]
    assert "FINDING 1:" in captured["user_prompt"]
    assert (
        "Return exactly one claim for each listed finding" in captured["system_prompt"]
    )
    assert captured["stage"] == "verification"
    assert verification.claims[0].source_urls == [source.url]
    assert verification.claims[0].evidence_excerpt == source.snippet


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


def test_report_is_built_deterministically_without_an_llm_call(monkeypatch):
    retrieved = Source(
        url="https://example.org/report-source",
        title="Report source title",
        snippet="A verified fact appears here. A contradictory excerpt appears here too.",
        provider="duckduckgo",
    )
    analysis = AnalysisOutput(
        executive_summary="Evidence summary from the analysis stage.",
        key_findings=[Finding(summary="A sourced finding", evidence=[retrieved.url])],
        similarities=["Both systems retrieve relevant material."],
        differences=["RAG generates a synthesized response."],
        limitations=["The captured snippets may not cover every aspect."],
    )
    verification = VerificationOutput(
        claims=[
            Claim(
                claim="A verified fact",
                status="verified",
                source_urls=[retrieved.url, "https://unknown.example/fabricated"],
                evidence_excerpt="A verified fact appears here.",
                rationale="The excerpt directly supports this claim.",
            ),
            Claim(
                claim="A contradicted claim",
                status="contradicted",
                source_urls=[retrieved.url],
                evidence_excerpt="A contradictory excerpt appears here too.",
                rationale="Retrieved evidence conflicts with the claim.",
            ),
            Claim(
                claim="An uncertain claim",
                status="insufficient_evidence",
                source_urls=[],
                rationale="The excerpt does not establish this claim.",
            ),
        ],
        needs_additional_research=True,
        additional_queries=["seek more evidence"],
    )

    def forbid_provider(*args, **kwargs):
        raise AssertionError("report generation must not call a provider")

    monkeypatch.setattr(
        report_agent, "invoke_structured", forbid_provider, raising=False
    )

    report = generate_report("fixture query", [retrieved], analysis, verification)

    assert report.references == [retrieved.url]
    assert report.title == "fixture query"
    assert len(report.executive_summary.split()) <= 100
    assert [section["title"] for section in report.sections] == [
        "Executive Summary",
        "Key Findings",
        "Recommendations",
        "Evidence and Verification",
        "Bibliography",
        "Limitations",
    ]
    assert "Comparison" not in [section["title"] for section in report.sections]
    assert "| Dimension | Keyword Search | RAG |" not in report.markdown
    assert "The excerpt directly supports this claim." in report.markdown
    assert "Retrieved evidence conflicts with the claim." in report.markdown
    assert "The excerpt does not establish this claim." in report.markdown
    assert "seek more evidence" in report.unresolved_questions
    assert "https://unknown.example/fabricated" not in report.markdown
    assert "additional research" in report.markdown
    assert "Research Question" not in report.markdown
    assert report.model_dump()["sections"][0] == {
        "title": "Executive Summary",
        "content": report.executive_summary,
    }
    assert "A verified fact" in report.executive_summary
    assert "Evidence summary from the analysis stage." not in report.executive_summary


def test_report_summary_does_not_duplicate_claim_terminal_punctuation():
    retrieved = Source(
        url="https://example.org/ocean",
        title="Ocean evidence",
        snippet="Ocean acidification is primarily caused by carbon dioxide uptake.",
        provider="fixture",
    )
    claim_text = "Ocean acidification is primarily caused by carbon dioxide uptake."
    report = generate_report(
        "Ocean acidification",
        [retrieved],
        AnalysisOutput(executive_summary="Evidence summary."),
        VerificationOutput(
            claims=[
                Claim(
                    claim=claim_text,
                    status="verified",
                    source_urls=[retrieved.url],
                    evidence_excerpt=retrieved.snippet,
                ),
                Claim(
                    claim="A separate claim remains unresolved.",
                    status="insufficient_evidence",
                ),
            ]
        ),
    )

    assert "uptake. 1 other claim" in report.executive_summary
    assert "uptake.." not in report.executive_summary


def test_report_keeps_empty_sources_and_insufficient_claims_visible():
    analysis = AnalysisOutput(executive_summary="No source-backed summary.")
    verification = VerificationOutput(
        claims=[
            Claim(
                claim="Unsupported claim",
                status="unsupported",
                rationale="Gemini provider verification was unavailable or malformed.",
            )
        ]
    )

    report = generate_report("Question", [], analysis, verification)

    assert report.references == []
    assert "INSUFFICIENT EVIDENCE" in report.markdown
    assert "Unsupported claim" in report.markdown
    assert (
        "Gemini provider verification was unavailable or malformed." in report.markdown
    )
    assert "provider failure prevented claim adjudication" in report.executive_summary
    assert "No retrieved sources were available" in report.markdown
    assert "Insufficient evidence:** 1" in report.markdown


def test_report_distinguishes_provider_failure_and_uses_retrieved_text_cautiously():
    keyword = Source(
        url="https://example.org/keyword",
        title="Keyword retrieval overview",
        snippet="Traditional keyword search uses lexical matching to rank documents.",
        provider="fixture",
    )
    rag = Source(
        url="https://example.org/rag",
        title="RAG retrieval overview",
        snippet="Retrieval-augmented generation retrieves context before generation.",
        provider="fixture",
    )
    analysis = AnalysisOutput(
        executive_summary="Retrieved material describes two retrieval approaches.",
        limitations=[
            "BM25 can miss synonym queries.",
            "Dense retrieval may miss exact term matches.",
        ],
        key_findings=[
            Finding(
                summary="Keyword search uses lexical matching.",
                evidence=[keyword.url],
            ),
            Finding(
                summary="RAG retrieves context before generation.", evidence=[rag.url]
            ),
        ],
    )
    verification = VerificationOutput(
        claims=[
            Claim(
                claim=finding.summary,
                status="insufficient_evidence",
                source_urls=finding.evidence,
                rationale="Verification was not adjudicated because the provider request failed.",
            )
            for finding in analysis.key_findings
        ],
        execution_status="not_adjudicated",
        failure_category="http_4xx",
    )
    report = generate_report(
        "RAG vs keyword search", [keyword, rag], analysis, verification
    )
    assert "**Not adjudicated:** 2" in report.markdown
    assert "**INSUFFICIENT EVIDENCE:**" not in report.markdown
    assert "Not adjudicated — verification unavailable" in report.markdown
    assert "Retrieved text (not adjudicated)" not in report.markdown
    assert keyword.snippet not in report.markdown
    assert rag.snippet not in report.markdown
    assert keyword.url in report.markdown and rag.url in report.markdown
    assert "Recommendations are not adjudicated" in report.markdown
    assert "not evidence of factual insufficiency" in report.markdown
    sections = {section["title"]: section["content"] for section in report.sections}
    assert "BM25 can miss synonym queries." not in sections["Executive Summary"]
    assert "Not adjudicated — verification unavailable" in sections["Comparison"]
    assert "NOT ADJUDICATED" in sections["Key Findings"]
    assert "Recommendations are not adjudicated" in sections["Recommendations"]
    assert "not adjudicated" in sections["Evidence and Verification"].lower()
    assert all(
        "Unadjudicated analysis limitation (not established):" in item
        for item in report.limitations
        if item.endswith(
            (
                "BM25 can miss synonym queries.",
                "Dense retrieval may miss exact term matches.",
            )
        )
    )
    assert any("BM25 can miss synonym queries." in item for item in report.limitations)
    assert any(
        "Dense retrieval may miss exact term matches." in item
        for item in report.limitations
    )


def test_verified_analysis_limitation_remains_visible_as_supported():
    source_text = (
        "BM25 uses term frequency and inverse document frequency to rank documents."
    )
    retrieved = Source(
        url="https://example.org/bm25",
        title="BM25 overview",
        snippet=source_text,
        provider="fixture",
    )
    verification = VerificationOutput(
        claims=[
            Claim(
                claim=source_text,
                status="verified",
                source_urls=[retrieved.url],
                evidence_excerpt=source_text,
                source_title=retrieved.title,
            )
        ]
    )
    report = generate_report(
        "BM25 scoring",
        [retrieved],
        AnalysisOutput(executive_summary="", limitations=[source_text]),
        verification,
    )

    limitation = next(item for item in report.limitations if source_text in item)
    assert limitation == source_text
    assert "Unadjudicated analysis limitation" not in limitation
    assert retrieved.url in report.references


def test_provider_error_alone_marks_every_report_section_not_adjudicated():
    claim_text = "BM25 uses term frequency to rank documents."
    source = Source(
        url="https://example.org/bm25-provider-error",
        title="BM25 overview",
        snippet=claim_text,
        provider="fixture",
    )
    analysis = AnalysisOutput(
        executive_summary=claim_text,
        key_findings=[Finding(summary=claim_text, evidence=[source.url])],
        limitations=[claim_text],
    )
    verification = VerificationOutput(
        claims=[
            Claim(
                claim=claim_text,
                status="insufficient_evidence",
                source_urls=[source.url],
            )
        ],
        failure_category="provider_error",
    )

    report = generate_report("BM25 scoring", [source], analysis, verification)
    sections = {section["title"]: section["content"] for section in report.sections}

    assert "provider failure prevented claim adjudication" in report.executive_summary
    assert "**Not adjudicated:** 1" in sections["Evidence and Verification"]
    assert "NOT ADJUDICATED" in sections["Key Findings"]
    assert "Comparison" not in sections
    assert "Recommendations are not adjudicated" in sections["Recommendations"]
    assert all(
        item.startswith("Unadjudicated analysis limitation (not established):")
        for item in report.limitations
        if claim_text in item
    )


def test_zero_verified_report_summary_does_not_repeat_analysis_conclusion():
    analysis = AnalysisOutput(
        executive_summary="RAG offers faster, more precise answers than keyword search.",
        limitations=["RAG offers faster, more precise answers than keyword search."],
        key_findings=[
            Finding(
                summary="RAG offers faster, more precise answers.",
                evidence=["https://example.org/rag"],
            )
        ],
    )
    source = Source(
        url="https://example.org/rag",
        title="RAG source",
        snippet="Retrieved information is provided as context for generation.",
        provider="fixture",
    )
    verification = VerificationOutput(
        claims=[
            Claim(
                claim="RAG offers faster, more precise answers.",
                status="insufficient_evidence",
                source_urls=[source.url],
                rationale="The retrieved text does not establish speed or precision.",
            )
        ]
    )

    report = generate_report("Compare search", [source], analysis, verification)

    assert "No evidence-backed conclusion was established" in report.executive_summary
    assert (
        "faster, more precise answers than keyword search"
        not in report.executive_summary
    )
    assert any(
        item.startswith("Analysis-stage limitation (not independently verified):")
        for item in report.limitations
    )
    assert "INSUFFICIENT EVIDENCE" in report.markdown


def test_mixed_report_summary_uses_only_verified_claims():
    source = Source(
        url="https://example.org/verified",
        title="Verified source",
        snippet="Keyword search uses an inverted index.",
        provider="fixture",
    )
    analysis = AnalysisOutput(
        executive_summary="RAG is faster and more accurate.",
        key_findings=[],
    )
    verification = VerificationOutput(
        claims=[
            Claim(
                claim="Keyword search uses an inverted index.",
                status="verified",
                source_urls=[source.url],
                evidence_excerpt=source.snippet,
            ),
            Claim(
                claim="RAG is faster and more accurate.",
                status="insufficient_evidence",
            ),
        ]
    )

    report = generate_report("Compare search", [source], analysis, verification)

    assert "Keyword search uses an inverted index." in report.executive_summary
    assert "RAG is faster and more accurate." not in report.executive_summary
    assert "other claim(s) remain insufficiently evidenced" in report.executive_summary


def test_report_contains_utf8_text_without_known_mojibake():
    retrieved = Source(
        url="https://example.org/utf8",
        title="Retrieval-Augmented Generation overview",
        snippet="Retrieval-Augmented Generation uses retrieved evidence.",
        provider="fixture",
    )
    claim = Claim(
        claim="A verified fact appears exactly in the source.",
        status="verified",
        source_urls=[retrieved.url],
        evidence_excerpt="A verified fact appears exactly in the source.",
        rationale="The exact source excerpt supports the claim.",
    )
    retrieved.snippet = "A verified fact appears exactly in the source."
    report = generate_report(
        "Retrieval-Augmented Generation",
        [retrieved],
        AnalysisOutput(executive_summary="A concise summary."),
        VerificationOutput(claims=[claim]),
    )
    for sequence in ("â€œ", "â€", "â¦", "Â·", "RetrievalâAugmented"):
        assert sequence not in report.markdown
    assert "Evidence preview: “" in report.markdown
    assert "·" in report.markdown


def test_report_deduplicates_source_urls_and_claim_reference_links():
    first = Source(
        url="https://example.org/report?utm_source=fixture#part",
        title="Canonical source",
        snippet="The source says the service is available.",
        provider="duckduckgo",
    )
    duplicate = Source(
        url="https://example.org/report",
        title="Duplicate source title",
        snippet="Duplicate copy.",
        provider="duckduckgo",
    )
    verification = VerificationOutput(
        claims=[
            Claim(
                claim="The service is available.",
                status="verified",
                source_urls=[first.url, first.url],
                evidence_excerpt="The source says the service is available.",
            )
        ]
    )

    report = generate_report(
        "Availability?",
        [first, duplicate],
        AnalysisOutput(executive_summary=""),
        verification,
    )

    assert report.references == [first.url]
    assert report.markdown.count(f"Source: [1]({first.url})") == 1
    assert "Duplicate source title" not in report.markdown


def test_report_omits_unmatched_or_absent_evidence_excerpts():
    retrieved = Source(
        url="https://example.org/real",
        title="Real source",
        snippet="Different text was retrieved.",
        provider="duckduckgo",
    )
    verification = VerificationOutput(
        claims=[
            Claim(
                claim="Claim with fabricated excerpt",
                status="verified",
                source_urls=[retrieved.url],
                evidence_excerpt="This exact text was not retrieved.",
            )
        ]
    )

    report = generate_report(
        "Question", [retrieved], AnalysisOutput(executive_summary=""), verification
    )

    assert "This exact text was not retrieved." not in report.markdown
    assert "INSUFFICIENT EVIDENCE" in report.markdown


def test_report_does_not_invent_source_metadata():
    retrieved = Source(
        url="https://example.org/untitled",
        title="",
        snippet="",
        provider="duckduckgo",
    )
    report = generate_report(
        "Question",
        [retrieved],
        AnalysisOutput(executive_summary=""),
        VerificationOutput(),
    )

    assert report.references == [retrieved.url]
    assert f"[{retrieved.url}]({retrieved.url})" in report.markdown
    assert "Untitled" not in report.markdown
    assert "Exact retrieved excerpt" not in report.markdown


def test_report_keeps_analysis_source_association_for_insufficient_claim():
    source = Source(
        url="https://example.org/considered",
        title="Source considered",
        snippet="The source text does not fully answer the question.",
        provider="fixture",
    )
    claim_text = "The source resolves every question."
    report = generate_report(
        "Question",
        [source],
        AnalysisOutput(
            executive_summary="Reviewing the evidence.",
            key_findings=[Finding(summary=claim_text, evidence=[source.url])],
        ),
        VerificationOutput(
            claims=[
                Claim(
                    claim=claim_text,
                    status="insufficient_evidence",
                    rationale="The excerpt is incomplete.",
                )
            ]
        ),
    )

    assert (
        "Retrieved sources considered: [1](https://example.org/considered)"
        in report.markdown
    )


def test_report_compact_limits_table_and_unique_findings():
    source = Source(
        url="https://example.org/compare",
        title="Comparison evidence",
        snippet=(
            "Keyword search uses an inverted index. "
            "RAG relevance depends on semantic context. "
            "Contrary evidence was found for this claim."
        ),
        provider="fixture",
    )
    long_summary = " ".join(f"word{index}" for index in range(150))
    claims = [
        Claim(
            claim="Keyword search uses an inverted index.",
            status="verified",
            source_urls=[source.url],
            evidence_excerpt="Keyword search uses an inverted index.",
        ),
        Claim(
            claim="RAG relevance depends on semantic context.",
            status="verified",
            source_urls=[source.url],
            evidence_excerpt="RAG relevance depends on semantic context.",
        ),
        Claim(
            claim="Contrary evidence was found for this claim.",
            status="contradicted",
            source_urls=[source.url],
            evidence_excerpt="Contrary evidence was found for this claim.",
        ),
        *[
            Claim(
                claim=f"Unresolved claim {index}.",
                status="insufficient_evidence",
                rationale="The available excerpt does not establish this claim.",
            )
            for index in range(7)
        ],
    ]
    analysis = AnalysisOutput(
        executive_summary=long_summary,
        key_findings=[
            Finding(
                summary="Keyword search uses an inverted index.",
                evidence=[source.url],
            ),
            Finding(
                summary="Independent analysis-only finding.", evidence=[source.url]
            ),
        ],
    )

    report = generate_report(
        "Compare Retrieval-Augmented Generation (RAG) and traditional keyword-based search for enterprise research applications. Explain accuracy, relevance, and suitable use cases.",
        [source, source],
        analysis,
        VerificationOutput(claims=claims),
    )
    sections = {section["title"]: section["content"] for section in report.sections}

    assert report.title == "RAG vs. Keyword Search for Enterprise Research"
    assert len(report.title.split()) <= 9
    assert len(report.executive_summary.split()) <= 100
    assert "Keyword search uses an inverted index." in report.executive_summary
    assert long_summary not in report.executive_summary
    assert "Compare Retrieval-Augmented Generation" not in report.markdown
    assert sections["Comparison"].count("|") >= 20
    assert "Keyword search uses an inverted index." in sections["Comparison"]
    assert "RAG relevance depends on semantic context." in sections["Comparison"]
    finding_lines = [
        line
        for line in sections["Key Findings"].splitlines()
        if line.startswith("- **")
    ]
    assert len(finding_lines) <= MAX_KEY_FINDINGS
    assert len(report.references) == 1
    assert "Contradicted:** 1" in sections["Evidence and Verification"]
    assert "Insufficient evidence:** 7" in sections["Evidence and Verification"]
    assert report.markdown.count("Keyword search uses an inverted index.") == 2


def test_malformed_report_state_fails_locally_without_provider_label(monkeypatch):
    from graph.workflow import report_node

    monkeypatch.setattr(
        "graph.workflow.generate_report",
        lambda *args, **kwargs: (_ for _ in ()).throw(TypeError("bad local state")),
    )
    result = report_node(
        {
            "query": "Question",
            "sources": [],
            "analysis": AnalysisOutput(executive_summary="Summary"),
            "verification": VerificationOutput(),
        }
    )

    assert result["status"] == "failed"
    assert "report stage failed" in result["error"]
    assert "operation_id=not_applicable" in result["error"]
    assert "local_report_error" in result["error"]
    assert "provider" not in result["error"].lower()
