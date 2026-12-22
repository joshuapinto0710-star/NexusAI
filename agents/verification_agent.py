from graph.state import Claim, VerificationOutput
from src.config import get_settings
from src.llm import invoke_structured
from src.provider_telemetry import (
    exception_category,
    record_provider_fallback,
    record_skipped_provider_fallback,
)
from tools.search import Source


def _normalize_text(text: str) -> str:
    import re

    return " ".join(re.sub(r"\s+", " ", text).strip().lower().split())


def _source_for_url(sources: list[Source], url: str) -> Source | None:
    return next((source for source in sources if source.url == url), None)


def _claim_excerpt_overlap(claim: str, excerpt: str) -> float:
    stopwords = {
        "a",
        "an",
        "the",
        "and",
        "or",
        "of",
        "to",
        "for",
        "with",
        "is",
        "are",
        "does",
        "do",
        "not",
        "it",
        "in",
        "on",
        "at",
    }
    claim_terms = {
        term
        for term in _normalize_text(claim).split()
        if len(term) > 2 and term not in stopwords
    }
    excerpt_terms = set(_normalize_text(excerpt).split())
    if not claim_terms:
        return 0.0
    return len(claim_terms & excerpt_terms) / len(claim_terms)


def _numbers(text: str) -> set[str]:
    import re

    return set(re.findall(r"\b\d+(?:\.\d+)?%?\b", _normalize_text(text)))


def _has_negation(text: str) -> bool:
    text = _normalize_text(text)
    negation_terms = (
        "does not",
        "do not",
        "cannot",
        "can not",
        "is not",
        "are not",
        "no ",
        "never",
        "fails",
        "unable",
    )
    return any(term in text for term in negation_terms)


def _conflicting_numbers(claim: str, excerpt: str) -> bool:
    claim_numbers = _numbers(claim)
    excerpt_numbers = _numbers(excerpt)
    if not claim_numbers or not excerpt_numbers:
        return False
    return claim_numbers != excerpt_numbers


def _conflicting_units(claim: str, excerpt: str) -> bool:
    import re

    claim_units = set(
        re.findall(
            r"\b\d+(?:\.\d+)?\s*(percent|%|years?|months?|days?|mw|gw|km|kilometers?|miles?)\b",
            _normalize_text(claim),
        )
    )
    excerpt_units = set(
        re.findall(
            r"\b\d+(?:\.\d+)?\s*(percent|%|years?|months?|days?|mw|gw|km|kilometers?|miles?)\b",
            _normalize_text(excerpt),
        )
    )
    return bool(claim_units and excerpt_units and claim_units != excerpt_units)


def _dates(text: str) -> set[str]:
    import re

    return set(re.findall(r"\b(?:19|20)\d{2}\b", _normalize_text(text)))


def _contradiction_between(claim: str, excerpt: str) -> str | None:
    normalized_claim = _normalize_text(claim)
    normalized_excerpt = _normalize_text(excerpt)

    if _has_negation(normalized_claim) != _has_negation(normalized_excerpt):
        return "contradiction"
    if _conflicting_numbers(normalized_claim, normalized_excerpt):
        return "contradiction"
    if _conflicting_units(normalized_claim, normalized_excerpt):
        return "contradiction"
    claim_dates = _dates(normalized_claim)
    excerpt_dates = _dates(normalized_excerpt)
    if claim_dates and excerpt_dates and claim_dates != excerpt_dates:
        return "contradiction"

    positive_commercial = (
        "available",
        "commercial",
        "deployed",
        "production",
    )
    negative_commercial = (
        "experimental",
        "prototype",
        "research stage",
        "not commercially",
        "not available",
    )
    if any(term in normalized_claim for term in positive_commercial) and any(
        term in normalized_excerpt for term in negative_commercial
    ):
        return "contradiction"
    if any(term in normalized_excerpt for term in positive_commercial) and any(
        term in normalized_claim for term in negative_commercial
    ):
        return "contradiction"

    causal_claim = any(
        term in normalized_claim
        for term in ("causes", "caused", "prevents", "reduces", "increases")
    )
    weak_evidence = any(
        term in normalized_excerpt
        for term in (
            "associated",
            "correlation",
            "may ",
            "unclear",
            "unknown",
            "insufficient evidence",
        )
    )
    if causal_claim and weak_evidence:
        return "insufficient"
    return None


def validate_evidence(
    claim: Claim,
    sources: list[Source],
) -> Claim:
    """Validate URL and exact excerpt provenance, preserving uncertain claims."""
    if not claim.claim.strip():
        return Claim(
            claim=claim.claim,
            status="insufficient_evidence",
            source_urls=[],
            evidence_excerpt="",
            source_title="",
            rationale="The claim text was missing.",
        )

    if not claim.source_urls:
        return claim.model_copy(
            update={
                "status": "insufficient_evidence",
                "evidence_excerpt": "",
                "source_title": "",
                "rationale": "No source URL was provided with the evidence.",
            }
        )

    valid_urls = []
    for url in claim.source_urls:
        source = _source_for_url(sources, url)
        if source is None:
            continue
        valid_urls.append(url)

    if not valid_urls:
        return claim.model_copy(
            update={
                "status": "insufficient_evidence",
                "source_urls": [],
                "evidence_excerpt": "",
                "source_title": "",
                "rationale": "The cited URL was not retrieved in this research run.",
            }
        )

    excerpt = claim.evidence_excerpt.strip()
    if not excerpt:
        return claim.model_copy(
            update={
                "status": "insufficient_evidence",
                "source_urls": valid_urls,
                "evidence_excerpt": "",
                "rationale": "No supporting evidence excerpt was supplied.",
            }
        )

    normalized_excerpt = _normalize_text(excerpt)
    supporting_sources: list[Source] = []
    conflicting_sources: list[Source] = []
    for url in valid_urls:
        source = _source_for_url(sources, url)
        if source is None or not source.snippet.strip():
            continue
        source_excerpt = _normalize_text(source.snippet)
        classification = _contradiction_between(claim.claim, source_excerpt)
        overlap = _claim_excerpt_overlap(claim.claim, source_excerpt)
        if classification == "contradiction":
            conflicting_sources.append(source)
        elif classification is None and overlap >= 0.6:
            supporting_sources.append(source)

    if supporting_sources and conflicting_sources:
        return claim.model_copy(
            update={
                "status": "insufficient_evidence",
                "source_urls": valid_urls,
                "source_title": "",
                "evidence_excerpt": "",
                "rationale": (
                    "Retrieved sources conflict; the claim cannot be verified "
                    "without an independent conflict resolution."
                ),
            }
        )

    for url in valid_urls:
        source = _source_for_url(sources, url)
        if source is None:
            continue
        source_text = _normalize_text(source.snippet)
        if (
            normalized_excerpt
            and normalized_excerpt in source_text
            and claim.status in {"verified", "contradicted"}
        ):
            classification = _contradiction_between(claim.claim, excerpt)
            if classification == "contradiction":
                return claim.model_copy(
                    update={
                        "status": "contradicted",
                        "source_urls": [url],
                        "evidence_excerpt": excerpt,
                        "source_title": source.title,
                        "rationale": (
                            "The exact excerpt directly conflicts with the claim "
                            "through negation, values, dates, units, or availability."
                        ),
                    }
                )
            if classification == "insufficient":
                return claim.model_copy(
                    update={
                        "status": "insufficient_evidence",
                        "source_urls": [url],
                        "evidence_excerpt": excerpt,
                        "source_title": source.title,
                        "rationale": (
                            "The excerpt does not establish the claim strongly enough "
                            "and uses merely associative or uncertain language."
                        ),
                    }
                )
            if claim.status in {"verified", "contradicted"} and _claim_excerpt_overlap(
                claim.claim, excerpt
            ) < (0.6 if claim.status == "verified" else 0.4):
                return claim.model_copy(
                    update={
                        "status": "insufficient_evidence",
                        "source_urls": [url],
                        "source_title": source.title,
                        "rationale": (
                            "The exact excerpt exists, but it is not clearly "
                            "semantically aligned with the claim."
                        ),
                    }
                )
            return claim.model_copy(
                update={
                    "source_urls": [url],
                    "source_title": source.title,
                }
            )

    return claim.model_copy(
        update={
            "status": "insufficient_evidence",
            "source_urls": valid_urls,
            "evidence_excerpt": "",
            "rationale": (
                "The supplied evidence excerpt could not be matched exactly "
                "to retrieved source text."
            ),
        }
    )


def verify(query: str, analysis: object, sources: list[Source]) -> VerificationOutput:
    evidence = "\n\n".join(
        f"URL: {source.url}\nTITLE: {source.title}\nSNIPPET: {source.snippet}"
        for source in sources
    )
    settings = get_settings()
    if settings.groq_api_key:
        try:
            result = invoke_structured(
                "Verify each claim only against the supplied evidence snippets. "
                "Never quote text unless it appears exactly in retrieved source text. "
                "Only status='verified' or 'contradicted' when evidence_excerpt is "
                "an exact contiguous substring of a retrieved snippet. When the "
                "source text does not clearly support or contradict the claim, use "
                "insufficient_evidence. Do not invent URLs or quotations.",
                f"Research query: {query}\nAnalysis: {analysis.model_dump_json()}\n\nEvidence:\n{evidence}",
                VerificationOutput,
                stage="verification",
            )
        except Exception as exc:  # noqa: BLE001
            reason = (
                "invalid_provider_response"
                if exception_category(exc) == "invalid_response"
                else "provider_request_failed"
            )
            record_provider_fallback(
                provider="groq",
                operation="structured_llm_invocation",
                stage="verification",
                reason=reason,
            )
            result = VerificationOutput(
                claims=[
                    Claim(
                        claim=finding.summary,
                        status="insufficient_evidence",
                        source_urls=[],
                        evidence_excerpt="",
                        source_title="",
                        rationale="Groq verification was unavailable or malformed.",
                    )
                    for finding in getattr(analysis, "key_findings", [])
                ],
                unsupported_count=0,
                contradiction_count=0,
                needs_additional_research=bool(sources),
                additional_queries=[f"{query} supporting evidence"] if sources else [],
            )
        validated_claims = [
            validate_evidence(claim, sources) for claim in result.claims
        ]
        unsupported = sum(
            claim.status in {"unsupported", "insufficient_evidence"}
            for claim in validated_claims
        )
        contradiction_count = sum(
            claim.status == "contradicted" for claim in validated_claims
        )
        return VerificationOutput(
            claims=validated_claims,
            unsupported_count=unsupported,
            contradiction_count=contradiction_count,
            needs_additional_research=(unsupported > 0 and bool(sources)),
            additional_queries=[f"{query} official evidence"]
            if unsupported > 0
            else [],
        )
    else:
        record_skipped_provider_fallback(
            provider="groq",
            operation="structured_llm_invocation",
            stage="verification",
            max_attempts=3 * (settings.groq_max_retries + 1),
            reason="credential_unconfigured",
        )
    source_urls = {source.url for source in sources}
    claims = []
    for finding in getattr(analysis, "key_findings", [])[:10]:
        associated = [url for url in finding.evidence if url in source_urls]
        if not associated:
            claims.append(
                Claim(
                    claim=finding.summary,
                    status="insufficient_evidence",
                    source_urls=[],
                    evidence_excerpt="",
                    source_title="",
                    rationale="No source URL or source text was associated.",
                )
            )
            continue
        source = _source_for_url(sources, associated[0])
        excerpt = source.snippet.strip() if source and source.snippet.strip() else ""
        if not excerpt:
            claims.append(
                Claim(
                    claim=finding.summary,
                    status="insufficient_evidence",
                    source_urls=associated,
                    evidence_excerpt="",
                    source_title=source.title if source else "",
                    rationale="The retrieved source has no usable snippet text.",
                )
            )
            continue
        claims.append(
            Claim(
                claim=finding.summary,
                status="verified",
                source_urls=associated,
                evidence_excerpt=excerpt,
                source_title=source.title if source else "",
                rationale="The finding is associated with exact text retrieved from this source.",
            )
        )
    claims = [validate_evidence(claim, sources) for claim in claims]
    unsupported = sum(
        claim.status in {"unsupported", "insufficient_evidence"} for claim in claims
    )
    return VerificationOutput(
        claims=claims,
        unsupported_count=unsupported,
        contradiction_count=sum(claim.status == "contradicted" for claim in claims),
        needs_additional_research=unsupported > 0 and len(sources) < 3,
        additional_queries=[f"{query} official evidence"]
        if unsupported and len(sources) < 3
        else [],
    )
