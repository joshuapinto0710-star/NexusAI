import re
from collections import Counter

from graph.state import AnalysisOutput, Claim, ReportOutput, VerificationOutput
from tools.retrieval import canonicalize_url
from tools.search import Source, source_evidence_text

MAX_EXECUTIVE_SUMMARY_WORDS = 100
MAX_KEY_FINDINGS = 5
MAX_FINDING_WORDS = 28
MAX_EXCERPT_PREVIEW_WORDS = 20

_DIMENSIONS = (
    (
        "Retrieval mechanism",
        ("retriev", "index", "bm25", "embedding", "vector", "lexical"),
    ),
    ("Accuracy", ("accur", "precision", "recall", "faithful", "hallucin")),
    ("Relevance", ("relevan", "context", "intent", "semantic")),
    ("Freshness", ("fresh", "current", "up-to-date", "update", "indexing")),
    ("Explainability", ("explain", "trace", "citation", "transparen", "source")),
    ("Response speed", ("speed", "latency", "fast", "slow", "response time")),
    ("Advantages", ("advantage", "strength", "benefit", "supports", "combines")),
    ("Limitations", ("limitation", "challenge", "risk", "cost", "constraint")),
    (
        "Appropriate use cases",
        ("use case", "application", "suitable", "choose", "enterprise"),
    ),
)


def validate_report_citations(
    report: ReportOutput,
    sources: list[Source],
    verification: object,
) -> ReportOutput:
    """Remove citations that cannot be tied to retrieved evidence."""
    retrieved_urls = {source.url for source in sources}
    validated_references = list(
        dict.fromkeys(url for url in report.references if url in retrieved_urls)
    )
    markdown_link = re.compile(r"\[([^\]]+)\]\((https?://[^)\s]+)\)")

    def replace_link(match: re.Match[str]) -> str:
        label, url = match.groups()
        return match.group(0) if url in retrieved_urls else label

    markdown = markdown_link.sub(replace_link, report.markdown)
    claims = getattr(verification, "claims", [])
    not_adjudicated = (
        getattr(verification, "execution_status", "completed") == "not_adjudicated"
        or getattr(verification, "failure_category", None) == "provider_error"
    )
    cleaned_lines = []
    for line in markdown.splitlines():
        unsupported_claim_line = any(
            claim.claim
            and claim.claim in line
            and claim.status in {"unsupported", "insufficient_evidence"}
            and claim.adjudication_status == "completed"
            and not not_adjudicated
            for claim in claims
        )
        if unsupported_claim_line:
            line = markdown_link.sub(lambda match: match.group(1), line)
        cleaned_lines.append(line)
    return report.model_copy(
        update={
            "references": validated_references,
            "markdown": "\n".join(cleaned_lines),
        }
    )


def _unique_sources(sources: list[Source]) -> list[Source]:
    unique: list[Source] = []
    seen: set[str] = set()
    for source in sources:
        key = canonicalize_url(source.url)
        if key and key not in seen:
            seen.add(key)
            unique.append(source)
    return unique


def _normalise(text: str) -> str:
    return " ".join(re.findall(r"[\w-]+", text.casefold()))


def _word_limit(text: str, limit: int) -> str:
    words = text.split()
    if len(words) <= limit:
        return " ".join(words)
    return " ".join(words[:limit]).rstrip(" ,;:") + "…"


def _title_from_query(query: str) -> str:
    clean = " ".join(query.split()).strip(" .?!")
    folded = clean.casefold()
    if "rag" in folded and "keyword" in folded:
        if "enterprise" in folded or "research" in folded:
            return "RAG vs. Keyword Search for Enterprise Research"
        return "RAG vs. Keyword Search"
    clean = re.sub(
        r"^(compare|explain|research|investigate)\s+", "", clean, flags=re.IGNORECASE
    )
    return _word_limit(clean, 9) or "Research Findings"


def _unique_claims(claims: list[Claim]) -> list[Claim]:
    output: list[Claim] = []
    index_by_key: dict[tuple[str, str, str], int] = {}
    for claim in claims:
        key = (
            _normalise(claim.claim),
            claim.status,
            claim.adjudication_status,
        )
        if key not in index_by_key:
            index_by_key[key] = len(output)
            output.append(claim)
            continue
        index = index_by_key[key]
        existing = output[index]
        output[index] = existing.model_copy(
            update={
                "source_urls": list(
                    dict.fromkeys([*existing.source_urls, *claim.source_urls])
                ),
                "evidence_excerpt": existing.evidence_excerpt or claim.evidence_excerpt,
                "rationale": existing.rationale or claim.rationale,
            }
        )
    return output


def _valid_urls(urls: list[str], sources_by_url: dict[str, Source]) -> list[str]:
    return list(dict.fromkeys(url for url in urls if url in sources_by_url))


def _citation_links(urls: list[str], source_numbers: dict[str, int]) -> str:
    return " ".join(
        f"[{source_numbers[url]}]({url})"
        for url in dict.fromkeys(urls)
        if url in source_numbers
    )


def _exact_excerpt(claim: Claim, sources_by_url: dict[str, Source]) -> str:
    if claim.status not in {"verified", "contradicted"}:
        return ""
    excerpt = claim.evidence_excerpt.strip()
    normalized_excerpt = " ".join(excerpt.split()).casefold()
    if not normalized_excerpt:
        return ""
    for url in _valid_urls(claim.source_urls, sources_by_url):
        snippet = " ".join(source_evidence_text(sources_by_url[url]).split()).casefold()
        if normalized_excerpt in snippet:
            return excerpt
    return ""


def _provider_failure_present(
    claims: list[Claim], execution_status: str = "completed"
) -> bool:
    if execution_status == "not_adjudicated":
        return True
    failure_words = ("unavailable", "failed", "malformed", "provider error")
    return any(
        ("provider" in claim.rationale.casefold())
        and any(word in claim.rationale.casefold() for word in failure_words)
        for claim in claims
    )


def _summary(
    analysis: AnalysisOutput,
    claims: list[Claim],
    execution_status: str = "completed",
    sources_by_url: dict[str, Source] | None = None,
) -> str:
    adjudicated_claims = [
        claim for claim in claims if claim.adjudication_status == "completed"
    ]
    not_adjudicated_count = len(claims) - len(adjudicated_claims)

    counts = Counter(claim.status for claim in adjudicated_claims)
    insufficient = counts["unsupported"] + counts["insufficient_evidence"]
    supported = [
        claim.claim
        for claim in claims
        if sources_by_url is not None and _has_verified_support(claim, sources_by_url)
    ]
    if not supported:
        if _provider_failure_present(claims, execution_status):
            return (
                "Verification provider failure prevented claim adjudication; this run "
                "established no evidence-backed conclusion. Claims remain unresolved, "
                "not proven false."
            )
        if counts["contradicted"]:
            return (
                "No claim was verified. Retrieved evidence contradicted "
                f"{counts['contradicted']} claim(s); the remaining claims are unresolved."
            )
        return (
            "No evidence-backed conclusion was established in this run. "
            f"{insufficient} claim(s) remain insufficiently evidenced; "
            f"{not_adjudicated_count} claim(s) were not adjudicated. "
            "Unadjudicated claims are unresolved, not proven false."
        )

    body = "Verified findings: " + "; ".join(supported)
    if insufficient:
        if not body.endswith((".", "!", "?")):
            body += "."
        body += (
            f" {insufficient} other claim(s) remain insufficiently evidenced and "
            "are not established conclusions."
        )
    if counts["contradicted"]:
        body += f" Retrieved evidence contradicted {counts['contradicted']} claim(s)."
    if not_adjudicated_count:
        body += (
            f" {not_adjudicated_count} claim(s) were not adjudicated "
            "and remain unresolved."
        )
    return _word_limit(body, MAX_EXECUTIVE_SUMMARY_WORDS)


def _has_verified_support(
    claim: Claim,
    sources_by_url: dict[str, Source],
) -> bool:
    return bool(
        claim.adjudication_status == "completed"
        and claim.status == "verified"
        and _valid_urls(claim.source_urls, sources_by_url)
        and _exact_excerpt(claim, sources_by_url)
    )


def _report_safe_claim(claim: Claim, sources_by_url: dict[str, Source]) -> Claim:
    if claim.adjudication_status == "not_adjudicated":
        return claim.model_copy(
            update={"source_urls": _valid_urls(claim.source_urls, sources_by_url)}
        )
    urls = _valid_urls(claim.source_urls, sources_by_url)
    if claim.status == "unsupported":
        return claim.model_copy(
            update={"status": "insufficient_evidence", "source_urls": urls}
        )
    if claim.status in {"verified", "contradicted"} and (
        not urls or not _exact_excerpt(claim, sources_by_url)
    ):
        return claim.model_copy(
            update={
                "status": "insufficient_evidence",
                "source_urls": urls,
                "evidence_excerpt": "",
                "rationale": (
                    "The report could not confirm an exact excerpt from a retrieved source."
                ),
            }
        )
    return claim.model_copy(update={"source_urls": urls})


def _side_mentions(text: str) -> tuple[bool, bool]:
    folded = text.casefold()
    keyword = any(
        word in folded for word in ("keyword", "lexical", "traditional search")
    )
    rag = any(
        word in folded for word in ("rag", "retrieval-augmented", "retrieval augmented")
    )
    return keyword, rag


def _requests_retrieval_comparison(query: str) -> bool:
    """Return whether the research question explicitly compares RAG and keyword search."""
    folded = query.casefold()
    comparison_intent = re.search(
        r"\b(?:compare|comparison|versus|vs\.?|differences?|between)\b",
        folded,
    )
    keyword_match, rag_match = _side_mentions(query)
    return bool(comparison_intent and keyword_match and rag_match)


def _comparison_table(
    claims: list[Claim],
    sources_by_url: dict[str, Source],
    source_numbers: dict[str, int],
    already_used: set[tuple[str, str]],
    execution_status: str = "completed",
) -> tuple[str, set[tuple[str, str]]]:
    rows = ["| Dimension | Keyword Search | RAG |", "|---|---|---|"]
    used: set[tuple[str, str]] = set()
    for dimension, keywords in _DIMENSIONS:
        if execution_status == "not_adjudicated":
            unavailable = "Not adjudicated — verification unavailable"
            rows.append(f"| {dimension} | {unavailable} | {unavailable} |")
            continue
        keyword_cell = "Insufficient evidence"
        rag_cell = "Insufficient evidence"
        for claim in claims:
            key = (_normalise(claim.claim), claim.status)
            if (
                key in already_used
                or key in used
                or not _has_verified_support(claim, sources_by_url)
            ):
                continue
            folded = claim.claim.casefold()
            if not any(keyword in folded for keyword in keywords):
                continue
            keyword_match, rag_match = _side_mentions(claim.claim)
            if not keyword_match and not rag_match:
                continue
            text = _word_limit(claim.claim, MAX_FINDING_WORDS)
            links = _citation_links(
                _valid_urls(claim.source_urls, sources_by_url), source_numbers
            )
            value = f"{text} {links}".strip()
            if keyword_match:
                keyword_cell = value
            if rag_match:
                rag_cell = value
            used.add(key)
            break
        if (
            keyword_cell == "Insufficient evidence"
            or rag_cell == "Insufficient evidence"
        ):
            for claim in claims:
                if (
                    claim.adjudication_status != "completed"
                    or claim.status != "contradicted"
                    or not _exact_excerpt(claim, sources_by_url)
                ):
                    continue
                folded = claim.claim.casefold()
                if not any(keyword in folded for keyword in keywords):
                    continue
                keyword_match, rag_match = _side_mentions(claim.claim)
                links = _citation_links(
                    _valid_urls(claim.source_urls, sources_by_url), source_numbers
                )
                if keyword_match and keyword_cell == "Insufficient evidence":
                    keyword_cell = f"Contradicted evidence {links}".strip()
                if rag_match and rag_cell == "Insufficient evidence":
                    rag_cell = f"Contradicted evidence {links}".strip()
                if (
                    keyword_cell != "Insufficient evidence"
                    and rag_cell != "Insufficient evidence"
                ):
                    break
        rows.append(f"| {dimension} | {keyword_cell} | {rag_cell} |")
    return "\n".join(rows), used


def _recommendations(
    claims: list[Claim],
    sources_by_url: dict[str, Source],
    source_numbers: dict[str, int],
    execution_status: str = "completed",
) -> tuple[str, set[tuple[str, str]]]:
    options = (
        ("Keyword search", ("keyword", "lexical")),
        ("RAG", ("rag", "retrieval-augmented", "retrieval augmented")),
        ("Hybrid retrieval", ("hybrid", "combined retrieval")),
    )
    used: set[tuple[str, str]] = set()
    lines = []
    if execution_status == "not_adjudicated":
        explanation = (
            "Recommendations are not adjudicated because verification did not complete; "
            "review the retrieved sources before choosing an approach."
        )
        return (
            explanation,
            used,
        )
    for label, markers in options:
        selected = next(
            (
                claim
                for claim in claims
                if _has_verified_support(claim, sources_by_url)
                and (_normalise(claim.claim), claim.status) not in used
                and any(marker in claim.claim.casefold() for marker in markers)
                and re.search(
                    r"\b(should|choose|recommend|use|suitable|appropriate)\b",
                    claim.claim,
                    re.IGNORECASE,
                )
            ),
            None,
        )
        if selected is None:
            lines.append(
                f"- **{label}:** Insufficient verified evidence to recommend this option from this run."
            )
            continue
        key = (_normalise(selected.claim), selected.status)
        used.add(key)
        links = _citation_links(
            _valid_urls(selected.source_urls, sources_by_url), source_numbers
        )
        lines.append(
            f"- **{label} (interpretation):** {_word_limit(selected.claim, MAX_FINDING_WORDS)} {links}".strip()
        )
    return "\n".join(lines), used


def _finding_lines(
    analysis: AnalysisOutput,
    claims: list[Claim],
    sources_by_url: dict[str, Source],
    source_numbers: dict[str, int],
    already_used: set[tuple[str, str]],
    not_adjudicated: bool = False,
) -> tuple[str, set[tuple[str, str]]]:
    lines = []
    seen = set()
    used = set(already_used)
    analysis_urls = {
        _normalise(finding.summary): _valid_urls(finding.evidence, sources_by_url)
        for finding in analysis.key_findings
    }
    for claim in claims:
        key = (_normalise(claim.claim), claim.status)
        if key in already_used or key in seen:
            continue
        seen.add(key)
        used.add(key)
        urls = _valid_urls(claim.source_urls, sources_by_url)
        if claim.status in {"unsupported", "insufficient_evidence"}:
            urls = list(dict.fromkeys([*urls, *analysis_urls.get(key[0], [])]))
        links = _citation_links(urls, source_numbers)
        status = (
            "NOT ADJUDICATED"
            if claim.adjudication_status == "not_adjudicated"
            else "INSUFFICIENT EVIDENCE"
            if claim.status == "insufficient_evidence"
            else claim.status.upper()
        )
        line = f"- **{status}:** {_word_limit(claim.claim, MAX_FINDING_WORDS)}"
        if links:
            label = (
                "Retrieved sources considered"
                if claim.status in {"unsupported", "insufficient_evidence"}
                else "Source"
            )
            line += f"\n  - {label}: {links}"
        excerpt = _exact_excerpt(claim, sources_by_url)
        if excerpt:
            line += f"\n  - Evidence preview: “{_word_limit(excerpt, MAX_EXCERPT_PREVIEW_WORDS)}”"
        if claim.rationale.strip():
            line += f"\n  - Rationale: {_word_limit(claim.rationale, 20)}"
        lines.append(line)
        if len(lines) == MAX_KEY_FINDINGS:
            break

    claim_texts = {_normalise(claim.claim) for claim in claims}
    for finding in analysis.key_findings:
        if len(lines) >= MAX_KEY_FINDINGS:
            break
        normalized = _normalise(finding.summary)
        if not normalized or normalized in claim_texts:
            continue
        source_links = _citation_links(
            _valid_urls(finding.evidence, sources_by_url), source_numbers
        )
        finding_status = (
            "NOT ADJUDICATED"
            if not_adjudicated
            else "INSUFFICIENT EVIDENCE (not verified)"
        )
        line = (
            f"- **{finding_status}:** {_word_limit(finding.summary, MAX_FINDING_WORDS)}"
        )
        if source_links:
            line += f" {source_links}"
        lines.append(line)
        if len(lines) == MAX_KEY_FINDINGS:
            break
    return (
        "\n".join(lines) or "No distinct claim-level findings were available.",
        used,
    )


def _evidence_counts(
    claims: list[Claim],
    execution_status: str = "completed",
) -> str:
    if execution_status == "not_adjudicated":
        return (
            f"**Verified:** 0 · **Contradicted:** 0 · "
            f"**Not adjudicated:** {len(claims)}"
        )

    adjudicated_claims = [
        claim for claim in claims if claim.adjudication_status == "completed"
    ]
    not_adjudicated_count = len(claims) - len(adjudicated_claims)

    counts = Counter(claim.status for claim in adjudicated_claims)
    insufficient = counts["unsupported"] + counts["insufficient_evidence"]

    return (
        f"**Verified:** {counts['verified']} · "
        f"**Contradicted:** {counts['contradicted']} · "
        f"**Insufficient evidence:** {insufficient} · "
        f"**Not adjudicated:** {not_adjudicated_count}"
    )


def _material_limitations(
    analysis: AnalysisOutput,
    verification: VerificationOutput,
    claims: list[Claim],
    sources: list[Source],
    stop_reason: str | None,
) -> str:
    provider_failure = (
        _provider_failure_present(claims, verification.execution_status)
        or verification.failure_category == "provider_error"
    )
    items = list(
        dict.fromkeys(item.strip() for item in analysis.limitations if item.strip())
    )
    if provider_failure:
        items = [
            f"Unadjudicated analysis limitation (not established): {item}"
            for item in items
        ]
        items.insert(
            0,
            "Verification provider failure prevented evidence adjudication; the fallback insufficiency labels are not factual contradictions.",
        )
    else:
        sources_by_url = {source.url: source for source in sources}
        verified_texts = {
            _normalise(claim.claim)
            for claim in claims
            if _has_verified_support(claim, sources_by_url)
        }
        items = [
            item
            if _normalise(item) in verified_texts
            else f"Analysis-stage limitation (not independently verified): {item}"
            for item in items
        ]
    if not provider_failure and any(
        claim.adjudication_status == "completed"
        and claim.status in {"unsupported", "insufficient_evidence"}
        for claim in claims
    ):
        items.append(
            "Some claims remain unsupported or inconclusive against the retrieved snippets."
        )
    if not sources:
        items.append("No retrieved sources were available.")
    if verification.needs_additional_research:
        items.append(
            "Verification requested additional research; no further evidence was established in this run."
        )
    if stop_reason and "no new sources" in stop_reason.casefold():
        items.append(
            "A follow-up search found no new sources; prior analysis and verification were retained."
        )
    return (
        "\n".join(f"- {_word_limit(item, 24)}" for item in dict.fromkeys(items[:4]))
        or "No material limitations were recorded."
    )


def generate_report(
    query: str,
    sources: list[Source],
    analysis: AnalysisOutput,
    verification: VerificationOutput,
    *,
    stop_reason: str | None = None,
) -> ReportOutput:
    """Build a concise report locally from validated workflow state."""
    unique_sources = _unique_sources(sources)
    sources_by_url = {source.url: source for source in unique_sources}
    source_numbers = {
        source.url: number for number, source in enumerate(unique_sources, 1)
    }

    # Determine whole-run adjudication status before preparing claims.
    execution_status = (
        "not_adjudicated"
        if verification.execution_status == "not_adjudicated"
        or verification.failure_category == "provider_error"
        else verification.execution_status
    )
    not_adjudicated = execution_status == "not_adjudicated"

    # A whole-run provider failure means none of its claims were adjudicated.
    claims = _unique_claims(
        [
            _report_safe_claim(
                claim.model_copy(update={"adjudication_status": "not_adjudicated"})
                if not_adjudicated
                else claim,
                sources_by_url,
            )
            for claim in verification.claims
        ]
    )

    recommendation_content, recommendation_claims = _recommendations(
        claims, sources_by_url, source_numbers, execution_status
    )

    comparison_requested = _requests_retrieval_comparison(query)
    comparison_claims: set[tuple[str, str]] = set()
    comparison_content = ""
    if comparison_requested:
        comparison_content, comparison_claims = _comparison_table(
            claims,
            sources_by_url,
            source_numbers,
            recommendation_claims,
            execution_status,
        )

    findings_content, finding_claims = _finding_lines(
        analysis,
        claims,
        sources_by_url,
        source_numbers,
        recommendation_claims | comparison_claims,
        not_adjudicated,
    )

    evidence_content = _evidence_counts(claims, execution_status)

    used_claims = recommendation_claims | comparison_claims | finding_claims

    remaining_claims = [
        claim
        for claim in claims
        if (_normalise(claim.claim), claim.status) not in used_claims
    ]

    if remaining_claims:
        claim_lines = []
        for claim in remaining_claims:
            label = (
                "NOT ADJUDICATED"
                if claim.adjudication_status == "not_adjudicated"
                else "INSUFFICIENT EVIDENCE"
                if claim.status == "insufficient_evidence"
                else claim.status.upper()
            )

            line = f"- **{label}:** {_word_limit(claim.claim, MAX_FINDING_WORDS)}"

            links = _citation_links(
                _valid_urls(claim.source_urls, sources_by_url),
                source_numbers,
            )

            if links:
                line += f" — Sources: {links}"

            if claim.rationale.strip():
                line += f" — {_word_limit(claim.rationale, 18)}"

            claim_lines.append(line)

        evidence_content += "\n\n" + "\n".join(claim_lines)

    if claims:
        evidence_content += (
            "\n\nFull claim-level records, rationales, excerpts, and links "
            "remain available in verification output."
        )

    if _provider_failure_present(claims, execution_status):
        evidence_content += (
            "\n\nVerification did not complete; these claims were not "
            "adjudicated and are not evidence of factual insufficiency."
        )

    bibliography = []
    for source, number in source_numbers.items():
        record = sources_by_url[source]
        title = record.title.strip()
        label = f"[{title}]({source})" if title else f"[{source}]({source})"
        bibliography.append(f"{number}. {label}")

    bibliography_content = (
        "\n".join(bibliography) or "No retrieved sources were available."
    )

    sections = [
        {
            "title": "Executive Summary",
            "content": _summary(analysis, claims, execution_status, sources_by_url),
        },
        *(
            [{"title": "Comparison", "content": comparison_content}]
            if comparison_requested
            else []
        ),
        {"title": "Key Findings", "content": findings_content},
        {"title": "Recommendations", "content": recommendation_content},
        {"title": "Evidence and Verification", "content": evidence_content},
        {"title": "Bibliography", "content": bibliography_content},
        {
            "title": "Limitations",
            "content": _material_limitations(
                analysis,
                verification,
                claims,
                unique_sources,
                stop_reason,
            ),
        },
    ]

    markdown = f"# {_title_from_query(query)}\n\n" + "\n\n".join(
        f"## {section['title']}\n{section['content']}" for section in sections
    )

    report = ReportOutput(
        title=_title_from_query(query),
        executive_summary=_summary(analysis, claims, execution_status, sources_by_url),
        sections=sections,
        limitations=[
            line[2:]
            for line in sections[-1]["content"].splitlines()
            if line.startswith("- ")
        ],
        unresolved_questions=list(dict.fromkeys(verification.additional_queries)),
        references=[source.url for source in unique_sources],
        markdown=markdown,
    )

    return validate_report_citations(report, unique_sources, verification)
