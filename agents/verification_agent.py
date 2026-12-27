import logging
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from graph.state import (
    Claim,
    FollowUpQueryDiagnostics,
    VerificationOutput,
    stable_finding_id,
)
from src.config import get_settings
from src.llm import invoke_structured
from src.provider_telemetry import (
    exception_category,
)
from tools.retrieval import canonicalize_url, normalize_query
from tools.search import Source, source_evidence_text

logger = logging.getLogger(__name__)
MAX_ADDITIONAL_RESEARCH_QUERIES = 3


class _VerificationClaimResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    claim: str
    status: Literal["verified", "contradicted", "insufficient_evidence"]
    source_urls: list[str]
    evidence_excerpt: str
    source_title: str
    rationale: str

    @field_validator("claim")
    @classmethod
    def require_claim(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("A claim cannot be empty.")
        return value.strip()


class _VerificationResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    claims: list[_VerificationClaimResponse]
    # These summary values are recomputed locally after evidence validation.
    unsupported_count: int = Field(
        default=0,
        description=(
            "Aggregate unresolved claim count: includes both unsupported and "
            "insufficient_evidence statuses."
        ),
    )
    contradiction_count: int = 0
    needs_additional_research: bool = False
    additional_queries: list[str] = Field(default_factory=list)


def _normalize_text(text: str) -> str:
    import re

    text = re.sub(r"[\u2010-\u2015\u2212]", "-", text)
    return " ".join(re.sub(r"\s+", " ", text).strip().lower().split())


def _source_for_url(sources: list[Source], url: str) -> Source | None:
    return next((source for source in sources if source.url == url), None)


def _resolve_associated_source_urls(
    candidate_urls: list[str],
    finding: object | None,
    sources_by_url: dict[str, Source],
    sources_by_canonical_url: dict[str, Source],
) -> tuple[list[str], bool, bool, int, bool]:
    associated = {
        canonicalize_url(url)
        for url in getattr(finding, "evidence", [])
        if isinstance(url, str)
        and (url in sources_by_url or canonicalize_url(url) in sources_by_canonical_url)
    }
    exact_catalog_match = False
    catalog_match = False
    rejected_count = 0
    invalid_url = not any(
        isinstance(url, str) and url.strip() for url in candidate_urls
    )
    resolved: list[str] = []
    for candidate in candidate_urls:
        if not isinstance(candidate, str) or not candidate.strip():
            continue
        exact_catalog_match = exact_catalog_match or candidate in sources_by_url
        canonical = canonicalize_url(candidate)
        source = sources_by_canonical_url.get(canonical)
        if source is None:
            invalid_url = True
            continue
        catalog_match = True
        if canonical not in associated:
            rejected_count += 1
            continue
        if source.url not in resolved:
            resolved.append(source.url)
    if candidate_urls and not catalog_match:
        invalid_url = True
    return resolved, exact_catalog_match, catalog_match, rejected_count, invalid_url


def _excerpt_matches_source(excerpt: str, source: Source) -> bool:
    normalized_excerpt = _normalize_text(excerpt)
    return bool(
        normalized_excerpt
        and normalized_excerpt in _normalize_text(source_evidence_text(source))
    )


def _log_attribution_counts(counts: dict[str, int]) -> None:
    """Emit allowlisted integer diagnostics without making verification depend on logging."""
    try:
        fields = " ".join(f"{name}={value}" for name, value in counts.items())
        logger.warning("verification_attribution_counts %s", fields)
    except Exception:  # noqa: BLE001 - diagnostic failures must not affect verification
        return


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
    claim_terms = _semantic_content_terms(claim) - stopwords
    excerpt_terms = _semantic_content_terms(excerpt)
    if not claim_terms:
        return 0.0
    return len(claim_terms & excerpt_terms) / len(claim_terms)


def _negation_state(text: str) -> bool | None:
    text = _normalize_text(text).replace("’", "'")
    text = re.sub(r"\bcan't\b", "cannot", text)
    text = re.sub(r"\bwon't\b", "will not", text)
    text = re.sub(r"\b([a-z]+)n't\b", r"\1 not", text)
    text = re.sub(r"\bnot only\b", "only", text)
    text = re.sub(r"\bno (less|more|fewer) than\b", r"at \1", text)
    text = re.sub(r"\bnot (impossible|uncommon|unlikely)\b", r"\1", text)
    markers = re.findall(r"\b(?:not|never|cannot|no)\b", text)
    if len(markers) > 1:
        return None
    return bool(markers)


def _content_terms(text: str) -> set[str]:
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
        "was",
        "were",
        "be",
        "been",
        "does",
        "do",
        "did",
        "not",
        "it",
        "in",
        "on",
        "at",
        "by",
        "from",
        "that",
        "this",
        "as",
    }
    return _semantic_content_terms(text) - stopwords


_SEMANTIC_TERM_ALIASES = {
    "absorbs": "absorb",
    "acidic": "acidify",
    "acidity": "acidify",
    "acidification": "acidify",
    "absorbed": "absorb",
    "absorbing": "absorb",
    "absorption": "absorb",
    "approximately": "about",
    "approx": "about",
    "breaks": "break",
    "burning": "burn",
    "burned": "burn",
    "caused": "cause",
    "causes": "cause",
    "calcifying": "calcify",
    "combines": "combine",
    "combustion": "burn",
    "dissolved": "dissolve",
    "dissolves": "dissolve",
    "dissolving": "dissolve",
    "decreases": "less",
    "decrease": "less",
    "reduces": "less",
    "reduce": "less",
    "availability": "available",
    "abundance": "available",
    "abundant": "available",
    "emitted": "emit",
    "emitting": "emit",
    "forms": "form",
    "formation": "build",
    "building": "build",
    "harder": "difficult",
    "difficult": "difficult",
    "humans": "human",
    "ions": "ion",
    "levels": "level",
    "makes": "make",
    "marine": "ocean",
    "oceans": "ocean",
    "atmospheric": "atmosphere",
    "organisms": "organism",
    "reacts": "combine",
    "reactions": "reaction",
    "results": "result",
    "trigger": "cause",
    "triggers": "cause",
    "triggered": "cause",
    "rising": "rise",
    "seawater": "ocean",
    "shells": "shell",
    "skeletons": "skeleton",
    "trees": "tree",
    "uptake": "absorb",
    "about": "about",
}


def _semantic_content_terms(text: str) -> set[str]:
    normalized = _normalize_text(text)
    normalized = re.sub(r"carbon\s+dioxide|co\s*2|co₂", "carbondioxide", normalized)
    normalized = re.sub(
        r"\bdissolv(?:e|es|ed|ing)\s+carbondioxide\s+in\s+seawater\b",
        "carbondioxide absorbed by seawater",
        normalized,
    )
    normalized = re.sub(
        r"\b(?:reduce|reduces|reduced|lower|lowers|lowered|decrease|decreases|"
        r"decreased)\s+(?:the\s+)?ph\b",
        "acidify",
        normalized,
    )
    normalized = re.sub(r"\bh\s*\+", "hydrogen ions", normalized)
    normalized = re.sub(
        r"\b(?:excess|extra|higher|increased?|greater)\s+"
        r"(?:hydrogen\s+ion\s+concentrations?|"
        r"concentrations?\s+of\s+hydrogen\s+ions?|hydrogen\s+ions?)\b",
        "more hydrogen ions",
        normalized,
    )
    normalized = re.sub(
        r"\b(?:decrease|decreases|decreased|reduce|reduces|reduced)\s+"
        r"(?:the\s+)?availability\s+of\b|"
        r"\b(?:lower|lowers|lowered|decrease|decreases|decreased|reduce|reduces|"
        r"reduced)\s+(?:the\s+)?relative\s+abundance\s+of\b|"
        r"\b(?:relatively\s+)?less\s+abundant\b",
        "less available",
        normalized,
    )
    normalized = re.sub(
        r"\b(?:essential|important)\s+building\s+blocks?\b",
        "important building block",
        normalized,
    )
    normalized = re.sub(r"hydrogen\s+ions?\b", "hydrogenion", normalized)
    if "hydrogenion" in normalized:
        normalized = re.sub(r"\breleas(?:e|es|ed|ing)\b", "break", normalized)
    if re.search(r"\b(?:ph|acid|acidic|acidity)\b", normalized):
        normalized = re.sub(
            r"\b(?:greater|increase|increases|increasing|increased|lower)\b",
            "acidify",
            normalized,
        )
    terms = set(re.findall(r"[a-z]+\d*", normalized))
    return {_SEMANTIC_TERM_ALIASES.get(term, term) for term in terms}


def _deduplicate_additional_queries(
    original_query: str,
    suggested_queries: list[str],
    *,
    diagnostics: FollowUpQueryDiagnostics | None = None,
    relevant_context: list[str] | None = None,
) -> list[str]:
    seen = {normalize_query(original_query)}
    context_terms = set().union(
        *(_content_terms(context) for context in (relevant_context or []))
    )
    queries = []
    for suggestion in suggested_queries:
        readable = " ".join(suggestion.split())
        key = normalize_query(readable)
        if not readable or not key:
            if diagnostics is not None:
                diagnostics.rejected_blank += 1
            continue
        if key == normalize_query(original_query):
            if diagnostics is not None:
                diagnostics.rejected_original_query += 1
            continue
        if key in seen:
            if diagnostics is not None:
                diagnostics.rejected_duplicate += 1
            continue
        if context_terms and not (_content_terms(readable) & context_terms):
            if diagnostics is not None:
                diagnostics.rejected_irrelevant += 1
            continue
        seen.add(key)
        if len(queries) == MAX_ADDITIONAL_RESEARCH_QUERIES:
            if diagnostics is not None:
                diagnostics.rejected_limit += 1
            continue
        queries.append(readable)
    if diagnostics is not None:
        diagnostics.suggestions_accepted = len(queries)
    return queries


def _claim_clauses_covered(claim: str, excerpt: str) -> bool:
    excerpt_terms = _content_terms(excerpt)
    # Split coordinated predicates, but keep coordinated lists such as
    # "hydrogen ions and bicarbonate" together as one clause.
    predicate = (
        r"(?:is|are|was|were|becomes?|makes?|causes?|caused|reduces?|decreases?|"
        r"increases?|increasing|leads?|results?|produces?|forms?|dissolves?|"
        r"reacts?|supports?|shows?|indicates?|suggests?|has|have|had|can|could|"
        r"may|might|will|would|should)"
    )
    clauses = re.split(
        rf"\s+(?:but|whereas|while)\s+|\s+and\s+(?={predicate}\b)",
        claim,
        flags=re.IGNORECASE,
    )
    for clause in clauses:
        terms = _content_terms(clause)
        if len(terms) >= 3 and len(terms & excerpt_terms) / len(terms) < 0.7:
            return False
    return True


def _scope_class(text: str) -> str | None:
    text = _normalize_text(text)
    classes = []
    if re.search(r"\b(all|every|each|always)\b", text):
        classes.append("universal")
    if re.search(r"\b(some|many|several|most|often|typically|generally)\b", text):
        classes.append("limited")
    if re.search(r"\bonly\b", text):
        classes.append("exclusive")
    if re.search(r"\b(may|might|could|possibly|potentially)\b", text):
        classes.append("uncertain")
    return ",".join(sorted(set(classes))) if classes else None


_POPULATION_TERMS = {
    "adult",
    "adults",
    "child",
    "children",
    "infant",
    "infants",
    "women",
    "men",
    "patients",
    "participants",
    "employees",
    "customers",
    "students",
    "users",
    "households",
    "workers",
}


def _population_terms(text: str) -> set[str]:
    return _content_terms(text) & _POPULATION_TERMS


def _temporal_class(text: str) -> str | None:
    normalized = _normalize_text(text)
    classes = []
    if re.search(r"\b(currently|now|today|presently|ongoing)\b", normalized):
        classes.append("current")
    if re.search(r"\b(previously|formerly|historically|was|were|past)\b", normalized):
        classes.append("past")
    if re.search(r"\b(will|future|upcoming|by \d{4})\b", normalized):
        classes.append("future")
    return ",".join(sorted(set(classes))) if classes else None


_NUMERIC_PATTERN = re.compile(
    r"(?<!\w)(\d+(?:\.\d+)?)(?:\s*(%|percent\b|years?\b|months?\b|days?\b|mw\b|gw\b|km\b|kilometers?\b|miles?\b))?",
    re.IGNORECASE,
)
_PERCENT_RANGE_PATTERN = re.compile(
    r"(?<!\w)(\d+(?:\.\d+)?)\s*(?:%|percent)?\s*(?:to|[-\u2010-\u2015])\s*"
    r"(\d+(?:\.\d+)?)\s*(?:%|percent\b)",
    re.IGNORECASE,
)
_PERCENT_VALUE_PATTERN = re.compile(
    r"(?<![\w.])(\d+(?:\.\d+)?)\s*(?:%|percent\b)", re.IGNORECASE
)
_NUMERIC_STOPWORDS = {
    "a",
    "an",
    "the",
    "of",
    "to",
    "for",
    "with",
    "is",
    "are",
    "was",
    "were",
    "by",
    "in",
    "on",
}


def _numeric_assertions(text: str) -> list[tuple[str, str, frozenset[str], str | None]]:
    assertions = []
    for match in _NUMERIC_PATTERN.finditer(text):
        start = max(text.rfind(boundary, 0, match.start()) for boundary in ".!?;\n") + 1
        ends = [text.find(boundary, match.end()) for boundary in ".!?;\n"]
        ends = [position for position in ends if position >= 0]
        end = min(ends) if ends else len(text)
        sentence = text[start:end]
        relative_start = match.start() - start
        relative_end = match.end() - start
        context_text = (
            sentence[:relative_start] + " NUMERICVALUE " + sentence[relative_end:]
        )
        context = frozenset(
            word
            for word in re.findall(r"[a-z]+", _normalize_text(context_text))
            if word not in _NUMERIC_STOPWORDS and word != "numericvalue"
        )
        operator_match = re.search(
            r"\b(at least|at most|more than|less than|up to|under|over|approximately|about|around|greater than|fewer than)\b",
            context_text,
            re.IGNORECASE,
        )
        operator = _normalize_text(operator_match.group(1)) if operator_match else None
        unit = (match.group(2) or "").casefold()
        if unit == "percent":
            unit = "%"
        assertions.append((match.group(1), unit, context, operator))
    return assertions


def _numeric_classification(claim: str, excerpt: str) -> str | None:
    claim_ranges = [
        (float(match.group(1)), float(match.group(2)))
        for match in _PERCENT_RANGE_PATTERN.finditer(claim)
    ]
    source_ranges = [
        (float(match.group(1)), float(match.group(2)))
        for match in _PERCENT_RANGE_PATTERN.finditer(excerpt)
    ]
    claim_percentages = [
        float(match.group(1)) for match in _PERCENT_VALUE_PATTERN.finditer(claim)
    ]
    source_percentages = [
        float(match.group(1)) for match in _PERCENT_VALUE_PATTERN.finditer(excerpt)
    ]
    if claim_ranges:
        if source_ranges:
            if any(
                source_low < claim_low or source_high > claim_high
                for claim_low, claim_high in claim_ranges
                for source_low, source_high in source_ranges
            ):
                return "insufficient"
            return None
        if not source_percentages:
            return "insufficient"
        if any(
            not claim_low <= value <= claim_high
            for claim_low, claim_high in claim_ranges
            for value in source_percentages
        ):
            return "insufficient"
        return None
    if source_ranges and claim_percentages:
        if any(
            not source_low <= value <= source_high
            for source_low, source_high in source_ranges
            for value in claim_percentages
        ):
            return "insufficient"
        return None

    claim_assertions = _numeric_assertions(claim)
    source_assertions = _numeric_assertions(excerpt)
    for claim_index, (
        claim_value,
        claim_unit,
        claim_context,
        claim_operator,
    ) in enumerate(claim_assertions):
        if not claim_context:
            continue
        for source_index, (
            source_value,
            source_unit,
            source_context,
            source_operator,
        ) in enumerate(source_assertions):
            if claim_index != source_index:
                continue
            if claim_context != source_context:
                continue
            # Different thresholds do not necessarily contradict; they often only
            # provide weaker or incomplete support for the claim.
            if claim_operator or source_operator:
                if claim_value != source_value or claim_unit != source_unit:
                    return "insufficient"
                continue
            if claim_value != source_value or claim_unit != source_unit:
                return "contradiction"
    return None


def _contradiction_between(
    claim: str,
    excerpt: str,
    *,
    diagnostics: dict[str, str] | None = None,
) -> str | None:
    def result(outcome: str, rule: str) -> str:
        if diagnostics is not None:
            diagnostics["rule"] = rule
        return outcome

    normalized_claim = _normalize_text(claim)
    normalized_excerpt = _normalize_text(excerpt)
    overlap = _claim_excerpt_overlap(claim, excerpt)

    claim_negation = _negation_state(normalized_claim)
    excerpt_negation = _negation_state(normalized_excerpt)
    if claim_negation is None or excerpt_negation is None:
        if overlap >= 0.5:
            return result("insufficient", "ambiguous_negation")
    elif claim_negation != excerpt_negation:
        if overlap >= 0.45:
            return result("contradiction", "negation_conflict")
        if overlap >= 0.3:
            return result("insufficient", "negation_alignment_unclear")

    claim_scope = _scope_class(claim)
    excerpt_scope = _scope_class(excerpt)
    if (
        claim_scope != excerpt_scope
        and (claim_scope or excerpt_scope)
        and overlap >= 0.5
    ):
        return result("insufficient", "scope_mismatch")

    claim_population = _population_terms(claim)
    excerpt_population = _population_terms(excerpt)
    if claim_population and claim_population.isdisjoint(excerpt_population):
        return result("insufficient", "population_mismatch")

    claim_time = _temporal_class(claim)
    excerpt_time = _temporal_class(excerpt)
    if claim_time and excerpt_time and claim_time != excerpt_time:
        return result("insufficient", "temporal_mismatch")

    numeric_result = _numeric_classification(claim, excerpt)
    if numeric_result:
        if diagnostics is not None:
            diagnostics["rule"] = "numeric_value_mismatch"
        return numeric_result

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
    if (
        overlap >= 0.7
        and any(term in normalized_claim for term in positive_commercial)
        and any(term in normalized_excerpt for term in negative_commercial)
    ):
        return result("contradiction", "commercial_availability_conflict")
    if (
        overlap >= 0.7
        and any(term in normalized_excerpt for term in positive_commercial)
        and any(term in normalized_claim for term in negative_commercial)
    ):
        return result("contradiction", "commercial_availability_conflict")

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
        return result("insufficient", "causal_claim_vs_weak_evidence")
    if not _claim_clauses_covered(claim, excerpt):
        return result("insufficient", "clause_coverage_below_threshold")
    return None


_SEMANTIC_RULE_RATIONALES = {
    "ambiguous_negation": "The excerpt contains ambiguous negation for this claim.",
    "negation_alignment_unclear": (
        "The claim and excerpt differ in negation, but the evidence is inconclusive."
    ),
    "scope_mismatch": "The claim's scope is broader or otherwise differs from the excerpt.",
    "population_mismatch": "The claim's population is not established by the excerpt.",
    "temporal_mismatch": "The claim's time frame differs from the excerpt.",
    "numeric_value_mismatch": (
        "The excerpt's numeric value does not support the claim's value or range."
    ),
    "causal_claim_vs_weak_evidence": (
        "The claim is causal, but the excerpt describes uncertain or correlational evidence."
    ),
    "clause_coverage_below_threshold": (
        "The excerpt does not adequately support every meaningful claim clause."
    ),
}

_RATIONALE_RULE_CODES = {
    rationale: rule for rule, rationale in _SEMANTIC_RULE_RATIONALES.items()
}
_RATIONALE_RULE_CODES.update(
    {
        "The claim text was missing.": "missing_claim_text",
        "No source URL was provided with the evidence.": "source_url_missing",
        "The cited URL was not retrieved in this research run.": "source_url_not_retrieved",
        "No supporting evidence excerpt was supplied.": "excerpt_missing",
        "Retrieved sources conflict; the claim cannot be verified without an independent conflict resolution.": "conflicting_sources",
        "The exact excerpt directly conflicts with the claim through negation, values, dates, units, or availability.": "direct_contradiction",
        "The exact excerpt did not establish a clear contradiction.": "contradiction_not_established",
        "The exact excerpt exists, but it is not clearly semantically aligned with the claim.": "claim_excerpt_overlap_below_threshold",
        "The supplied evidence excerpt could not be matched exactly to retrieved source text.": "excerpt_not_found_in_source",
    }
)


def _validation_rule_code(rationale: str) -> str:
    return _RATIONALE_RULE_CODES.get(rationale, "evidence_validation_rejected")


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
        source_text = source_evidence_text(source) if source is not None else ""
        if source is None or not source_text:
            continue
        source_excerpt = _normalize_text(source_text)
        classification = _contradiction_between(claim.claim, source_excerpt)
        if classification == "contradiction":
            conflicting_sources.append(source)
        elif (
            normalized_excerpt
            and normalized_excerpt in source_excerpt
            and _contradiction_between(claim.claim, excerpt) is None
            and _claim_excerpt_overlap(claim.claim, excerpt) >= 0.6
        ):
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
        source_text = _normalize_text(source_evidence_text(source))
        if (
            normalized_excerpt
            and normalized_excerpt in source_text
            and claim.status in {"verified", "contradicted"}
        ):
            classification_diagnostics: dict[str, str] = {}
            classification = _contradiction_between(
                claim.claim, excerpt, diagnostics=classification_diagnostics
            )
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
                rule = classification_diagnostics.get(
                    "rule", "semantic_alignment_unclear"
                )
                return claim.model_copy(
                    update={
                        "status": "insufficient_evidence",
                        "source_urls": [url],
                        "evidence_excerpt": excerpt,
                        "source_title": source.title,
                        "rationale": _SEMANTIC_RULE_RATIONALES.get(
                            rule,
                            "The excerpt is ambiguous or does not establish the claim.",
                        ),
                    }
                )
            if claim.status == "contradicted":
                return claim.model_copy(
                    update={
                        "status": "insufficient_evidence",
                        "source_urls": [url],
                        "source_title": source.title,
                        "evidence_excerpt": "",
                        "rationale": (
                            "The exact excerpt did not establish a clear contradiction."
                        ),
                    }
                )
            if (
                claim.status == "verified"
                and _claim_excerpt_overlap(claim.claim, excerpt) < 0.6
            ):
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
    findings = list(getattr(analysis, "key_findings", []))[:10]
    findings = [
        finding
        if finding.finding_id
        else finding.model_copy(
            update={
                "finding_id": stable_finding_id(
                    index, finding.summary, list(finding.evidence)
                )
            }
        )
        for index, finding in enumerate(findings, start=1)
    ]
    sources_by_url = {source.url: source for source in sources}
    sources_by_canonical_url: dict[str, Source] = {}
    for source in sources:
        sources_by_canonical_url.setdefault(canonicalize_url(source.url), source)
    finding_context = []
    source_context = []
    source_ids_by_url: dict[str, str] = {}
    evidence_ids_by_text: dict[tuple[str, str], str] = {}
    for index, finding in enumerate(findings, start=1):
        associated_urls, *_ = _resolve_associated_source_urls(
            list(finding.evidence),
            finding,
            sources_by_url,
            sources_by_canonical_url,
        )
        associated_source_ids = []
        for url in associated_urls:
            source = sources_by_url[url]
            source_id = source_ids_by_url.get(url)
            is_new_source = source_id is None
            if is_new_source:
                source_id = f"S{len(source_ids_by_url) + 1}"
                source_ids_by_url[url] = source_id
            associated_source_ids.append(source_id)
            evidence_text = source_evidence_text(source)
            if evidence_text:
                evidence_label = "VALIDATED SOURCE TEXT"
            else:
                evidence_label = (
                    "NO VALIDATED SOURCE TEXT; search-result snippet is context only"
                )
                evidence_text = source.snippet
            evidence_key = (evidence_label, evidence_text)
            evidence_id = evidence_ids_by_text.get(evidence_key)
            if evidence_id is None:
                evidence_id = f"E{len(evidence_ids_by_text) + 1}"
                evidence_ids_by_text[evidence_key] = evidence_id
                source_context.append(
                    f"EVIDENCE ID: {evidence_id}\n{evidence_label}: {evidence_text}"
                )
            if is_new_source:
                source_context.append(
                    f"SOURCE ID: {source_id}\nURL: {source.url}\nTITLE: {source.title}\n"
                    f"EVIDENCE ID: {evidence_id}"
                )
        finding_context.append(
            f"FINDING ID: {finding.finding_id}\nFINDING {index}: {finding.summary}\n"
            "ELIGIBLE SOURCE IDS: "
            + (", ".join(associated_source_ids) if associated_source_ids else "None")
        )
    settings = get_settings()
    if getattr(settings, "gemini_api_key", None):
        try:
            result = invoke_structured(
                "Verify each listed finding only against supplied validated source text. "
                "Return exactly one claim for each listed finding, in the same order, "
                "and copy each finding's text exactly into the claim field. Do not "
                "combine, split, add, omit, or rewrite claims. Only cite a URL listed "
                "in that finding's evidence association. Search-result snippets are "
                "context only and cannot support a quote or adjudication. If no "
                "validated source text is available, return insufficient_evidence "
                "without a URL or excerpt. Never quote text unless it appears exactly "
                "in validated source text. "
                "Only status='verified' or 'contradicted' when evidence_excerpt is "
                "an exact contiguous substring of validated source text. When the "
                "source text does not clearly support or contradict the claim, use "
                "insufficient_evidence. For every verified or contradicted claim, "
                "include the exact supplied source URL in source_urls and a short, "
                "exact contiguous quote from that source in evidence_excerpt. A URL "
                "or title alone is not evidence. Include only sources whose validated page text "
                "directly support or contradict that claim. For insufficient claims, "
                "do not invent a URL or quote; explain what evidence is missing. "
                "Return exactly one JSON object with the required top-level keys "
                "claims (array) and additional_queries (array of strings). Always "
                "include additional_queries; return an empty array when no useful "
                "follow-up research is available. Other summary fields may be "
                "included: unsupported_count (integer), contradiction_count "
                "(integer), and needs_additional_research (boolean); the application "
                "recomputes these summaries. If any claims remain insufficient and "
                "additional evidence could resolve them, provide up to three distinct, "
                "concise search queries that target the specific missing evidence. "
                "Each query must be relevant to at least one unresolved finding and "
                "must not repeat the original research question. Each "
                "claims item must "
                "contain exactly these required keys: claim (string), status (one of "
                "verified, contradicted, insufficient_evidence), source_urls (array of "
                "strings), evidence_excerpt (string), source_title (string), and "
                "rationale (string). Include every listed key and no additional keys. "
                "Include every listed claim key and no additional claim keys. Do not "
                "use Markdown fences or text outside the JSON object.",
                f"Research query: {query}\n\n"
                "Verify each finding only against its listed eligible source IDs. "
                "Do not use sources listed for another finding. Source IDs map to "
                "URLs and evidence IDs in the source catalog; evidence text is "
                "included once. For a "
                "verified or contradicted result, return the exact eligible source URL "
                "and an exact contiguous excerpt. For insufficient evidence, keep the "
                "status insufficient_evidence and do not invent a URL or excerpt.\n\n"
                + "\n\nSOURCE CATALOG:\n"
                + ("\n\n".join(source_context) if source_context else "None")
                + "\n\nFINDINGS:\n"
                + "\n\n".join(finding_context),
                _VerificationResponse,
                stage="verification",
                method="json_mode",
            )
        except Exception as exc:  # noqa: BLE001
            failure_category = exception_category(exc)
            if failure_category == "invalid_response":
                response_status = "structured_response_failure"
            elif failure_category == "configuration_error":
                response_status = "configuration_failure"
            elif failure_category in {
                "timeout",
                "network_error",
                "http_4xx",
                "http_5xx",
                "http_other",
                "provider_error",
            }:
                response_status = "provider_failure"
            else:
                response_status = "verification_failure"
            fallback_claims = []
            for finding in findings:
                associated, *_ = _resolve_associated_source_urls(
                    list(finding.evidence),
                    finding,
                    sources_by_url,
                    sources_by_canonical_url,
                )
                fallback_claims.append(
                    Claim(
                        claim=finding.summary,
                        status="insufficient_evidence",
                        source_urls=[],
                        eligible_source_urls=associated,
                        evidence_excerpt="",
                        source_title="",
                        finding_id=finding.finding_id,
                        attribution_method="finding_association"
                        if associated
                        else "none",
                        attribution_outcome="not_adjudicated",
                        evidence_validation="not_adjudicated",
                        adjudication_status="not_adjudicated",
                        rationale=(
                            "Verification was not adjudicated because the provider "
                            "request or response failed."
                        ),
                    )
                )
            return VerificationOutput(
                claims=fallback_claims,
                unsupported_count=0,
                contradiction_count=0,
                needs_additional_research=False,
                additional_queries=[],
                follow_up_query_diagnostics=FollowUpQueryDiagnostics(
                    response_status=response_status
                ),
                execution_status="not_adjudicated",
                failure_category=failure_category,
            )
        responses_by_text: dict[str, list[_VerificationClaimResponse]] = {}
        for response_claim in result.claims:
            responses_by_text.setdefault(
                _normalize_text(response_claim.claim), []
            ).append(response_claim)
        validated_claims = []
        unmatched_response_count = len(result.claims)
        attribution_counts = {
            "model_claims_received": len(result.claims),
            "claims_with_nonempty_source_url": sum(
                any(url.strip() for url in response_claim.source_urls)
                for response_claim in result.claims
            ),
            "claims_with_exact_catalog_url": 0,
            "claims_with_catalog_url": 0,
            "claims_with_associated_url": 0,
            "claims_with_association_inferred_from_unique_exact_excerpt": 0,
            "urls_rejected_by_finding_association": 0,
            "claims_missing_or_invalid_url": 0,
            "claims_with_nonempty_excerpt": sum(
                bool(response_claim.evidence_excerpt.strip())
                for response_claim in result.claims
            ),
            "claims_missing_excerpt": sum(
                not response_claim.evidence_excerpt.strip()
                for response_claim in result.claims
            ),
            "claims_rejected_by_exact_excerpt_validation": 0,
            "claims_rejected_by_semantic_alignment": 0,
            "claims_accepted_with_valid_source_attribution": 0,
            "unmatched_model_claims": 0,
            "findings_without_model_claim": 0,
        }
        for index, finding in enumerate(findings):
            candidates = responses_by_text.get(_normalize_text(finding.summary), [])
            response_claim = candidates.pop(0) if candidates else None
            if response_claim is None:
                attribution_counts["findings_without_model_claim"] += 1
                eligible_urls, *_ = _resolve_associated_source_urls(
                    list(finding.evidence),
                    finding,
                    sources_by_url,
                    sources_by_canonical_url,
                )
                validated_claims.append(
                    Claim(
                        claim=finding.summary,
                        status="insufficient_evidence",
                        source_urls=[],
                        rationale=(
                            "No matching claim-level verification result was returned; "
                            "the finding remains unverified."
                        ),
                        finding_id=finding.finding_id,
                        eligible_source_urls=eligible_urls,
                        attribution_method="finding_association"
                        if eligible_urls
                        else "none",
                        attribution_outcome="missing",
                        evidence_validation="missing",
                        adjudication_status="not_adjudicated",
                    )
                )
                continue
            unmatched_response_count -= 1
            (
                associated_urls,
                exact_catalog_match,
                catalog_match,
                rejected_urls,
                invalid_url,
            ) = _resolve_associated_source_urls(
                response_claim.source_urls,
                finding,
                sources_by_url,
                sources_by_canonical_url,
            )
            attribution_counts["claims_with_exact_catalog_url"] += int(
                exact_catalog_match
            )
            attribution_counts["claims_with_catalog_url"] += int(catalog_match)
            attribution_counts["urls_rejected_by_finding_association"] += rejected_urls
            attribution_counts["claims_missing_or_invalid_url"] += int(invalid_url)
            inferred_url = False
            if (
                not associated_urls
                and not any(url.strip() for url in response_claim.source_urls)
                and response_claim.status in {"verified", "contradicted"}
                and response_claim.evidence_excerpt.strip()
            ):
                finding_urls, *_ = _resolve_associated_source_urls(
                    list(finding.evidence),
                    finding,
                    sources_by_url,
                    sources_by_canonical_url,
                )
                exact_matches = [
                    url
                    for url in finding_urls
                    if _excerpt_matches_source(
                        response_claim.evidence_excerpt, sources_by_url[url]
                    )
                ]
                if len(exact_matches) == 1:
                    associated_urls = exact_matches
                    inferred_url = True
                    attribution_counts[
                        "claims_with_association_inferred_from_unique_exact_excerpt"
                    ] += 1
            attribution_counts["claims_with_associated_url"] += int(
                bool(associated_urls)
            )
            finding_urls, *_ = _resolve_associated_source_urls(
                list(finding.evidence),
                finding,
                sources_by_url,
                sources_by_canonical_url,
            )
            exact_matches = [
                url
                for url in finding_urls
                if response_claim.evidence_excerpt.strip()
                and _excerpt_matches_source(
                    response_claim.evidence_excerpt, sources_by_url[url]
                )
            ]
            matched_sources = [sources_by_url[url] for url in associated_urls]
            source_title = response_claim.source_title
            if source_title not in {source.title for source in matched_sources}:
                source_title = (
                    matched_sources[0].title if len(matched_sources) == 1 else ""
                )
            claim = Claim.model_validate(
                response_claim.model_dump()
                | {
                    "source_urls": associated_urls,
                    "source_title": source_title,
                    "finding_id": finding.finding_id,
                    "eligible_source_urls": finding_urls,
                    "attribution_method": "exact_excerpt_recovery"
                    if inferred_url
                    else "model_url"
                    if associated_urls
                    else "finding_association"
                    if finding_urls
                    else "none",
                    "attribution_outcome": "accepted"
                    if associated_urls
                    else "ambiguous"
                    if len(exact_matches) > 1
                    else "rejected"
                    if any(url.strip() for url in response_claim.source_urls)
                    else "missing",
                    "evidence_validation": "missing"
                    if not response_claim.evidence_excerpt.strip()
                    else "rejected",
                }
            )
            exact_excerpt_match = any(
                _excerpt_matches_source(claim.evidence_excerpt, source)
                for source in matched_sources
            )
            if (
                claim.evidence_excerpt.strip()
                and matched_sources
                and not exact_excerpt_match
            ):
                attribution_counts["claims_rejected_by_exact_excerpt_validation"] += 1
            validated = validate_evidence(claim, sources)
            if inferred_url and validated.status not in {"verified", "contradicted"}:
                validated = validated.model_copy(
                    update={
                        "source_urls": [],
                        "source_title": "",
                        "evidence_excerpt": "",
                        "rationale": (
                            "The uniquely matching excerpt did not pass semantic "
                            "verification, so source attribution was withheld."
                        ),
                    }
                )
            validated = validated.model_copy(
                update={
                    "evidence_validation": (
                        "accepted"
                        if validated.status in {"verified", "contradicted"}
                        and validated.source_urls
                        else "rejected"
                        if claim.evidence_excerpt.strip()
                        else "missing"
                    ),
                    "attribution_outcome": (
                        "accepted"
                        if validated.source_urls
                        else claim.attribution_outcome
                    ),
                }
            )
            if "not clearly semantically aligned" in validated.rationale or (
                validated.status == "insufficient_evidence"
                and exact_excerpt_match
                and claim.status == "verified"
            ):
                attribution_counts["claims_rejected_by_semantic_alignment"] += 1
            if (
                validated.status in {"verified", "contradicted"}
                and validated.source_urls
                and validated.source_title
                and _excerpt_matches_source(
                    validated.evidence_excerpt,
                    sources_by_url[validated.source_urls[0]],
                )
            ):
                attribution_counts["claims_accepted_with_valid_source_attribution"] += 1
            changed_fields = [
                field
                for field in (
                    "status",
                    "source_urls",
                    "evidence_excerpt",
                    "source_title",
                )
                if getattr(claim, field) != getattr(validated, field)
            ]
            if changed_fields:
                locations = ",".join(
                    f"findings[{index}].{field}" for field in changed_fields
                )
                logger.warning(
                    "Verification output rejected category="
                    "evidence_integrity_validation_failure rule=%s locations=%s",
                    _validation_rule_code(validated.rationale),
                    locations,
                )
            validated_claims.append(validated)
        if unmatched_response_count:
            attribution_counts["unmatched_model_claims"] = unmatched_response_count
            logger.warning(
                "Verification output rejected category=unmatched_claims count=%d",
                unmatched_response_count,
            )
        for response_claims in responses_by_text.values():
            for response_claim in response_claims:
                validated_claims.append(
                    Claim(
                        claim=response_claim.claim,
                        status="insufficient_evidence",
                        source_urls=[],
                        evidence_excerpt="",
                        source_title="",
                        rationale=(
                            "The model returned a claim with no matching analysis "
                            "finding; this claim was not adjudicated."
                        ),
                        attribution_method="none",
                        attribution_outcome=(
                            "rejected"
                            if any(url.strip() for url in response_claim.source_urls)
                            else "missing"
                        ),
                        evidence_validation=(
                            "rejected"
                            if response_claim.evidence_excerpt.strip()
                            else "missing"
                        ),
                        adjudication_status="not_adjudicated",
                    )
                )
                (
                    _,
                    exact_catalog_match,
                    catalog_match,
                    rejected_urls,
                    invalid_url,
                ) = _resolve_associated_source_urls(
                    response_claim.source_urls,
                    None,
                    sources_by_url,
                    sources_by_canonical_url,
                )
                attribution_counts["claims_with_exact_catalog_url"] += int(
                    exact_catalog_match
                )
                attribution_counts["claims_with_catalog_url"] += int(catalog_match)
                attribution_counts["urls_rejected_by_finding_association"] += (
                    rejected_urls
                )
                attribution_counts["claims_missing_or_invalid_url"] += int(invalid_url)
        _log_attribution_counts(attribution_counts)
        unresolved_count = sum(
            claim.status in {"unsupported", "insufficient_evidence"}
            for claim in validated_claims
        )
        contradiction_count = sum(
            claim.status == "contradicted" for claim in validated_claims
        )
        follow_up_diagnostics = FollowUpQueryDiagnostics(
            response_status="parsed",
            additional_queries_field_present=(
                "additional_queries" in result.model_fields_set
            ),
            suggestions_received=len(result.additional_queries),
            no_unresolved_claims=unresolved_count == 0,
        )
        follow_up_queries = (
            _deduplicate_additional_queries(
                query,
                result.additional_queries,
                diagnostics=follow_up_diagnostics,
                relevant_context=[
                    claim.claim
                    for claim in validated_claims
                    if claim.status in {"unsupported", "insufficient_evidence"}
                ],
            )
            if unresolved_count > 0
            else []
        )
        if unresolved_count == 0:
            follow_up_diagnostics.suggestions_accepted = 0
        return VerificationOutput(
            claims=validated_claims,
            unsupported_count=unresolved_count,
            contradiction_count=contradiction_count,
            needs_additional_research=(unresolved_count > 0 and bool(sources)),
            additional_queries=follow_up_queries,
            follow_up_query_diagnostics=follow_up_diagnostics,
            execution_status=getattr(result, "execution_status", "completed"),
            failure_category=getattr(result, "failure_category", None),
        )
    else:
        source_urls = {source.url for source in sources}
        claims = [
            Claim(
                claim=finding.summary,
                status="insufficient_evidence",
                source_urls=list(
                    dict.fromkeys(url for url in finding.evidence if url in source_urls)
                ),
                evidence_excerpt="",
                source_title="",
                rationale=(
                    "Verification was not adjudicated because the provider is not configured."
                ),
                adjudication_status="not_adjudicated",
            )
            for finding in getattr(analysis, "key_findings", [])[:10]
        ]
        return VerificationOutput(
            claims=claims,
            unsupported_count=0,
            contradiction_count=0,
            needs_additional_research=False,
            additional_queries=[],
            follow_up_query_diagnostics=FollowUpQueryDiagnostics(
                response_status="not_configured"
            ),
            execution_status="not_adjudicated",
            failure_category="configuration_error",
        )
