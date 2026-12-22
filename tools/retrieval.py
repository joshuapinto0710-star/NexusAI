import json
import re
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from tools.search import Source

TRACKING_PARAMETERS = {
    "utm_source",
    "utm_medium",
    "utm_campaign",
    "utm_term",
    "utm_content",
}


def _merge_json_list(existing: str, incoming: str) -> str:
    try:
        values = json.loads(existing)
    except json.JSONDecodeError:
        values = []
    try:
        incoming_values = json.loads(incoming)
    except json.JSONDecodeError:
        incoming_values = []
    if not isinstance(values, list):
        values = []
    if not isinstance(incoming_values, list):
        incoming_values = []
    for value in incoming_values:
        if value not in values:
            values.append(value)
    return json.dumps(values, ensure_ascii=False)


def canonicalize_url(url: str) -> str:
    display_url = url.strip()
    try:
        parsed = urlparse(display_url)
        hostname = parsed.hostname
        port = parsed.port
    except ValueError:
        return display_url
    if parsed.scheme not in {"http", "https"} or not hostname:
        return display_url
    scheme = parsed.scheme.lower()
    hostname = hostname.lower().rstrip(".")
    if (scheme == "http" and port == 80) or (scheme == "https" and port == 443):
        port = None
    host = hostname
    if ":" in host:
        host = f"[{host}]"
    netloc = f"{host}:{port}" if port else host
    path = parsed.path or ""
    if path != "/":
        path = path.rstrip("/") or "/"
    else:
        path = ""
    query = [
        (key, value)
        for key, value in parse_qsl(parsed.query, keep_blank_values=True)
        if key.lower() not in TRACKING_PARAMETERS
    ]
    canonical_query = urlencode(sorted(query), doseq=True)
    return urlunparse((scheme, netloc, path, "", canonical_query, ""))


def normalize_query(query: str) -> str:
    normalized = " ".join(query.lower().split())
    normalized = re.sub(
        r"(?<![a-z0-9])c\+\+(?![a-z0-9])",
        "cxx_identifier",
        normalized,
    )
    normalized = re.sub(
        r"(?<![a-z0-9])c\#(?![a-z0-9])",
        "csharp_identifier",
        normalized,
    )
    normalized = re.sub(r"[^\w\s\.\-]", " ", normalized, flags=re.UNICODE)
    normalized = normalized.replace("_", " ")
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized


def merge_sources(sources: list[Source]) -> list[Source]:
    merged: dict[str, Source] = {}
    for source in sources:
        canonical = canonicalize_url(source.url)
        if canonical not in merged:
            copied = source.model_copy(
                update={
                    "url": canonical,
                    "metadata": dict(source.metadata),
                }
            )
            copied.metadata.setdefault("canonical_url", canonical)
            copied.metadata.setdefault("display_url", source.url)
            excerpts = [excerpt for excerpt in (source.snippet.strip(),) if excerpt]
            copied.metadata.setdefault(
                "evidence_excerpts",
                json.dumps(excerpts, ensure_ascii=False),
            )
            provenance = [
                {
                    "provider": source.provider,
                    "url": source.url,
                    "title": source.title,
                }
            ]
            copied.metadata.setdefault(
                "retrieval_provenance",
                json.dumps(provenance, ensure_ascii=False),
            )
            if source.provider and not copied.metadata.get("retrieved_by"):
                copied.metadata["retrieved_by"] = source.provider
            merged[canonical] = copied
            continue
        existing = merged[canonical]
        metadata = dict(existing.metadata)
        for key, value in source.metadata.items():
            if key in {"evidence_excerpts", "retrieval_provenance"}:
                metadata[key] = _merge_json_list(
                    metadata.get(key, "[]"),
                    value,
                )
                continue
            if value and not metadata.get(key):
                metadata[key] = value
        if not metadata.get("display_url"):
            metadata["display_url"] = source.url
        try:
            excerpts = json.loads(metadata.get("evidence_excerpts", "[]"))
        except json.JSONDecodeError:
            excerpts = []
        if source.snippet.strip() and source.snippet.strip() not in excerpts:
            excerpts.append(source.snippet.strip())
        metadata["evidence_excerpts"] = json.dumps(excerpts, ensure_ascii=False)
        try:
            provenance = json.loads(metadata.get("retrieval_provenance", "[]"))
        except json.JSONDecodeError:
            provenance = []
        entry = {
            "provider": source.provider,
            "url": source.url,
            "title": source.title,
        }
        if entry not in provenance:
            provenance.append(entry)
        metadata["retrieval_provenance"] = json.dumps(
            provenance,
            ensure_ascii=False,
        )
        providers = {
            provider
            for provider in (
                metadata.get("retrieved_by"),
                existing.provider,
                source.provider,
            )
            if provider
        }
        metadata["retrieved_by"] = ",".join(sorted(providers))
        metadata.setdefault("canonical_url", canonical)
        merged[canonical] = existing.model_copy(
            update={
                "title": existing.title
                if len(existing.title) >= len(source.title)
                else source.title,
                "snippet": existing.snippet
                if len(existing.snippet) >= len(source.snippet)
                else source.snippet,
                "provider": existing.provider,
                "metadata": metadata,
            }
        )
    return list(merged.values())


def rank_sources(sources: list[Source], query: str) -> list[Source]:
    terms = {term.lower() for term in query.split() if len(term) > 2}
    unique = merge_sources(sources)
    ranked = [
        source for source in unique if source.url.startswith(("http://", "https://"))
    ]
    ranked.sort(
        key=lambda source: (
            -sum(term in f"{source.title} {source.snippet}".lower() for term in terms),
            -len(source.snippet),
            canonicalize_url(source.url).lower(),
        )
    )
    return ranked
