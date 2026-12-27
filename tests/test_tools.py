from typing import ClassVar
from unittest.mock import Mock

import httpx

from agents.research_agent import research_search
from tools.retrieval import (
    canonicalize_url,
    merge_sources,
    normalize_query,
    rank_sources,
)
from tools.search import (
    MAX_PAGE_TEXT_CHARS,
    SearchTool,
    Source,
    fetch_source_contents,
    source_evidence_text,
)


def test_source_deduplication_and_ranking():
    sources = [
        Source(
            url="https://example.com/a", title="A", snippet="climate", provider="test"
        ),
        Source(
            url="https://example.com/a",
            title="A duplicate",
            snippet="climate",
            provider="test",
        ),
        Source(
            url="https://example.edu/b",
            title="Climate study",
            snippet="climate evidence",
            provider="test",
        ),
    ]
    ranked = rank_sources(sources, "climate")
    assert len(ranked) == 2
    assert ranked[0].url == "https://example.edu/b"


def test_research_search_can_execute_only_additional_queries(monkeypatch):
    calls = []

    def fake_search(self, query, max_results=None):
        calls.append(query)
        return []

    monkeypatch.setattr(
        "tools.search.SearchTool.search",
        fake_search,
    )
    research_search(
        "Battery storage reliability",
        ["official 2026 battery storage evidence"],
        execute_original_query=False,
    )
    assert calls == ["official 2026 battery storage evidence"]


def test_duckduckgo_search_normalizes_httpx_response(monkeypatch):
    html = """
    <a class="result__a" href="https://example.com/result">Example title</a>
    <a class="result__snippet">Example snippet</a>
    """
    response = Mock()
    response.text = html
    response.raise_for_status = Mock()
    monkeypatch.setattr("tools.search.httpx.get", lambda *args, **kwargs: response)
    tool = SearchTool()
    sources = tool.search("example", max_results=5)
    assert sources[0].url == "https://example.com/result"
    assert sources[0].title == "Example title"


def test_search_result_normalization_rejects_navigation_and_deduplicates():
    results = SearchTool._normalize_results(
        [
            {"url": "https://example.org/a/?utm_source=x", "title": "", "content": ""},
            {"url": "https://example.org/a", "title": "Duplicate", "content": ""},
            {"url": "https://duckduckgo.com/html/?q=x", "title": "Next", "content": ""},
            {"url": "javascript:alert(1)", "title": "Unsafe", "content": ""},
        ],
        provider="fixture",
        limit=10,
        url_key="url",
        title_key="title",
        snippet_key="content",
    )
    assert len(results) == 1
    assert results[0].url == "https://example.org/a/?utm_source=x"
    assert results[0].title == "example.org"
    assert results[0].metadata["original_url"] == results[0].url
    assert results[0].metadata["page_content_status"] == "pending"


def test_fetch_source_contents_passes_sources_and_preserves_order(monkeypatch):
    sources = [
        Source(
            url=f"https://example.org/{index}",
            title=f"Source {index}",
            provider="fixture",
            metadata={"page_content_status": "pending"},
        )
        for index in range(3)
    ]
    seen = []

    def fetch(source):
        assert isinstance(source, Source)
        seen.append(source.url)
        return source.model_copy(
            update={"metadata": {**source.metadata, "page_content_status": "fetched"}}
        )

    monkeypatch.setattr("tools.search._fetch_one_source", fetch)
    result = fetch_source_contents(sources)

    assert seen == [source.url for source in sources]
    assert [source.metadata["page_content_status"] for source in result] == [
        "fetched",
        "fetched",
        "fetched",
    ]


def test_page_fetch_extracts_readable_bounded_text_without_navigation(monkeypatch):
    class Response:
        status_code = 200
        headers: ClassVar[dict[str, str]] = {"content-type": "text/html; charset=utf-8"}

        def iter_bytes(self):
            return iter(
                [
                    b"<html><nav>Navigation</nav><main><h1>Heading</h1>Evidence ",
                    b"text.<script>secret()</script></main></html>",
                ]
            )

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

    class Client:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def stream(self, method, url):
            assert method == "GET"
            assert url == "https://example.org/article"
            return Response()

    monkeypatch.setattr("tools.search.httpx.Client", Client)
    source = Source(
        url="https://example.org/article",
        title="Article",
        snippet="Search snippet only.",
        provider="fixture",
        metadata={"page_content_status": "pending"},
    )

    fetched = fetch_source_contents([source])[0]

    assert fetched.metadata["page_content_status"] == "fetched"
    assert fetched.metadata["page_content_source"] == "fetched_page"
    assert "Evidence text." in source_evidence_text(fetched)
    assert "Navigation" not in source_evidence_text(fetched)
    assert "secret()" not in source_evidence_text(fetched)
    assert len(source_evidence_text(fetched)) <= MAX_PAGE_TEXT_CHARS


def test_search_snippet_is_not_evidence_after_fetch_was_attempted():
    source = Source(
        url="https://example.org/article",
        title="Article",
        snippet="Provider snippet cannot serve as a quote.",
        provider="fixture",
        metadata={"page_content_status": "inaccessible"},
    )
    assert source_evidence_text(source) == ""


def test_page_fetch_timeout_isolated_as_unavailable(monkeypatch):
    class Client:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def stream(self, method, url):
            raise httpx.TimeoutException("offline fixture")

    monkeypatch.setattr("tools.search.httpx.Client", Client)
    source = Source(
        url="https://example.org/slow",
        title="Slow source",
        snippet="A provider snippet cannot replace page text.",
        provider="fixture",
        metadata={"page_content_status": "pending"},
    )

    fetched = fetch_source_contents([source])[0]

    assert fetched.metadata["page_content_status"] == "inaccessible"
    assert source_evidence_text(fetched) == ""


def test_url_canonicalization_removes_tracking_fragment_and_trailing_slash():
    url = (
        "HTTPS://Example.COM:443/article/?"
        "utm_source=news&utm_medium=email&utm_campaign=launch#section"
    )
    assert canonicalize_url(url) == "https://example.com/article"


def test_malformed_port_does_not_crash_canonicalization():
    canonical = canonicalize_url("https://example.com:notaport/article")
    assert canonical == "https://example.com:notaport/article"


def test_malformed_ipv6_url_does_not_crash_or_alias_other_input():
    malformed = "http://[bad/a"
    other_malformed = "http://[worse/a"
    assert canonicalize_url(malformed) == malformed
    assert canonicalize_url(other_malformed) == other_malformed
    assert canonicalize_url(malformed) != canonicalize_url(other_malformed)
    assert (
        len(
            merge_sources(
                [
                    Source(
                        url=malformed,
                        title="Malformed one",
                        snippet="First",
                        provider="test",
                    ),
                    Source(
                        url=other_malformed,
                        title="Malformed two",
                        snippet="Second",
                        provider="test",
                    ),
                ]
            )
        )
        == 2
    )


def test_valid_ipv6_and_default_port_urls_canonicalize():
    assert canonicalize_url("https://[2001:db8::1]:443/a/") == "https://[2001:db8::1]/a"
    assert canonicalize_url("http://[2001:db8::1]:80/a") == "http://[2001:db8::1]/a"


def test_reordered_query_parameters_have_same_canonical_url():
    first = canonicalize_url("https://example.com/search?a=1&b=2")
    second = canonicalize_url("https://example.com/search?b=2&a=1")
    assert first == second


def test_default_http_port_is_removed():
    assert canonicalize_url("http://Example.com:80/page/") == "http://example.com/page"


def test_distinct_urls_are_not_merged():
    first = Source(
        url="https://example.com/article/one",
        title="Climate",
        snippet="First",
        provider="test",
    )
    second = Source(
        url="https://example.com/article/two",
        title="Climate",
        snippet="Second",
        provider="test",
    )
    assert len(merge_sources([first, second])) == 2


def test_source_merging_preserves_metadata_and_provenance():
    first = Source(
        url="https://example.com/article/?utm_source=a#top",
        title="Short title",
        snippet="A useful retrieved snippet.",
        provider="test",
        metadata={"score": "0.8"},
    )
    second = Source(
        url="https://example.com/article",
        title="A more complete article title",
        snippet="Longer and more useful snippet.",
        provider="duckduckgo",
        metadata={"retrieved_by": "duckduckgo"},
    )
    merged = merge_sources([first, second])
    assert len(merged) == 1
    assert merged[0].url == "https://example.com/article"
    assert merged[0].title == "A more complete article title"
    assert merged[0].metadata["score"] == "0.8"
    assert "duckduckgo" in merged[0].metadata["retrieved_by"]
    assert "A useful retrieved snippet." in merged[0].metadata["evidence_excerpts"]
    assert "Longer and more useful snippet." in merged[0].metadata["evidence_excerpts"]
    assert len(merged[0].metadata["retrieval_provenance"]) > 0


def test_query_normalization_detects_duplicate_queries():
    assert normalize_query("  Battery  Storage!!! ") == normalize_query(
        "battery storage"
    )


def test_cplusplus_and_csharp_query_keys_are_distinct():
    assert normalize_query("C++") != normalize_query("C")
    assert normalize_query("C#") != normalize_query("C")
    assert normalize_query("C++") != normalize_query("C#")


def test_ranking_is_deterministic_and_does_not_reward_domain_suffix():
    org = Source(
        url="https://example.org/report",
        title="Climate report",
        snippet="general climate",
        provider="test",
    )
    com = Source(
        url="https://example.com/report",
        title="Detailed climate evidence",
        snippet="climate evidence with detailed findings",
        provider="test",
    )
    first = rank_sources([org, com], "climate evidence")
    second = rank_sources([com, org], "climate evidence")
    assert [source.url for source in first] == [source.url for source in second]
    assert first[0].url == "https://example.com/report"


def test_page_fetch_http_403_is_a_failed_fetch_not_evidence(monkeypatch):
    class Response:
        status_code = 403
        headers: ClassVar[dict[str, str]] = {}

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

    class Client:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def stream(self, method, url):
            return Response()

    monkeypatch.setattr("tools.search.httpx.Client", Client)
    source = Source(
        url="https://example.org/blocked",
        title="Blocked page",
        snippet="Provider snippet cannot serve as a quote.",
        provider="fixture",
        metadata={"page_content_status": "pending"},
    )

    fetched = fetch_source_contents([source])[0]

    assert fetched.metadata["page_content_status"] == "http_403"
    assert source_evidence_text(fetched) == ""
