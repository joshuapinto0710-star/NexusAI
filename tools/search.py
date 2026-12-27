import html
import ipaddress
import logging
from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser
from typing import ClassVar
from urllib.parse import (
    parse_qs,
    parse_qsl,
    quote_plus,
    urlencode,
    urljoin,
    urlsplit,
    urlunsplit,
)

import httpx
from pydantic import BaseModel, Field
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from src.config import get_settings
from src.provider_telemetry import (
    mark_provider_retry_scheduled,
    perform_provider_request,
    provider_operation,
)

logger = logging.getLogger(__name__)
PAGE_FETCH_TIMEOUT_SECONDS = 3.0
MAX_PAGE_BYTES = 512_000
MAX_PAGE_TEXT_CHARS = 2_500
MAX_PAGE_REDIRECTS = 3
MAX_FETCH_WORKERS = 4
MAX_FETCH_SOURCES = 10
_TRACKING_KEYS = {"utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content"}


class Source(BaseModel):
    url: str
    title: str
    snippet: str = ""
    provider: str
    metadata: dict[str, str] = Field(default_factory=dict)


class SearchError(RuntimeError):
    pass


def source_evidence_text(source: Source) -> str:
    """Return page text for real search results, allowing plain fixture sources."""
    page_text = source.metadata.get("page_text", "").strip()
    if page_text:
        return page_text
    if "page_content_status" in source.metadata:
        return ""
    return source.snippet.strip()


def _valid_http_url(url: str) -> bool:
    try:
        parsed = urlsplit(url.strip())
        hostname = parsed.hostname
        port = parsed.port
    except (TypeError, ValueError):
        return False
    if (
        parsed.scheme.casefold() not in {"http", "https"}
        or not hostname
        or parsed.username is not None
        or parsed.password is not None
        or hostname.casefold() == "localhost"
        or hostname.casefold().endswith((".localhost", ".local"))
    ):
        return False
    if port is not None and not 1 <= port <= 65535:
        return False
    try:
        address = ipaddress.ip_address(hostname)
    except ValueError:
        return True
    return address.is_global


def _canonical_result_url(url: str) -> str:
    parsed = urlsplit(url.strip())
    host = (parsed.hostname or "").casefold().rstrip(".")
    try:
        port = parsed.port
    except ValueError:
        return url.strip()
    if (parsed.scheme.casefold(), port) in {("http", 80), ("https", 443)}:
        port = None
    netloc = f"{host}:{port}" if port else host
    query = urlencode(
        sorted(
            (key, value)
            for key, value in parse_qsl(parsed.query, keep_blank_values=True)
            if key.casefold() not in _TRACKING_KEYS
        ),
        doseq=True,
    )
    path = parsed.path.rstrip("/")
    return urlunsplit((parsed.scheme.casefold(), netloc, path, query, ""))


def _is_navigation_result(url: str, title: str) -> bool:
    parsed = urlsplit(url)
    host = (parsed.hostname or "").casefold().removeprefix("www.")
    if host in {"duckduckgo.com", "google.com", "bing.com", "yahoo.com"}:
        return True
    if parsed.path.casefold() in {"/search", "/search/", "/redirect", "/redirect/"}:
        return True
    return title.strip().casefold() in {
        "next",
        "previous",
        "all results",
        "more results",
    }


class _DuckDuckGoParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.results: list[dict[str, str]] = []
        self._current: dict[str, str] | None = None
        self._capture: str | None = None
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.casefold() != "a":
            return
        attributes = dict(attrs)
        classes = set((attributes.get("class") or "").casefold().split())
        if "result__a" in classes:
            if self._current is not None:
                self.results.append(self._current)
            self._current = {
                "url": attributes.get("href") or "",
                "title": "",
                "snippet": "",
            }
            self._capture = "title"
            self._parts = []
        elif "result__snippet" in classes and self._current is not None:
            self._capture = "snippet"
            self._parts = []

    def handle_data(self, data: str) -> None:
        if self._capture:
            self._parts.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag.casefold() != "a" or self._capture is None:
            return
        if self._current is not None:
            self._current[self._capture] = " ".join(" ".join(self._parts).split())
        self._capture = None
        self._parts = []

    def finish(self) -> list[dict[str, str]]:
        if self._current is not None:
            self.results.append(self._current)
            self._current = None
        return self.results


class _ReadableHTMLParser(HTMLParser):
    _SKIP: ClassVar[set[str]] = {
        "script",
        "style",
        "nav",
        "header",
        "footer",
        "aside",
        "form",
        "noscript",
        "svg",
    }
    _BLOCK: ClassVar[set[str]] = {
        "article",
        "main",
        "p",
        "div",
        "section",
        "li",
        "h1",
        "h2",
        "h3",
        "br",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._ignored: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self._SKIP:
            self._ignored.append(tag)
            return
        if not self._ignored and tag in self._BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self._ignored:
            index = len(self._ignored) - 1 - self._ignored[::-1].index(tag)
            del self._ignored[index:]
        elif not self._ignored and tag in self._BLOCK:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._ignored and data.strip():
            self.parts.append(data.strip())


def _extract_page_text(body: bytes) -> str:
    parser = _ReadableHTMLParser()
    parser.feed(body.decode("utf-8", errors="replace"))
    return " ".join(" ".join(parser.parts).split())[:MAX_PAGE_TEXT_CHARS]


def _fetch_one_source(source: Source) -> Source:
    metadata = {
        **source.metadata,
        "original_url": source.metadata.get("original_url", source.url),
    }
    current_url = source.metadata.get("original_url", source.url)
    if not _valid_http_url(current_url):
        metadata["page_content_status"] = "unsafe_url"
        return source.model_copy(update={"metadata": metadata})
    try:
        with httpx.Client(
            timeout=PAGE_FETCH_TIMEOUT_SECONDS,
            follow_redirects=False,
            headers={
                "User-Agent": "NexusAI/1.0 research assistant",
                "Accept": "text/html,application/xhtml+xml",
            },
        ) as client:
            for _ in range(MAX_PAGE_REDIRECTS + 1):
                with client.stream("GET", current_url) as response:
                    if response.status_code in {301, 302, 303, 307, 308}:
                        location = response.headers.get("location")
                        if not location:
                            metadata["page_content_status"] = (
                                "redirect_without_location"
                            )
                            break
                        current_url = urljoin(current_url, location)
                        if not _valid_http_url(current_url):
                            metadata["page_content_status"] = "unsafe_redirect"
                            break
                        continue
                    if response.status_code != 200:
                        metadata["page_content_status"] = f"http_{response.status_code}"
                        break
                    content_type = (
                        response.headers.get("content-type", "")
                        .split(";", 1)[0]
                        .strip()
                        .casefold()
                    )
                    if content_type not in {"text/html", "application/xhtml+xml"}:
                        metadata["page_content_status"] = "not_html"
                        break
                    chunks: list[bytes] = []
                    size = 0
                    for chunk in response.iter_bytes():
                        size += len(chunk)
                        if size > MAX_PAGE_BYTES:
                            metadata["page_content_status"] = "too_large"
                            break
                        chunks.append(chunk)
                    else:
                        page_text = _extract_page_text(b"".join(chunks))
                        if page_text:
                            metadata.update(
                                page_content_status="fetched",
                                page_content_source="fetched_page",
                                page_text=page_text,
                                page_resolved_url=current_url,
                            )
                        else:
                            metadata["page_content_status"] = "empty_html"
                    break
            else:
                metadata["page_content_status"] = "too_many_redirects"
    except Exception:  # noqa: BLE001 - an individual source must not fail the workflow
        metadata["page_content_status"] = "inaccessible"
    return source.model_copy(update={"metadata": metadata})


def fetch_source_contents(sources: list[Source]) -> list[Source]:
    """Fetch bounded HTML text for search-returned sources only."""
    pending = [
        (index, source)
        for index, source in enumerate(sources)
        if source.metadata.get("page_content_status") == "pending"
    ]
    selected = pending[:MAX_FETCH_SOURCES]
    output = list(sources)
    with ThreadPoolExecutor(max_workers=MAX_FETCH_WORKERS) as pool:
        fetched = list(pool.map(lambda item: _fetch_one_source(item[1]), selected))
    for (index, _), source in zip(selected, fetched):
        output[index] = source
    for index, source in pending[MAX_FETCH_SOURCES:]:
        output[index] = source.model_copy(
            update={
                "metadata": {**source.metadata, "page_content_status": "skipped_limit"}
            }
        )
    logger.info(
        "source_page_fetch_counts retrieved=%d requested=%d fetched=%d unavailable=%d",
        len(sources),
        len(selected),
        sum(
            source.metadata.get("page_content_status") == "fetched" for source in output
        ),
        sum(
            source.metadata.get("page_content_status")
            not in {None, "pending", "fetched"}
            for _, source in selected
        )
        + len(pending[MAX_FETCH_SOURCES:]),
    )
    return output


class SearchTool:
    def __init__(self) -> None:
        self.settings = get_settings()

    def search(self, query: str, max_results: int | None = None) -> list[Source]:
        limit = min(max_results or self.settings.search_max_results, 50)
        with provider_operation(
            provider=self.settings.search_provider,
            operation="web_search",
            stage="research",
            max_attempts=3,
        ) as operation_context:
            if (
                self.settings.search_provider == "tavily"
                and not self.settings.tavily_api_key
            ) or (
                self.settings.search_provider == "brave"
                and not self.settings.brave_search_api_key
            ):
                operation_context.skip("credential_unconfigured")
            return self._search_with_retry(query, limit)

    @retry(
        retry=retry_if_exception_type((httpx.TimeoutException, httpx.NetworkError)),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=0.5, min=1, max=4),
        before_sleep=mark_provider_retry_scheduled,
    )
    def _search_with_retry(self, query: str, limit: int) -> list[Source]:
        if self.settings.search_provider == "tavily":
            return self._search_tavily(query, limit)
        if self.settings.search_provider == "brave":
            return self._search_brave(query, limit)
        return self._search_duckduckgo(query, limit)

    def _search_tavily(self, query: str, limit: int) -> list[Source]:
        if not self.settings.tavily_api_key:
            raise SearchError("TAVILY_API_KEY is required when SEARCH_PROVIDER=tavily.")
        response = perform_provider_request(
            lambda: httpx.post(
                "https://api.tavily.com/search",
                json={
                    "api_key": self.settings.tavily_api_key,
                    "query": query,
                    "max_results": limit,
                },
                timeout=self.settings.search_timeout_seconds,
            )
        )
        response.raise_for_status()
        try:
            payload = response.json()
            results = payload.get("results", []) if isinstance(payload, dict) else []
            return self._normalize_results(
                results if isinstance(results, list) else [],
                provider="tavily",
                limit=limit,
                url_key="url",
                title_key="title",
                snippet_key="content",
            )
        except (TypeError, ValueError):
            logger.warning("search_extraction_counts provider=tavily parse_error=1")
            raise

    def _search_brave(self, query: str, limit: int) -> list[Source]:
        if not self.settings.brave_search_api_key:
            raise SearchError(
                "BRAVE_SEARCH_API_KEY is required when SEARCH_PROVIDER=brave."
            )
        response = perform_provider_request(
            lambda: httpx.get(
                "https://api.search.brave.com/res/v1/web/search",
                params={"q": query, "count": limit},
                headers={
                    "X-Subscription-Token": self.settings.brave_search_api_key,
                    "Accept": "application/json",
                },
                timeout=self.settings.search_timeout_seconds,
            )
        )
        response.raise_for_status()
        try:
            payload = response.json()
            web = payload.get("web", {}) if isinstance(payload, dict) else {}
            results = web.get("results", []) if isinstance(web, dict) else []
            return self._normalize_results(
                results if isinstance(results, list) else [],
                provider="brave",
                limit=limit,
                url_key="url",
                title_key="title",
                snippet_key="description",
            )
        except (TypeError, ValueError):
            logger.warning("search_extraction_counts provider=brave parse_error=1")
            raise

    @staticmethod
    def _normalize_results(
        results: list[object],
        *,
        provider: str,
        limit: int,
        url_key: str,
        title_key: str,
        snippet_key: str,
    ) -> list[Source]:
        parsed: list[Source] = []
        rejected = 0
        for result in results:
            if not isinstance(result, dict):
                rejected += 1
                continue
            url = result.get(url_key)
            title = result.get(title_key) or ""
            snippet = result.get(snippet_key) or ""
            if not isinstance(url, str) or not _valid_http_url(url):
                rejected += 1
                continue
            title = html.unescape(str(title)).strip() or (urlsplit(url).hostname or url)
            if _is_navigation_result(url, title):
                rejected += 1
                continue
            parsed.append(
                Source(
                    url=url.strip(),
                    title=title,
                    snippet=html.unescape(str(snippet)).strip(),
                    provider=provider,
                    metadata={
                        "retrieved_by": provider,
                        "original_url": url.strip(),
                        "page_content_status": "pending",
                    },
                )
            )
        deduplicated: list[Source] = []
        seen: set[str] = set()
        for source in parsed:
            key = _canonical_result_url(source.url)
            if key in seen:
                continue
            seen.add(key)
            deduplicated.append(source)
        retained = deduplicated[:limit]
        logger.info(
            "search_extraction_counts provider=%s retrieved=%d parsed=%d rejected=%d deduplicated=%d retained=%d",
            provider,
            len(results),
            len(parsed),
            rejected,
            len(parsed) - len(deduplicated),
            len(retained),
        )
        return retained

    def _search_duckduckgo(self, query: str, limit: int) -> list[Source]:
        response = perform_provider_request(
            lambda: httpx.get(
                f"https://html.duckduckgo.com/html/?q={quote_plus(query)}",
                headers={"User-Agent": "NexusAI/1.0 research assistant"},
                timeout=self.settings.search_timeout_seconds,
                follow_redirects=True,
            )
        )
        response.raise_for_status()
        parser = _DuckDuckGoParser()
        try:
            parser.feed(response.text)
            results = parser.finish()
        except (AssertionError, ValueError):
            logger.warning("search_extraction_counts provider=duckduckgo parse_error=1")
            raise
        normalized = []
        for item in results:
            raw_url = item.get("url", "")
            try:
                redirect_url = urljoin("https://html.duckduckgo.com", raw_url)
                parsed_redirect = urlsplit(redirect_url)
                redirect_host = (parsed_redirect.hostname or "").casefold()
                if redirect_host == "duckduckgo.com" or redirect_host.endswith(
                    ".duckduckgo.com"
                ):
                    target = parse_qs(parsed_redirect.query).get("uddg", [])
                    if target:
                        raw_url = target[0]
            except (TypeError, ValueError):
                raw_url = ""
            normalized.append(
                {
                    "url": raw_url,
                    "title": item.get("title", ""),
                    "snippet": item.get("snippet", ""),
                }
            )
        return self._normalize_results(
            normalized,
            provider="duckduckgo",
            limit=limit,
            url_key="url",
            title_key="title",
            snippet_key="snippet",
        )
