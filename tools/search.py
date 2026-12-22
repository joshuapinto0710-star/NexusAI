import html
import re
from urllib.parse import quote_plus, unquote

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


class Source(BaseModel):
    url: str
    title: str
    snippet: str = ""
    provider: str
    metadata: dict[str, str] = Field(default_factory=dict)


class SearchError(RuntimeError):
    pass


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
        return [
            Source(
                url=item["url"],
                title=item.get("title") or item["url"],
                snippet=item.get("content") or "",
                provider="tavily",
                metadata={
                    "score": str(item.get("score", "")),
                    "retrieved_by": "tavily",
                },
            )
            for item in response.json().get("results", [])
        ]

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
        results = response.json().get("web", {}).get("results", [])
        return [
            Source(
                url=item["url"],
                title=item.get("title") or item["url"],
                snippet=item.get("description") or "",
                provider="brave",
                metadata={"retrieved_by": "brave"},
            )
            for item in results
        ]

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
        text = response.text
        sources: list[Source] = []
        blocks = re.findall(
            r'<a[^>]+class="result__a"[^>]+href="([^"]+)"[^>]*>(.*?)</a>'
            r'(?:.*?<a[^>]+class="result__snippet"[^>]*>(.*?)</a>)?',
            text,
            flags=re.IGNORECASE | re.DOTALL,
        )
        for raw_url, raw_title, raw_snippet in blocks:
            match = re.search(r"uddg=([^&]+)", raw_url)
            if match:
                raw_url = unquote(match.group(1))
            title = html.unescape(re.sub("<[^>]+>", "", raw_title)).strip()
            snippet = html.unescape(re.sub("<[^>]+>", "", raw_snippet or "")).strip()
            if title and raw_url.startswith(("http://", "https://")):
                sources.append(
                    Source(
                        url=raw_url,
                        title=title,
                        snippet=snippet,
                        provider="duckduckgo",
                        metadata={"retrieved_by": "duckduckgo"},
                    )
                )
            if len(sources) >= limit:
                break
        return sources
