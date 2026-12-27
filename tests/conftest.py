import pytest

from src.config import get_settings


@pytest.fixture(autouse=True)
def isolated_settings(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("TAVILY_API_KEY", "")
    monkeypatch.setenv("BRAVE_SEARCH_API_KEY", "")
    monkeypatch.setenv("SEARCH_PROVIDER", "duckduckgo")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
