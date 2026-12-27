import pytest
from pydantic import BaseModel

from src.config import Settings, get_settings
from src.llm import LLMConfigurationError, invoke_structured


class _Response(BaseModel):
    value: str


def test_settings_validation():
    settings = Settings(search_provider="brave", max_research_iterations=3)
    assert settings.search_provider == "brave"
    assert settings.max_research_iterations == 3


def test_invalid_search_provider():
    with pytest.raises(ValueError):
        Settings(search_provider="invalid")


def test_llm_requires_gemini_api_key(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "")
    get_settings.cache_clear()
    with pytest.raises(LLMConfigurationError):
        invoke_structured("system", "user", _Response)
