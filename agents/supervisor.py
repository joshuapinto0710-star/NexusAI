from pydantic import BaseModel, Field

from src.config import get_settings
from src.llm import invoke_structured
from src.provider_telemetry import record_skipped_provider_fallback


class ResearchPlan(BaseModel):
    search_queries: list[str] = Field(min_length=1)
    rationale: str


def supervise(query: str) -> tuple[list[str], str]:
    settings = get_settings()
    if not settings.groq_api_key:
        record_skipped_provider_fallback(
            provider="groq",
            operation="structured_llm_invocation",
            stage="supervisor",
            max_attempts=3 * (settings.groq_max_retries + 1),
            reason="credential_unconfigured",
        )
        clean = " ".join(query.split())
        return [
            clean,
            f"{clean} sources evidence",
        ], "Deterministic query planning used because GROQ_API_KEY is not configured."
    plan = invoke_structured(
        "Create a concise research plan. Return 2-4 focused search queries.",
        f"Research question: {query}",
        ResearchPlan,
        stage="supervisor",
    )
    return plan.search_queries[:4], plan.rationale
