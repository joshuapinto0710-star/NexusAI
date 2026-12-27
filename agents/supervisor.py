from pydantic import BaseModel, ConfigDict, field_validator

from src.config import get_settings
from src.llm import invoke_structured


class ResearchPlan(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    search_queries: list[str]
    rationale: str

    @field_validator("search_queries")
    @classmethod
    def require_search_queries(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("At least one search query is required.")
        return value


def supervise(query: str) -> tuple[list[str], str]:
    settings = get_settings()
    if not getattr(settings, "gemini_api_key", None):
        clean = " ".join(query.split())
        return [
            clean,
            f"{clean} sources evidence",
        ], (
            "Deterministic query planning used because GEMINI_API_KEY is not configured."
        )
    plan = invoke_structured(
        "Return exactly one JSON object matching the response schema, with the "
        "required search_queries and rationale fields. The top-level response must "
        "be an object, never an array. Create 2-4 focused search queries.",
        f"Research question: {query}",
        ResearchPlan,
        stage="supervisor",
    )
    return plan.search_queries[:4], plan.rationale
