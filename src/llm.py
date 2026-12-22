from typing import TypeVar

import httpx
from groq import APIConnectionError, APIStatusError
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_groq import ChatGroq
from pydantic import BaseModel
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from src.config import get_settings
from src.provider_telemetry import (
    ProviderAttemptTransport,
    ProviderStage,
    mark_provider_retry_scheduled,
    provider_operation,
)

T = TypeVar("T", bound=BaseModel)


def _retryable_provider_error(exc: BaseException) -> bool:
    if isinstance(
        exc, (httpx.TimeoutException, httpx.NetworkError, APIConnectionError)
    ):
        return True
    if isinstance(exc, APIStatusError):
        return exc.status_code in {408, 409, 429} or exc.status_code >= 500
    return False


class LLMConfigurationError(RuntimeError):
    pass


def create_llm(*, http_client: httpx.Client | None = None) -> BaseChatModel:
    settings = get_settings()
    if not settings.groq_api_key:
        raise LLMConfigurationError(
            "GROQ_API_KEY is not configured. Add it to the local .env file."
        )
    options = {
        "model": settings.groq_model,
        "temperature": settings.groq_temperature,
        "timeout": settings.groq_timeout_seconds,
        "max_retries": settings.groq_max_retries,
    }
    if http_client is not None:
        options["http_client"] = http_client
    return ChatGroq(
        api_key=settings.groq_api_key,
        **options,
    )


@retry(
    retry=retry_if_exception(_retryable_provider_error),
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    before_sleep=mark_provider_retry_scheduled,
)
def _invoke_structured_with_retry(
    system_prompt: str,
    user_prompt: str,
    schema: type[T],
) -> T:
    with httpx.Client(transport=ProviderAttemptTransport()) as http_client:
        llm = create_llm(http_client=http_client).with_structured_output(schema)
        response = llm.invoke(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
        )
    if isinstance(response, schema):
        return response
    return schema.model_validate(response)


def invoke_structured(
    system_prompt: str,
    user_prompt: str,
    schema: type[T],
    *,
    stage: ProviderStage = "analysis",
) -> T:
    settings = get_settings()
    max_attempts = 3 * (settings.groq_max_retries + 1)
    with provider_operation(
        provider="groq",
        operation="structured_llm_invocation",
        stage=stage,
        max_attempts=max_attempts,
    ):
        return _invoke_structured_with_retry(
            system_prompt,
            user_prompt,
            schema,
        )
