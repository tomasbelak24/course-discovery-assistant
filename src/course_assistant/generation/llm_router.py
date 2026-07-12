import os
import logging
from collections.abc import Iterable

from dotenv import load_dotenv
from pydantic import BaseModel

from course_assistant.domain.models import LlmProvider
from course_assistant.generation.langchain_openrouter import (
    get_openrouter_chat_model,
    get_openrouter_model,
)
from course_assistant.generation.local_ollama import (
    get_ollama_chat_model,
    get_ollama_model,
)


logger = logging.getLogger(__name__)


class LlmInvocationResult(BaseModel):
    provider: LlmProvider
    model_name: str
    content: str


class LlmRouterError(RuntimeError):
    pass


def resolve_provider(provider: LlmProvider | str | None) -> LlmProvider:
    if provider is None:
        return get_default_provider()
    if isinstance(provider, LlmProvider):
        return provider
    return LlmProvider(provider.strip().lower())


def get_default_provider() -> LlmProvider:
    load_dotenv()
    raw_value = os.getenv("LLM_PROVIDER", LlmProvider.OLLAMA.value)
    return resolve_provider(raw_value)


def get_fallback_provider() -> LlmProvider | None:
    load_dotenv()
    raw_value = os.getenv("LLM_FALLBACK_PROVIDER", "").strip().lower()
    if not raw_value:
        return None
    return resolve_provider(raw_value)


def get_provider_sequence(
    preferred_provider: LlmProvider | str | None = None,
) -> list[LlmProvider]:
    providers: list[LlmProvider] = []
    seen: set[LlmProvider] = set()

    for provider in [resolve_provider(preferred_provider), get_fallback_provider()]:
        if provider is None or provider in seen:
            continue
        providers.append(provider)
        seen.add(provider)

    return providers


def get_chat_model(provider: LlmProvider):
    if provider == LlmProvider.OPENROUTER:
        return get_openrouter_chat_model(), get_openrouter_model()

    if provider == LlmProvider.OLLAMA:
        return get_ollama_chat_model(), get_ollama_model()

    raise ValueError(f"Unsupported LLM provider: {provider}")


def _normalize_content(content: object) -> str:
    if isinstance(content, str):
        return content.strip()

    if isinstance(content, Iterable):
        parts = [str(part).strip() for part in content if str(part).strip()]
        return "\n".join(parts).strip()

    return str(content).strip()


def invoke_prompt_with_fallback(
    prompt,
    variables: dict[str, object],
    preferred_provider: LlmProvider | str | None = None,
) -> LlmInvocationResult:
    errors: list[str] = []
    logger.debug("Invoking LLM prompt with fallback.")

    for provider in get_provider_sequence(preferred_provider):
        try:
            llm, model_name = get_chat_model(provider)
            chain = prompt | llm
            response = chain.invoke(variables)
            content = _normalize_content(getattr(response, "content", response))
            if not content:
                logger.warning("LLM response from provider %s was empty.", provider.value)
                raise RuntimeError("LLM response was empty.")
            logger.info(
                "LLM invocation succeeded for provider %s with model %s.",
                provider.value,
                model_name,
            )
            logger.debug("LLM response content: %s", content)
            return LlmInvocationResult(
                provider=provider,
                model_name=model_name,
                content=content,
            )
        except Exception as error:
            logger.warning(
                "LLM invocation failed for provider %s: %s",
                provider.value,
                error,
            )
            errors.append(f"{provider.value}: {error}")

    raise LlmRouterError("All configured LLM providers failed:\n" + "\n".join(errors))
