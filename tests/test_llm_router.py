from course_assistant.domain.models import LlmProvider
from course_assistant.generation import llm_router


def test_get_default_provider_uses_ollama_when_env_is_missing(monkeypatch) -> None:
    monkeypatch.delenv("LLM_PROVIDER", raising=False)

    assert llm_router.get_default_provider() == LlmProvider.OLLAMA


def test_get_default_provider_reads_env_value(monkeypatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "openrouter")

    assert llm_router.get_default_provider() == LlmProvider.OPENROUTER


def test_get_fallback_provider_returns_none_for_empty_env(monkeypatch) -> None:
    monkeypatch.delenv("LLM_FALLBACK_PROVIDER", raising=False)

    assert llm_router.get_fallback_provider() is None


def test_get_fallback_provider_reads_env_value(monkeypatch) -> None:
    monkeypatch.setenv("LLM_FALLBACK_PROVIDER", "openrouter")

    assert llm_router.get_fallback_provider() == LlmProvider.OPENROUTER


def test_get_provider_sequence_avoids_duplicates(monkeypatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("LLM_FALLBACK_PROVIDER", "ollama")

    providers = llm_router.get_provider_sequence()

    assert providers == [LlmProvider.OLLAMA]


def test_preferred_provider_overrides_default_and_keeps_fallback(monkeypatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("LLM_FALLBACK_PROVIDER", "openrouter")

    providers = llm_router.get_provider_sequence(preferred_provider=LlmProvider.OPENROUTER)

    assert providers == [LlmProvider.OPENROUTER]


def test_preferred_provider_with_different_fallback_returns_both(monkeypatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("LLM_FALLBACK_PROVIDER", "openrouter")

    providers = llm_router.get_provider_sequence(preferred_provider=LlmProvider.OLLAMA)

    assert providers == [LlmProvider.OLLAMA, LlmProvider.OPENROUTER]
