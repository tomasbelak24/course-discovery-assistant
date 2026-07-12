import os
from functools import lru_cache

from dotenv import load_dotenv


DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_OLLAMA_MODEL = "qwen3:8b"
DEFAULT_TEMPERATURE = 0.0
DEFAULT_REASONING = False


class OllamaConfigError(RuntimeError):
    pass


def get_ollama_base_url() -> str:
    load_dotenv()
    return os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL).rstrip("/")


def get_ollama_model() -> str:
    load_dotenv()
    return os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)


def get_ollama_temperature() -> float:
    load_dotenv()
    raw_value = os.getenv("OLLAMA_TEMPERATURE")
    return float(raw_value) if raw_value else DEFAULT_TEMPERATURE


def get_ollama_reasoning() -> bool:
    load_dotenv()
    raw_value = os.getenv("OLLAMA_REASONING")
    return raw_value.lower() == "true" if raw_value else DEFAULT_REASONING


@lru_cache(maxsize=1)
def get_ollama_chat_model():
    try:
        from langchain_ollama import ChatOllama
    except ImportError as error:
        raise ImportError(
            "Local Ollama support requires langchain-ollama. "
            'Install project dependencies with: python -m pip install -e ".[dev]"'
        ) from error

    return ChatOllama(
        model=get_ollama_model(),
        base_url=get_ollama_base_url(),
        temperature=get_ollama_temperature(),
        reasoning=get_ollama_reasoning()
    )
