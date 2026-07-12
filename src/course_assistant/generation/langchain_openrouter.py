import os
from functools import lru_cache

from dotenv import load_dotenv


DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_OPENROUTER_MODEL = "qwen/qwen3-next-80b-a3b-instruct:free"
DEFAULT_TEMPERATURE = 0.0
DEFAULT_MAX_TOKENS = 700


class OpenRouterConfigError(RuntimeError):
    pass


def get_openrouter_api_key() -> str:
    load_dotenv()
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise OpenRouterConfigError("Missing OPENROUTER_API_KEY in .env")
    return api_key


def get_openrouter_base_url() -> str:
    load_dotenv()
    return os.getenv("OPENROUTER_BASE_URL", DEFAULT_OPENROUTER_BASE_URL).rstrip("/")


def get_openrouter_model() -> str:
    load_dotenv()
    return os.getenv("OPENROUTER_MODEL", DEFAULT_OPENROUTER_MODEL)


def get_openrouter_temperature() -> float:
    load_dotenv()
    raw_value = os.getenv("OPENROUTER_TEMPERATURE")
    return float(raw_value) if raw_value else DEFAULT_TEMPERATURE


def get_openrouter_max_tokens() -> int:
    load_dotenv()
    raw_value = os.getenv("OPENROUTER_MAX_TOKENS")
    return int(raw_value) if raw_value else DEFAULT_MAX_TOKENS


@lru_cache(maxsize=1)
def get_openrouter_chat_model():
    try:
        from langchain_openrouter import ChatOpenRouter
    except ImportError as error:
        raise ImportError(
            "LangChain OpenRouter support requires langchain-openrouter. "
            'Install project dependencies with: python -m pip install -e ".[dev]"'
        ) from error

    return ChatOpenRouter(
        api_key=get_openrouter_api_key(),
        base_url=get_openrouter_base_url(),
        model=get_openrouter_model(),
        temperature=get_openrouter_temperature(),
        max_tokens=get_openrouter_max_tokens(),
    )
