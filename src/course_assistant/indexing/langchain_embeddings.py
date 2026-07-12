from functools import lru_cache
import os
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv


DEFAULT_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
EMBEDDING_MODEL_ENV_VAR = "EMBEDDING_MODEL"

def get_embedding_model_name() -> str:
    load_dotenv()
    return os.getenv(EMBEDDING_MODEL_ENV_VAR, DEFAULT_EMBEDDING_MODEL)


@lru_cache(maxsize=1)
def get_langchain_embeddings() -> HuggingFaceEmbeddings:
    """Return the shared LangChain embeddings object for indexing and search."""
    return HuggingFaceEmbeddings(
        model_name=get_embedding_model_name(),
        encode_kwargs={"normalize_embeddings": True},
    )


def embed_query(text: str) -> list[float]:
    return get_langchain_embeddings().embed_query(text)


def embed_documents(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []

    return get_langchain_embeddings().embed_documents(texts)
