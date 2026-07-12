from course_assistant.indexing import langchain_embeddings as embeddings_module


def test_get_embedding_model_name_uses_default_when_env_missing(monkeypatch) -> None:
    monkeypatch.delenv("EMBEDDING_MODEL", raising=False)

    assert (
        embeddings_module.get_embedding_model_name()
        == embeddings_module.DEFAULT_EMBEDDING_MODEL
    )


def test_get_embedding_model_name_reads_env_value(monkeypatch) -> None:
    monkeypatch.setenv("EMBEDDING_MODEL", "sentence-transformers/test-model")

    assert embeddings_module.get_embedding_model_name() == "sentence-transformers/test-model"


def test_get_langchain_embeddings_is_cached(monkeypatch) -> None:
    created_models: list[object] = []

    class FakeEmbeddings:
        def __init__(self, *, model_name: str, encode_kwargs: dict[str, object]) -> None:
            self.model_name = model_name
            self.encode_kwargs = encode_kwargs
            created_models.append(self)

    monkeypatch.setenv("EMBEDDING_MODEL", "sentence-transformers/test-model")
    monkeypatch.setattr(embeddings_module, "HuggingFaceEmbeddings", FakeEmbeddings)
    embeddings_module.get_langchain_embeddings.cache_clear()

    try:
        first = embeddings_module.get_langchain_embeddings()
        second = embeddings_module.get_langchain_embeddings()
    finally:
        embeddings_module.get_langchain_embeddings.cache_clear()

    assert first is second
    assert len(created_models) == 1
    assert first.model_name == "sentence-transformers/test-model"
    assert first.encode_kwargs == {"normalize_embeddings": True}
