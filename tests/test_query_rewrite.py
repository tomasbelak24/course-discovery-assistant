from course_assistant.domain.models import SearchMode
from course_assistant.generation import answer as answer_module


def test_resolve_rewritten_queries_returns_original_query_when_disabled() -> None:
    rewritten = answer_module.resolve_rewritten_queries(
        query="machine learning",
        search_mode=SearchMode.HYBRID,
        rewrite_enabled=False,
    )

    assert rewritten.bm25_query == "machine learning"
    assert rewritten.vector_query == "machine learning"


def test_hybrid_mode_uses_both_rewrite_branches(monkeypatch) -> None:
    calls: list[str] = []

    def fake_bm25_rewrite(query: str, llm_provider=None) -> str:
        calls.append("bm25")
        return "bm25 rewritten"

    def fake_vector_rewrite(query: str, llm_provider=None) -> str:
        calls.append("vector")
        return "vector rewritten"

    monkeypatch.setattr(answer_module, "rewrite_query_for_bm25", fake_bm25_rewrite)
    monkeypatch.setattr(answer_module, "rewrite_query_for_vector", fake_vector_rewrite)

    rewritten = answer_module.resolve_rewritten_queries(
        query="databases",
        search_mode=SearchMode.HYBRID,
        rewrite_enabled=True,
    )

    assert calls == ["bm25", "vector"]
    assert rewritten.bm25_query == "bm25 rewritten"
    assert rewritten.vector_query == "vector rewritten"


def test_bm25_mode_only_uses_bm25_rewrite(monkeypatch) -> None:
    calls: list[str] = []

    def fake_bm25_rewrite(query: str, llm_provider=None) -> str:
        calls.append("bm25")
        return "bm25 rewritten"

    def fake_vector_rewrite(query: str, llm_provider=None) -> str:
        calls.append("vector")
        return "vector rewritten"

    monkeypatch.setattr(answer_module, "rewrite_query_for_bm25", fake_bm25_rewrite)
    monkeypatch.setattr(answer_module, "rewrite_query_for_vector", fake_vector_rewrite)

    rewritten = answer_module.resolve_rewritten_queries(
        query="databases",
        search_mode=SearchMode.BM25,
        rewrite_enabled=True,
    )

    assert calls == ["bm25"]
    assert rewritten.bm25_query == "bm25 rewritten"
    assert rewritten.vector_query == "databases"


def test_vector_mode_only_uses_vector_rewrite(monkeypatch) -> None:
    calls: list[str] = []

    def fake_bm25_rewrite(query: str, llm_provider=None) -> str:
        calls.append("bm25")
        return "bm25 rewritten"

    def fake_vector_rewrite(query: str, llm_provider=None) -> str:
        calls.append("vector")
        return "vector rewritten"

    monkeypatch.setattr(answer_module, "rewrite_query_for_bm25", fake_bm25_rewrite)
    monkeypatch.setattr(answer_module, "rewrite_query_for_vector", fake_vector_rewrite)

    rewritten = answer_module.resolve_rewritten_queries(
        query="databases",
        search_mode=SearchMode.VECTOR,
        rewrite_enabled=True,
    )

    assert calls == ["vector"]
    assert rewritten.bm25_query == "databases"
    assert rewritten.vector_query == "vector rewritten"


def test_one_rewrite_branch_can_fail_without_breaking_the_other(monkeypatch) -> None:
    def fake_bm25_rewrite(query: str, llm_provider=None) -> str:
        raise RuntimeError("bm25 rewrite failed")

    def fake_vector_rewrite(query: str, llm_provider=None) -> str:
        return "vector rewritten"

    monkeypatch.setattr(answer_module, "rewrite_query_for_bm25", fake_bm25_rewrite)
    monkeypatch.setattr(answer_module, "rewrite_query_for_vector", fake_vector_rewrite)

    rewritten = answer_module.resolve_rewritten_queries(
        query="machine learning",
        search_mode=SearchMode.HYBRID,
        rewrite_enabled=True,
    )

    assert rewritten.bm25_query == "machine learning"
    assert rewritten.vector_query == "vector rewritten"
