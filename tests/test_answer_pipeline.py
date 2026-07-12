from course_assistant.domain.models import LlmProvider, RagAnswerStatus, SearchMode
from course_assistant.generation import answer as answer_module
from course_assistant.generation.llm_router import LlmInvocationResult
from course_assistant.retrieval.results import SearchResult


def make_result(course_id: str, score: float) -> SearchResult:
    return SearchResult(
        course_id=course_id,
        score=score,
        source="hybrid",
        document=f"Document for {course_id}",
        metadata={
            "course_id": course_id,
            "code": course_id.upper(),
            "title": f"Course {course_id}",
            "faculty": "FMFI",
            "source_url": f"https://example.com/{course_id}",
        },
    )


def test_query_rewrite_failure_falls_back_to_original_query(monkeypatch) -> None:
    captured: dict[str, str] = {}

    def fake_retrieve_courses(
        bm25_query: str,
        vector_query: str,
        top_k: int,
        search_mode: SearchMode,
    ):
        captured["bm25_query"] = bm25_query
        captured["vector_query"] = vector_query
        return [make_result("course-1", 0.9)]

    def fake_invoke_prompt_with_fallback(prompt, variables, preferred_provider=None):
        if "context" in variables:
            return LlmInvocationResult(
                provider=LlmProvider.OLLAMA,
                model_name="qwen3:8b",
                content="Relevant answer.",
            )
        raise RuntimeError("rewrite failed")

    monkeypatch.setattr(answer_module, "retrieve_courses", fake_retrieve_courses)
    monkeypatch.setattr(
        answer_module,
        "invoke_prompt_with_fallback",
        fake_invoke_prompt_with_fallback,
    )

    answer = answer_module.answer_course_query(
        query="machine learning",
        top_k=1,
        search_mode=SearchMode.HYBRID,
        llm_provider=LlmProvider.OLLAMA,
        rewrite_enabled=True,
    )

    assert captured["bm25_query"] == "machine learning"
    assert captured["vector_query"] == "machine learning"
    assert answer.status == RagAnswerStatus.ANSWERED


def test_rerank_failure_keeps_retriever_order(monkeypatch) -> None:
    results = [
        make_result("course-a", 0.9),
        make_result("course-b", 0.8),
    ]

    def fake_retrieve_courses(
        bm25_query: str,
        vector_query: str,
        top_k: int,
        search_mode: SearchMode,
    ):
        return results

    def fake_invoke_prompt_with_fallback(prompt, variables, preferred_provider=None):
        if "candidates" in variables:
            raise RuntimeError("rerank failed")
        raise AssertionError("answer generation should be disabled in this test")

    monkeypatch.setattr(answer_module, "retrieve_courses", fake_retrieve_courses)
    monkeypatch.setattr(
        answer_module,
        "invoke_prompt_with_fallback",
        fake_invoke_prompt_with_fallback,
    )
    monkeypatch.setattr(
        answer_module,
        "select_relevant_results",
        lambda query, results, top_k, search_mode: results[:top_k],
    )

    answer = answer_module.answer_course_query(
        query="databases",
        top_k=2,
        search_mode=SearchMode.HYBRID,
        rerank_enabled=True,
        answer_generation_enabled=False,
    )

    assert answer.status == RagAnswerStatus.RESULTS_ONLY
    assert [source.course_id for source in answer.sources] == ["course-a", "course-b"]


def test_generation_failure_returns_ranked_results(monkeypatch) -> None:
    def fake_retrieve_courses(
        bm25_query: str,
        vector_query: str,
        top_k: int,
        search_mode: SearchMode,
    ):
        return [make_result("course-1", 0.9), make_result("course-2", 0.8)]

    def fake_invoke_prompt_with_fallback(prompt, variables, preferred_provider=None):
        raise RuntimeError("generation failed")

    monkeypatch.setattr(answer_module, "retrieve_courses", fake_retrieve_courses)
    monkeypatch.setattr(
        answer_module,
        "invoke_prompt_with_fallback",
        fake_invoke_prompt_with_fallback,
    )
    monkeypatch.setattr(
        answer_module,
        "select_relevant_results",
        lambda query, results, top_k, search_mode: results[:top_k],
    )

    answer = answer_module.answer_course_query(
        query="computer vision",
        top_k=2,
        search_mode=SearchMode.HYBRID,
    )

    assert answer.status == RagAnswerStatus.LLM_ERROR
    assert [source.course_id for source in answer.sources] == ["course-1", "course-2"]


def test_rerank_enabled_returns_only_kept_sources(monkeypatch) -> None:
    retrieved_results = [
        make_result("course-a", 0.9),
        make_result("course-b", 0.8),
        make_result("course-c", 0.7),
    ]

    def fake_retrieve_courses(
        bm25_query: str,
        vector_query: str,
        top_k: int,
        search_mode: SearchMode,
    ):
        return retrieved_results

    def fake_rerank_results(query: str, results: list[SearchResult], llm_provider=None):
        reranked = [
            make_result("course-b", 0.8),
            make_result("course-a", 0.9),
            make_result("course-c", 0.7),
        ]
        labeled = [
            ("course-b", answer_module.RelevanceLabel.MEDIUM),
            ("course-a", answer_module.RelevanceLabel.HIGH),
            ("course-c", answer_module.RelevanceLabel.IRRELEVANT),
        ]
        return reranked, labeled, "qwen3:8b"

    monkeypatch.setattr(answer_module, "retrieve_courses", fake_retrieve_courses)
    monkeypatch.setattr(answer_module, "rerank_results", fake_rerank_results)

    answer = answer_module.answer_course_query(
        query="databases",
        top_k=2,
        search_mode=SearchMode.HYBRID,
        rerank_enabled=True,
        answer_generation_enabled=False,
    )

    assert answer.status == RagAnswerStatus.RESULTS_ONLY
    assert [source.course_id for source in answer.sources] == ["course-b", "course-a"]
    assert [source.relevance_label for source in answer.sources] == [
        answer_module.RelevanceLabel.MEDIUM,
        answer_module.RelevanceLabel.HIGH,
    ]


def test_answer_generation_disabled_returns_results_without_calling_llm(monkeypatch) -> None:
    def fake_retrieve_courses(
        bm25_query: str,
        vector_query: str,
        top_k: int,
        search_mode: SearchMode,
    ):
        return [make_result("course-1", 0.9), make_result("course-2", 0.8)]

    def fake_invoke_prompt_with_fallback(prompt, variables, preferred_provider=None):
        raise AssertionError("LLM should not be called when answer generation is disabled.")

    monkeypatch.setattr(answer_module, "retrieve_courses", fake_retrieve_courses)
    monkeypatch.setattr(
        answer_module,
        "invoke_prompt_with_fallback",
        fake_invoke_prompt_with_fallback,
    )
    monkeypatch.setattr(
        answer_module,
        "select_relevant_results",
        lambda query, results, top_k, search_mode: results[:top_k],
    )

    answer = answer_module.answer_course_query(
        query="computer vision",
        top_k=2,
        search_mode=SearchMode.HYBRID,
        answer_generation_enabled=False,
    )

    assert answer.status == RagAnswerStatus.RESULTS_ONLY
    assert [source.course_id for source in answer.sources] == ["course-1", "course-2"]
