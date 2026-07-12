import pytest

from course_assistant.domain.models import RelevanceLabel
from course_assistant.generation.answer import (
    filter_reranked_results,
    parse_rerank_labels,
    rerank_json_payload,
)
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
        },
    )


def test_rerank_json_payload_parses_results_object() -> None:
    raw_output = """
    {
      "results": [
        {"course_id": "course-a", "relevance": "high"},
        {"course_id": "course-b", "relevance": "medium"}
      ]
    }
    """

    parsed = rerank_json_payload(raw_output)

    assert parsed == [
        {"course_id": "course-a", "relevance": "high"},
        {"course_id": "course-b", "relevance": "medium"},
    ]


def test_rerank_json_payload_extracts_json_array_from_wrapped_text() -> None:
    raw_output = """
    Here are the reranked results:
    [
      {"course_id": "course-a", "relevance": "high"},
      {"course_id": "course-b", "relevance": "medium"}
    ]
    """

    parsed = rerank_json_payload(raw_output)

    assert [item["course_id"] for item in parsed] == ["course-a", "course-b"]


def test_rerank_json_payload_raises_on_invalid_output() -> None:
    with pytest.raises(ValueError, match="valid JSON"):
        rerank_json_payload("not json at all")


def test_parse_rerank_labels_keeps_only_valid_course_ids_and_labels() -> None:
    raw_output = """
    [
      {"course_id": "course-a", "relevance": "high"},
      {"course_id": "course-b", "relevance": "medium"},
      {"course_id": "course-c", "relevance": "irrelevant"},
      {"course_id": "course-d", "relevance": "unknown"},
      {"course_id": "", "relevance": "high"}
    ]
    """

    labeled = parse_rerank_labels(raw_output)

    assert labeled == [
        ("course-a", RelevanceLabel.HIGH),
        ("course-b", RelevanceLabel.MEDIUM),
        ("course-c", RelevanceLabel.IRRELEVANT),
    ]


def test_parse_rerank_labels_raises_when_no_valid_items_are_present() -> None:
    raw_output = """
    [
      {"course_id": "", "relevance": "high"},
      {"course_id": "course-x", "relevance": "unknown"}
    ]
    """

    with pytest.raises(ValueError, match="no valid labeled items"):
        parse_rerank_labels(raw_output)


def test_filter_reranked_results_keeps_only_high_and_medium_labels() -> None:
    results = [
        make_result("course-a", 0.9),
        make_result("course-b", 0.8),
        make_result("course-c", 0.7),
    ]
    labeled_course_ids = [
        ("course-c", RelevanceLabel.IRRELEVANT),
        ("course-a", RelevanceLabel.HIGH),
        ("course-b", RelevanceLabel.MEDIUM),
    ]

    filtered = filter_reranked_results(results, labeled_course_ids, top_k=3)

    assert [result.course_id for result in filtered] == ["course-a", "course-b"]
    assert filtered[0].metadata["relevance_label"] == RelevanceLabel.HIGH.value
    assert filtered[1].metadata["relevance_label"] == RelevanceLabel.MEDIUM.value


def test_filter_reranked_results_respects_top_k() -> None:
    results = [
        make_result("course-a", 0.9),
        make_result("course-b", 0.8),
        make_result("course-c", 0.7),
    ]
    labeled_course_ids = [
        ("course-a", RelevanceLabel.HIGH),
        ("course-b", RelevanceLabel.MEDIUM),
        ("course-c", RelevanceLabel.HIGH),
    ]

    filtered = filter_reranked_results(results, labeled_course_ids, top_k=2)

    assert [result.course_id for result in filtered] == ["course-a", "course-b"]
