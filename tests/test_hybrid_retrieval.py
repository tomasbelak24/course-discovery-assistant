import pytest

from course_assistant.generation.answer import (
    merge_search_results,
    reciprocal_rank_fusion,
)
from course_assistant.retrieval.results import SearchResult


def make_result(
    course_id: str,
    score: float,
    source: str,
    *,
    document: str | None = None,
    metadata: dict | None = None,
    matched_terms: list[str] | None = None,
) -> SearchResult:
    return SearchResult(
        course_id=course_id,
        score=score,
        source=source,
        document=document,
        metadata=metadata or {},
        matched_terms=matched_terms or [],
    )


def test_merge_search_results_preserves_primary_and_fills_missing_fields() -> None:
    primary = make_result(
        "course-1",
        0.9,
        "bm25",
        document="Primary document",
        metadata={"title": "Primary title", "faculty": "FMFI"},
        matched_terms=["sql"],
    )
    secondary = make_result(
        "course-1",
        0.8,
        "vector",
        document="Secondary document",
        metadata={"title": "Secondary title", "source_url": "https://example.com"},
        matched_terms=["databases", "sql"],
    )

    merged = merge_search_results(primary, secondary)

    assert merged.document == "Primary document"
    assert merged.metadata == {
        "title": "Primary title",
        "faculty": "FMFI",
        "source_url": "https://example.com",
    }
    assert merged.matched_terms == ["sql", "databases"]


def test_reciprocal_rank_fusion_deduplicates_and_merges_results() -> None:
    bm25_results = [
        make_result(
            "course-a",
            1.0,
            "bm25",
            document="BM25 document",
            metadata={"title": "Databases", "faculty": "FMFI"},
            matched_terms=["sql"],
        ),
        make_result("course-b", 0.5, "bm25"),
    ]
    vector_results = [
        make_result(
            "course-a",
            0.9,
            "vector",
            metadata={"source_url": "https://example.com/course-a"},
            matched_terms=["databases"],
        ),
        make_result("course-c", 0.8, "vector"),
    ]

    fused = reciprocal_rank_fusion(
        bm25_results=bm25_results,
        vector_results=vector_results,
        top_k=3,
    )

    assert [result.course_id for result in fused] == ["course-a", "course-b", "course-c"]
    assert fused[0].source == "hybrid"
    assert fused[0].metadata == {
        "title": "Databases",
        "faculty": "FMFI",
        "source_url": "https://example.com/course-a",
    }
    assert fused[0].document == "BM25 document"
    assert fused[0].matched_terms == ["sql", "databases"]


def test_reciprocal_rank_fusion_respects_weights_and_top_k() -> None:
    bm25_results = [
        make_result("course-a", 1.0, "bm25"),
        make_result("course-b", 0.8, "bm25"),
    ]
    vector_results = [
        make_result("course-c", 1.0, "vector"),
        make_result("course-a", 0.9, "vector"),
    ]

    fused = reciprocal_rank_fusion(
        bm25_results=bm25_results,
        vector_results=vector_results,
        top_k=2,
        weights=(0.2, 0.8),
        rrf_k=1,
    )

    assert [result.course_id for result in fused] == ["course-c", "course-a"]
    assert all(result.source == "hybrid" for result in fused)
    assert fused[0].score > fused[1].score


def test_reciprocal_rank_fusion_uses_expected_rrf_score_formula() -> None:
    fused = reciprocal_rank_fusion(
        bm25_results=[make_result("course-a", 1.0, "bm25")],
        vector_results=[make_result("course-a", 1.0, "vector")],
        top_k=1,
        weights=(0.5, 0.5),
        rrf_k=10,
    )

    assert len(fused) == 1
    assert fused[0].score == pytest.approx((0.5 / 11) + (0.5 / 11))
