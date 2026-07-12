from pathlib import Path

from course_assistant.ingestion.io import load_courses_jsonl
from course_assistant.retrieval.keyword_search import (
    keyword_search,
    normalize_text,
    terms_match,
    tokenize,
)


SAMPLE_DATASET_PATH = Path("data/processed/sample_courses.jsonl")


def load_sample_courses():
    return load_courses_jsonl(SAMPLE_DATASET_PATH)


def test_normalize_text_removes_diacritics_lowercases_and_punctuation() -> None:
    assert normalize_text("Čo? Databázy, SQL! KRESLIŤ.") == "co databazy sql kreslit"


def test_tokenize_removes_common_slovak_stopwords() -> None:
    assert tokenize("Chcem sa naučiť niečo o databázy SQL") == ["databazy", "sql"]


def test_terms_match_handles_exact_matches() -> None:
    assert terms_match("python", "python")


def test_terms_match_handles_prefix_like_matches_for_longer_slovak_words() -> None:
    assert terms_match("kreslit", "kreslenie")


def test_keyword_search_returns_empty_list_for_empty_query() -> None:
    assert keyword_search("", load_sample_courses()) == []


def test_keyword_search_respects_top_k() -> None:
    results = keyword_search("programovanie python", load_sample_courses(), top_k=1)

    assert len(results) == 1


def test_keyword_search_returns_drawing_or_design_courses_for_drawing_query() -> None:
    results = keyword_search("chcem sa naucit kreslit", load_sample_courses())

    course_ids = {result.course_id for result in results}
    assert {"uk-art-101", "uk-des-120"} & course_ids


def test_keyword_search_returns_programming_or_ai_courses_for_python_query() -> None:
    results = keyword_search("python programovanie", load_sample_courses())

    course_ids = {result.course_id for result in results}
    assert {"uk-cs-101", "uk-ai-210"} & course_ids


def test_keyword_search_returns_database_courses_for_database_query() -> None:
    results = keyword_search("databazy sql", load_sample_courses())

    assert results
    assert results[0].course_id == "uk-db-201"


def test_keyword_search_results_are_sorted_by_score_descending() -> None:
    results = keyword_search("python programovanie", load_sample_courses())
    scores = [result.score for result in results]

    assert scores == sorted(scores, reverse=True)


def test_keyword_search_matched_terms_are_non_empty_for_positive_results() -> None:
    results = keyword_search("python programovanie", load_sample_courses())

    assert results
    assert all(result.matched_terms for result in results)
