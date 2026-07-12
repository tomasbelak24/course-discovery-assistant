from pathlib import Path

from course_assistant.ingestion.io import load_courses_jsonl
from course_assistant.domain.models import Course


SAMPLE_DATASET_PATH = Path("data/processed/sample_courses.jsonl")


def test_sample_dataset_can_be_loaded() -> None:
    courses = load_courses_jsonl(SAMPLE_DATASET_PATH)

    assert len(courses) == 10


def test_sample_dataset_records_validate_as_courses() -> None:
    courses = load_courses_jsonl(SAMPLE_DATASET_PATH)

    assert all(isinstance(course, Course) for course in courses)


def test_sample_dataset_courses_have_required_identity_fields() -> None:
    courses = load_courses_jsonl(SAMPLE_DATASET_PATH)

    for course in courses:
        assert course.course_id
        assert course.code
        assert course.title
        assert course.source_url


def test_sample_dataset_courses_have_search_text() -> None:
    courses = load_courses_jsonl(SAMPLE_DATASET_PATH)

    for course in courses:
        assert course.search_text().strip()

