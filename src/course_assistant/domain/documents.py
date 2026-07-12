from typing import Any

from langchain_core.documents import Document

from course_assistant.domain.models import Course


def course_metadata(course: Course) -> dict[str, Any]:
    return {
        "course_id": course.course_id,
        "code": course.code,
        "title": course.title,
        "source_url": course.source_url,
        "university": course.university,
        "faculty": course.faculty,
        "academic_year": course.academic_year,
        "credits": course.credits,
        "study_level": course.study_level,
    }


def course_to_document(course: Course) -> Document:
    return Document(
        page_content=course.search_text(),
        metadata=course_metadata(course),
    )


def courses_to_documents(courses: list[Course]) -> list[Document]:
    return [course_to_document(course) for course in courses]
