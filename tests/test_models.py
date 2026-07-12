from course_assistant.domain.models import (
    Course,
    GradeDistribution,
    RecommendedSemester,
    Teacher,
)


def test_create_minimal_valid_course() -> None:
    course = Course(
        course_id="course-1",
        code="CS101",
        title="Introduction to Computer Science",
        source_url="https://example.edu/courses/cs101",
    )

    assert course.course_id == "course-1"
    assert course.code == "CS101"
    assert course.title == "Introduction to Computer Science"
    assert course.source_url == "https://example.edu/courses/cs101"


def test_create_course_with_recommended_semester() -> None:
    course = Course(
        course_id="course-1",
        code="CS101",
        title="Introduction to Computer Science",
        source_url="https://example.edu/courses/cs101",
        recommended_semesters=[
            RecommendedSemester(
                program_code="CS",
                program_name="Computer Science",
                semester="1",
                raw_text="Computer Science, semester 1",
            )
        ],
    )

    assert len(course.recommended_semesters) == 1
    assert course.recommended_semesters[0].program_code == "CS"
    assert course.recommended_semesters[0].raw_text == "Computer Science, semester 1"


def test_create_course_with_teacher() -> None:
    course = Course(
        course_id="course-1",
        code="CS101",
        title="Introduction to Computer Science",
        source_url="https://example.edu/courses/cs101",
        teachers=[
            Teacher(
                name="Ada Lovelace",
                role="Lecturer",
                profile_url="https://example.edu/people/ada-lovelace",
            )
        ],
    )

    assert len(course.teachers) == 1
    assert course.teachers[0].name == "Ada Lovelace"
    assert course.teachers[0].role == "Lecturer"


def test_create_course_with_grade_distribution() -> None:
    course = Course(
        course_id="course-1",
        code="CS101",
        title="Introduction to Computer Science",
        source_url="https://example.edu/courses/cs101",
        grade_distribution=GradeDistribution(a=25.0, b=30.0, fx=5.0, total_count=60),
    )

    assert course.grade_distribution is not None
    assert course.grade_distribution.a == 25.0
    assert course.grade_distribution.total_count == 60


def test_search_text_includes_important_fields() -> None:
    course = Course(
        course_id="course-1",
        code="DRAW101",
        title="Introduction to Drawing",
        source_url="https://example.edu/courses/draw101",
        prerequisites="No previous drawing experience required.",
        learning_outcomes="Students can sketch objects from observation.",
        syllabus="Line, shape, perspective, shading, and composition.",
    )

    search_text = course.search_text()

    assert "Introduction to Drawing" in search_text
    assert "No previous drawing experience required." in search_text
    assert "Students can sketch objects from observation." in search_text
    assert "Line, shape, perspective, shading, and composition." in search_text


def test_search_text_handles_optional_none_fields() -> None:
    course = Course(
        course_id="course-1",
        code="AI101",
        title="Introduction to AI",
        source_url="https://example.edu/courses/ai101",
        faculty=None,
        study_level=None,
        prerequisites=None,
        content_prerequisites=None,
        learning_outcomes=None,
        syllabus=None,
    )

    search_text = course.search_text()

    assert "Introduction to AI" in search_text
    assert search_text == "Introduction to AI"
