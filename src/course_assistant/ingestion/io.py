import json
from pathlib import Path

from course_assistant.domain.models import Course


def load_courses_jsonl(path: str | Path) -> list[Course]:
    courses = []
    with Path(path).open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                courses.append(Course.model_validate_json(line))
    return courses


def save_courses_jsonl(courses: list[Course], path: str | Path) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        for course in courses:
            file.write(course.model_dump_json(ensure_ascii=False) + "\n")
