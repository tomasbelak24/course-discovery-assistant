### TODO:
# pridat recommender semester parsing
# teacher parsing
# grade distribution parsing
# assesment weight parsing
# a grading scale parsing

from bs4 import BeautifulSoup
from course_assistant.domain.models import Course, GradeDistribution, Teacher, RecommendedSemester
from bs4.element import NavigableString, Tag
import re
from pathlib import Path
from urllib.parse import urlparse


FIELD_LABELS = {
    "university": ["Vysoká škola", "University"],
    "faculty": ["Fakulta", "Faculty"],
    "academic_year": ["Akademický rok", "Academic year"],

    "code": ["Kód", "Course ID", "Code"],
    "title": ["Názov predmetu", "Course title", "Title"],
    "course_web_url": ["Web stránka", "Web page"],

    "teaching_methods": [
        "Druh, rozsah a metóda vzdelávacích činností",
        "Educational activities",
    ],
    "credits": ["Počet kreditov", "Credits", "Number of credits"],
    "recommended_semesters": [
        "Odporúčaný semester štúdia",
        "Odporúčaný semester/trimester štúdia",
        "Recommended semester",
    ],
    "study_level": ["Stupeň štúdia", "Educational level", "Study level"],

    "prerequisites": [
        "Podmieňujúce predmety",
        "Required prerequisites",
        "Prerequisites",
    ],
    "content_prerequisites": [
        "Obsahová prerekvizita",
        "Odporúčané prerekvizity",
        "Recommended prerequisites",
        "Content prerequisites",
    ],

    "completion_conditions": [
        "Podmienky absolvovania predmetu",
        "Podmienky na absolvovanie predmetu",
        "Course requirements",
    ],
    "learning_outcomes": ["Výsledky vzdelávania", "Learning outcomes"],
    "syllabus": ["Stručná osnova predmetu", "Syllabus"],
    "literature": ["Odporúčaná literatúra", "Recommended literature"],
    "required_languages": [
        "Jazyk, ktorého znalosť je potrebná na absolvovanie predmetu",
        "Languages required to complete the course",
    ],
    "notes": ["Poznámky", "Notes"],
    "grade_distribution": ["Prehľad hodnotení", "Grade distribution"],
    "teachers": ["Vyučujúci", "Lecturers", "Teachers"],
    "last_updated": ["Dátum poslednej zmeny", "Last change"],
}


def get_source_language_of_infolist(url: str) -> str:
    # example url: https://sluzby.fmph.uniba.sk/infolist/en/2-ERAa-002_19.html
    
    parts = url.split("/")
    if len(parts) < 6:
        raise ValueError(f"Invalid URL format: {url} ")
    return parts[4]


def normalize_label(label: str) -> str:
    return label.replace(":", "").strip().lower()


def build_label_to_field_map() -> dict[str, str]:
    mapping = {}

    for field_name, labels in FIELD_LABELS.items():
        for label in labels:
            mapping[normalize_label(label)] = field_name

    return mapping


def extract_value_after_strong(strong: Tag) -> str | None:
    parts: list[str] = []

    for sibling in strong.next_siblings:
        if isinstance(sibling, Tag) and sibling.name == "strong":
            break

        if isinstance(sibling, NavigableString):
            parts.append(str(sibling))

        elif isinstance(sibling, Tag):
            parts.append(sibling.get_text(" ", strip=True))

    value = " ".join(parts)
    value = " ".join(value.split())
    value = value.strip(" :")

    return value or None


def course_id_from_url(source_url: str) -> str:
    path = urlparse(source_url).path
    return Path(path).stem


def parse_int(value: str | None) -> int | None:
    if not value:
        return None

    match = re.search(r"\d+", value)
    if not match:
        return None

    return int(match.group())


def parse_languages(value: str | None) -> list[str]:
    if not value:
        return []

    return [
        item.strip()
        for item in re.split(r",|;", value)
        if item.strip()
    ]


def parse_literature(value: str | None) -> list[str]:
    if not value:
        return []
    return [value]


def extract_raw_fields_from_html(html: str) -> dict[str, str]:
    soup = BeautifulSoup(html, "html.parser")
    label_to_field = build_label_to_field_map()

    raw_fields: dict[str, str] = {}

    for td in soup.find_all("td"):
        for strong in td.find_all("strong"):
            raw_label = strong.get_text(" ", strip=True)
            normalized_label = normalize_label(raw_label)

            field_name = label_to_field.get(normalized_label)
            if field_name is None:
                continue

            value = extract_value_after_strong(strong)
            if value:
                raw_fields[field_name] = value

    return raw_fields
    

def parse_infolist_html(html: str, source_url: str) -> Course:
    raw = extract_raw_fields_from_html(html)
    course_id = course_id_from_url(source_url)

    return Course(
        course_id=course_id,
        code=raw.get("code") or course_id,
        title=raw.get("title") or course_id,
        source_url=source_url,
        university=raw.get("university"),
        faculty=raw.get("faculty"),
        academic_year=raw.get("academic_year"),
        credits=parse_int(raw.get("credits")),
        study_level=raw.get("study_level"),
        teaching_methods=raw.get("teaching_methods"),
        prerequisites=raw.get("prerequisites"),
        content_prerequisites=raw.get("content_prerequisites"),
        completion_conditions=raw.get("completion_conditions"),
        learning_outcomes=raw.get("learning_outcomes"),
        syllabus=raw.get("syllabus"),
        literature=parse_literature(raw.get("literature")),
        required_languages=parse_languages(raw.get("required_languages")),
        notes=raw.get("notes"),
        last_updated=raw.get("last_updated"),
    )

if __name__ == "__main__":
    # Example usage
    example_url = "https://sluzby.fmph.uniba.sk/infolist/en/2-ERAa-002_19.html"
    lg = get_source_language_of_infolist(example_url)
    print(lg)

    with open(r"C:\Users\tomin\OneDrive\Desktop\biznis\course-assistant\system\data\raw\infolists\2-INF-271_24.html", "r", encoding="utf-8") as f:
        html_content = f.read()
        course = parse_infolist_html(html_content, example_url)
        print(course.model_dump_json(indent=2))

    print("\nNow EN:")
    with open(r"C:\Users\tomin\OneDrive\Desktop\biznis\course-assistant\system\data\raw\infolists\2-IKVa-111_18.html", "r", encoding="utf-8") as f:
        html_content = f.read()
        course = parse_infolist_html(html_content, "https://sluzby.fmph.uniba.sk/infolist/en/2-IKVa-111_18.html")
        print(course.model_dump_json(indent=2))


    



