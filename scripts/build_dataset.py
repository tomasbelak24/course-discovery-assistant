from pathlib import Path

from course_assistant.ingestion.fetch import load_urls
from course_assistant.ingestion.scrape_courses import scrape_courses


SYSTEM_ROOT = Path(__file__).resolve().parents[1]


if __name__ == "__main__":
    scrape_courses(
        urls=load_urls(SYSTEM_ROOT / "data" / "input" / "courses_url.txt"),
        save_html_path=SYSTEM_ROOT / "data" / "raw" / "infolists",
        courses_jsonl_path=SYSTEM_ROOT / "data" / "processed" / "courses.jsonl",
    )
