from pathlib import Path
import time
from course_assistant.ingestion.fetch import load_urls, fetch_course_page
from course_assistant.ingestion.parse_infolist import parse_infolist_html
from course_assistant.domain.models import Course


def scrape_courses(urls: list[str], save_html_path: str | Path, courses_jsonl_path: str | Path) -> None:
    courses = []
    for url in urls:
        time.sleep(0.5)

        try:
            html_page = fetch_course_page(url, save_html_path)
        except Exception as e:
            print(f"Error fetching {url}: {e}")
            continue
        
        try:
            course = parse_infolist_html(html_page, url)
            assert isinstance(course, Course), f"Expected course to be a Course instance, got {type(course)}"
            course.scraped_at = str(time.time())

        except Exception as e:
            print(f"Error parsing course from {url}: {e}")
            continue

        courses.append(course)
        
    courses_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(courses_jsonl_path, "w", encoding="utf-8") as f:
        for course in courses:
            f.write(course.model_dump_json() + "\n")


if __name__ == "__main__":
    FETCH_URLS_PATH = Path("system\\data\\input\\courses_url.txt")
    SAVE_HTML_PATH = Path("system\\data\\raw\\infolists\\")
    COURSES_JSONL_PATH = Path("system\\data\\processed\\courses.jsonl")

    scrape_courses(
        urls=load_urls(FETCH_URLS_PATH),
        save_html_path=SAVE_HTML_PATH,
        courses_jsonl_path=COURSES_JSONL_PATH
    )

    print("DONE")
