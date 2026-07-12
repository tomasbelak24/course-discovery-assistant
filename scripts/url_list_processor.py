### potrebujem si otvorit subor s urls pre predmetove listy
### a chcem si z neho spravit json kde bude kod predmetu a url na predmetovy list
### budem to potrebovat neskor lebo v html vlastne nie je priamo url

import json
from pathlib import Path
from course_assistant.ingestion.fetch import load_urls


SYSTEM_ROOT = Path(__file__).resolve().parents[1]


def create_json_from_urls() -> None:
    fetch_urls_path = SYSTEM_ROOT / "data" / "input" / "courses_url.txt"
    output_json_path = SYSTEM_ROOT / "data" / "input" / "courses_url.json"

    urls = load_urls(fetch_urls_path)
    url_dict = {}
    for url in urls:
        course_code = (url.split("/")[-1]).split(".")[0]
        url_dict[course_code] = url

    with output_json_path.open("w", encoding="utf-8") as json_file:
        json.dump(url_dict, json_file, ensure_ascii=False, indent=4)


if __name__ == "__main__":
    create_json_from_urls()

