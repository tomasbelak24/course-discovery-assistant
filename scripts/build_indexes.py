from pathlib import Path

from course_assistant.indexing.chroma_index import build_langchain_chroma_index
from course_assistant.ingestion.io import load_courses_jsonl


SYSTEM_ROOT = Path(__file__).resolve().parents[1]


if __name__ == "__main__":
    courses_path = SYSTEM_ROOT / "data" / "processed" / "courses.jsonl"
    persist_dir = SYSTEM_ROOT / "data" / "indexes" / "chroma"
    courses = load_courses_jsonl(courses_path)

    indexed_count = build_langchain_chroma_index(
        courses=courses,
        persist_dir=persist_dir,
        reset=True,
    )
    print(f"Indexed {indexed_count} courses into {persist_dir}.")
    print("BM25 is built in memory by the retriever and has no persisted index yet.")
