from argparse import ArgumentParser
from pathlib import Path
from typing import Iterable, Any

import chromadb
from chromadb.errors import NotFoundError
from langchain_chroma import Chroma
from langchain_core.documents import Document

from course_assistant.domain.documents import courses_to_documents
from course_assistant.indexing.langchain_embeddings import get_langchain_embeddings
from course_assistant.ingestion.io import load_courses_jsonl
from course_assistant.domain.models import Course


DEFAULT_CHROMA_DIR = Path("data/indexes/chroma")
DEFAULT_COLLECTION_NAME = "courses"
DEFAULT_BATCH_SIZE = 64
DEFAULT_COURSES_PATH = Path("data/processed/courses.jsonl")

MetadataValue = str | int | float | bool


def get_chroma_vector_store(
    persist_dir: str | Path = DEFAULT_CHROMA_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> Chroma:
    """Open a persistent LangChain Chroma vector store."""
    path = Path(persist_dir)
    path.mkdir(parents=True, exist_ok=True)

    return Chroma(
        collection_name=collection_name,
        embedding_function=get_langchain_embeddings(),
        persist_directory=str(path),
    )


def reset_chroma_collection(
    persist_dir: str | Path = DEFAULT_CHROMA_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> None:
    """Delete an existing Chroma collection without removing the index folder."""
    path = Path(persist_dir)
    path.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(path=str(path))
    try:
        client.delete_collection(name=collection_name)
    except (NotFoundError, ValueError):
        pass


def sanitize_metadata(metadata: dict[str, Any]) -> dict[str, MetadataValue]:
    """Keep only metadata values Chroma can store directly."""
    return {
        key: value
        for key, value in metadata.items()
        if isinstance(value, str | int | float | bool)
    }


def sanitize_document(document: Document) -> Document:
    return Document(
        page_content=document.page_content,
        metadata=sanitize_metadata(document.metadata),
    )


def add_courses_to_vector_store(
    vector_store: Chroma,
    courses: Iterable[Course],
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> int:
    """Convert courses to documents and add them to a LangChain Chroma store."""
    course_list = list(courses)
    if not course_list:
        return 0

    indexed_count = 0
    for start in range(0, len(course_list), batch_size):
        batch = course_list[start : start + batch_size]
        documents = [
            sanitize_document(document)
            for document in courses_to_documents(batch)
        ]

        vector_store.add_documents(
            documents=documents,
            ids=[course.course_id for course in batch],
        )
        indexed_count += len(batch)

    return indexed_count


def build_langchain_chroma_index(
    courses: Iterable[Course],
    persist_dir: str | Path = DEFAULT_CHROMA_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    reset: bool = False,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> int:
    """Build or update the persistent LangChain Chroma index."""
    if reset:
        reset_chroma_collection(
            persist_dir=persist_dir,
            collection_name=collection_name,
        )

    vector_store = get_chroma_vector_store(
        persist_dir=persist_dir,
        collection_name=collection_name,
    )
    return add_courses_to_vector_store(
        vector_store=vector_store,
        courses=courses,
        batch_size=batch_size,
    )


def build_argument_parser() -> ArgumentParser:
    parser = ArgumentParser(
        description="Build the LangChain Chroma course vector index.",
    )
    parser.add_argument(
        "--courses-path",
        type=Path,
        default=DEFAULT_COURSES_PATH,
        help="Path to processed courses JSONL.",
    )
    parser.add_argument(
        "--persist-dir",
        type=Path,
        default=DEFAULT_CHROMA_DIR,
        help="Directory where the Chroma index is stored.",
    )
    parser.add_argument(
        "--collection-name",
        default=DEFAULT_COLLECTION_NAME,
        help="Chroma collection name.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="Number of courses to index per batch.",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Delete and recreate the Chroma collection before indexing.",
    )
    return parser


def main() -> None:
    parser = build_argument_parser()
    args = parser.parse_args()

    courses = load_courses_jsonl(args.courses_path)
    indexed_count = build_langchain_chroma_index(
        courses=courses,
        persist_dir=args.persist_dir,
        collection_name=args.collection_name,
        reset=args.reset,
        batch_size=args.batch_size,
    )

    print(
        f"Indexed {indexed_count} courses from {args.courses_path} "
        f"into Chroma collection '{args.collection_name}' at {args.persist_dir}."
    )


if __name__ == "__main__":
    main()

