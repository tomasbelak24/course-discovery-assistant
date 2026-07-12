from argparse import ArgumentParser
from pathlib import Path
from typing import Any

from langchain_core.documents import Document

from course_assistant.indexing.chroma_index import (
    DEFAULT_CHROMA_DIR,
    DEFAULT_COLLECTION_NAME,
    get_chroma_vector_store,
)
from course_assistant.retrieval.results import SearchResult


DEFAULT_TOP_K = 5
DEFAULT_QUERY = "Chcem sa naucit programovat v Pythone"


def distance_to_score(distance: float) -> float:
    return 1.0 / (1.0 + distance)


def get_document_course_id(document: Document) -> str:
    course_id = document.metadata.get("course_id")
    if course_id is None:
        raise ValueError("Vector search document is missing required course_id metadata.")
    return str(course_id)


def metadata_value(metadata: dict[str, Any], key: str) -> Any:
    value = metadata.get(key)
    return value if value != "" else None


def document_to_search_result(
    document: Document,
    distance: float,
) -> SearchResult:
    return SearchResult(
        course_id=get_document_course_id(document),
        score=distance_to_score(distance),
        source="vector",
        document=document.page_content,
        metadata=document.metadata,
    )


def vector_search(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    persist_dir: str | Path = DEFAULT_CHROMA_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> list[SearchResult]:
    if not query.strip():
        return []

    vector_store = get_chroma_vector_store(
        persist_dir=persist_dir,
        collection_name=collection_name,
    )
    results = vector_store.similarity_search_with_score(query, k=top_k)

    return [
        document_to_search_result(document, float(distance))
        for document, distance in results
    ]


def build_argument_parser() -> ArgumentParser:
    parser = ArgumentParser(description="Try LangChain Chroma vector course search.")
    parser.add_argument(
        "--query",
        default=DEFAULT_QUERY,
        help="Natural-language search query.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help="Number of results to return.",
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
    return parser


def main() -> None:
    parser = build_argument_parser()
    args = parser.parse_args()

    results = vector_search(
        query=args.query,
        top_k=args.top_k,
        persist_dir=args.persist_dir,
        collection_name=args.collection_name,
    )

    print(f"Query: {args.query}")
    print(f"Chroma index: {args.persist_dir}")
    print(f"Collection: {args.collection_name}")
    print(f"Results: {len(results)}")
    print()

    for index, result in enumerate(results, start=1):
        title = metadata_value(result.metadata, "title") or "Untitled course"
        code = metadata_value(result.metadata, "code") or result.course_id
        faculty = metadata_value(result.metadata, "faculty") or "Unknown faculty"
        source_url = metadata_value(result.metadata, "source_url") or "No source URL"

        print(f"{index}. {code} | {title}")
        print(f"   score={result.score:.3f} source={result.source}")
        print(f"   faculty={faculty}")
        print(f"   url={source_url}")
        print()


if __name__ == "__main__":
    main()

