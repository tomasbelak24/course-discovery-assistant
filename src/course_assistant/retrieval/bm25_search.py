from argparse import ArgumentParser
from pathlib import Path

from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever

from course_assistant.domain.documents import courses_to_documents
from course_assistant.ingestion.io import load_courses_jsonl
from course_assistant.domain.models import Course
from course_assistant.retrieval.keyword_search import tokenize
from course_assistant.retrieval.results import SearchResult


DEFAULT_TOP_K = 5
DEFAULT_COURSES_PATH = Path("data/processed/courses.jsonl")
DEFAULT_QUERY = "Chcem sa naucit programovat v Pythone"


def create_bm25_retriever(
    courses: list[Course],
    top_k: int = DEFAULT_TOP_K,
) -> BM25Retriever:
    """Create an in-memory BM25 retriever from course records."""
    documents = courses_to_documents(courses)
    retriever = BM25Retriever.from_documents(
        documents,
        preprocess_func=tokenize,
    )
    retriever.k = top_k
    return retriever


def get_document_course_id(document: Document) -> str:
    course_id = document.metadata.get("course_id")
    if course_id is None:
        raise ValueError("BM25 document is missing required course_id metadata.")
    return str(course_id)


def matched_query_terms(query: str, document: Document) -> list[str]:
    query_tokens = tokenize(query)
    document_tokens = set(tokenize(document.page_content))
    return [token for token in query_tokens if token in document_tokens]


def document_to_search_result(
    query: str,
    document: Document,
    rank: int,
) -> SearchResult:
    return SearchResult(
        course_id=get_document_course_id(document),
        score=1.0 / rank,
        source="bm25",
        document=document.page_content,
        metadata=document.metadata,
        matched_terms=matched_query_terms(query, document),
    )


def bm25_search(
    query: str,
    courses: list[Course],
    top_k: int = DEFAULT_TOP_K,
) -> list[SearchResult]:
    if not query.strip():
        return []

    retriever = create_bm25_retriever(courses, top_k=top_k)
    documents = retriever.invoke(query)

    results: list[SearchResult] = []
    for rank, document in enumerate(documents, start=1):
        result = document_to_search_result(query, document, rank)
        if result.matched_terms:
            results.append(result)

    return results[:top_k]


def bm25_search_from_jsonl(
    query: str,
    path: str | Path = DEFAULT_COURSES_PATH,
    top_k: int = DEFAULT_TOP_K,
) -> list[SearchResult]:
    courses = load_courses_jsonl(path)
    return bm25_search(query=query, courses=courses, top_k=top_k)


def build_argument_parser() -> ArgumentParser:
    parser = ArgumentParser(description="Try BM25 course search from the command line.")
    parser.add_argument(
        "--query",
        default=DEFAULT_QUERY,
        help="Natural-language search query.",
    )
    parser.add_argument(
        "--courses-path",
        type=Path,
        default=DEFAULT_COURSES_PATH,
        help="Path to processed courses JSONL.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help="Number of results to return.",
    )
    return parser


def main() -> None:
    parser = build_argument_parser()
    args = parser.parse_args()

    results = bm25_search_from_jsonl(
        query=args.query,
        path=args.courses_path,
        top_k=args.top_k,
    )

    print(f"Query: {args.query}")
    print(f"Courses: {args.courses_path}")
    print(f"Results: {len(results)}")
    print()

    for index, result in enumerate(results, start=1):
        title = result.metadata.get("title") or "Untitled course"
        code = result.metadata.get("code") or result.course_id
        faculty = result.metadata.get("faculty") or "Unknown faculty"
        source_url = result.metadata.get("source_url") or "No source URL"

        print(f"{index}. {code} | {title}")
        print(f"   score={result.score:.3f} source={result.source}")
        print(f"   faculty={faculty}")
        print(f"   matched_terms={', '.join(result.matched_terms)}")
        print(f"   url={source_url}")
        print()


if __name__ == "__main__":
    main()

