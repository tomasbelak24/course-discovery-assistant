from functools import lru_cache
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from course_assistant.config import DEFAULT_TOP_K
from course_assistant.domain.models import (
    Course,
    LlmProvider,
    RagAnswer,
    RagAnswerStatus,
    RagSource,
    RelevanceLabel,
    SearchMode,
)
from course_assistant.generation.llm_router import (
    LlmRouterError,
    invoke_prompt_with_fallback,
)
from course_assistant.generation.prompts import (
    build_bm25_query_rewrite_prompt,
    build_rag_prompt,
    build_rerank_prompt,
    build_vector_query_rewrite_prompt,
)
from course_assistant.ingestion.io import load_courses_jsonl
from course_assistant.retrieval.bm25_search import DEFAULT_COURSES_PATH, bm25_search
from course_assistant.retrieval.keyword_search import tokenize
from course_assistant.retrieval.results import SearchResult
from course_assistant.retrieval.vector_search import vector_search


DEFAULT_RETRIEVAL_CANDIDATES = 10
DEFAULT_MAX_CONTEXT_CHARS_PER_COURSE = 1200
DEFAULT_MAX_RERANK_CONTEXT_CHARS = 280
DEFAULT_BM25_K = 20
DEFAULT_VECTOR_K = 20
DEFAULT_BM25_WEIGHT = 0.5
DEFAULT_VECTOR_WEIGHT = 0.5
MIN_RELEVANCE_SCORE = 0.445
MIN_RANK_RELEVANCE_SCORE = 0.0
DEFAULT_HYBRID_WEIGHTS = (DEFAULT_BM25_WEIGHT, DEFAULT_VECTOR_WEIGHT)
VECTOR_RELATIVE_SCORE_CUTOFF = 0.72
VECTOR_GAP_CUTOFF = 0.12
NON_VECTOR_RELATIVE_SCORE_CUTOFF = 0.2
NON_VECTOR_OVERLAP_RATIO_CUTOFF = 0.34
NON_VECTOR_MIN_OVERLAP_TOKENS = 1
RERANK_KEEP_LABELS = {RelevanceLabel.HIGH, RelevanceLabel.MEDIUM}
RRF_K = 60
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RewrittenQueries:
    bm25_query: str
    vector_query: str


@lru_cache(maxsize=1)
def get_rag_courses(courses_path: str = str(DEFAULT_COURSES_PATH)) -> list[Course]:
    return load_courses_jsonl(Path(courses_path))


def metadata_value(metadata: dict[str, Any], key: str) -> Any:
    value = metadata.get(key)
    return value if value != "" else None


def metadata_str(metadata: dict[str, Any], key: str) -> str | None:
    value = metadata_value(metadata, key)
    return str(value) if value is not None else None


def metadata_int(metadata: dict[str, Any], key: str) -> int | None:
    value = metadata_value(metadata, key)
    if value is None:
        return None

    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def search_result_to_source(result: SearchResult) -> RagSource:
    relevance_label = result.metadata.get("relevance_label")
    metadata = result.metadata
    return RagSource(
        course_id=result.course_id,
        code=metadata_str(metadata, "code"),
        title=metadata_str(metadata, "title"),
        faculty=metadata_str(metadata, "faculty"),
        credits=metadata_int(metadata, "credits"),
        study_level=metadata_str(metadata, "study_level"),
        source_url=metadata_str(metadata, "source_url"),
        score=result.score,
        relevance_label=RelevanceLabel(relevance_label) if relevance_label else None,
    )


def truncate_text(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + "..."


def build_course_context(
    results: list[SearchResult],
    max_chars_per_course: int = DEFAULT_MAX_CONTEXT_CHARS_PER_COURSE,
) -> str:
    context_blocks: list[str] = []

    for index, result in enumerate(results, start=1):
        source = search_result_to_source(result)
        document = truncate_text(result.document or "", max_chars_per_course)
        fields = [
            f"[{index}]",
            f"ID: {source.course_id}",
            f"Nazov: {source.title or 'Neuvedene'}",
            f"Kod: {source.code or 'Neuvedene'}",
            f"Fakulta: {source.faculty or 'Neuvedene'}",
            f"Kredity: {source.credits if source.credits is not None else 'Neuvedene'}",
            f"Stupen studia: {source.study_level or 'Neuvedene'}",
            f"URL: {source.source_url or 'Neuvedene'}",
            f"Skore podobnosti: {source.score:.3f}",
            "Relevantny text predmetu:",
            document,
        ]
        context_blocks.append("\n".join(fields))

    return "\n\n".join(context_blocks)


def build_rerank_context(
    results: list[SearchResult],
    max_chars_per_course: int = DEFAULT_MAX_RERANK_CONTEXT_CHARS,
) -> str:
    rows: list[str] = []
    for result in results:
        rows.extend(
            [
                f"course_id: {result.course_id}",
                f"code: {metadata_str(result.metadata, 'code') or 'Neuvedene'}",
                f"title: {metadata_str(result.metadata, 'title') or 'Neuvedene'}",
                f"faculty: {metadata_str(result.metadata, 'faculty') or 'Neuvedene'}",
                f"score: {result.score:.3f}",
                "text:",
                truncate_text(result.document or "", max_chars_per_course),
                "",
            ]
        )
    return "\n".join(rows).strip()


def no_results_answer(query: str) -> RagAnswer:
    return RagAnswer(
        query=query,
        answer=(
            "Nenasiel som dostatok relevantnych predmetov v indexe. "
            "Skus otazku preformulovat alebo pouzit konkretnejsie klucove slova."
        ),
        sources=[],
        model_used=None,
        status=RagAnswerStatus.NO_RESULTS,
    )


def low_confidence_answer(query: str) -> RagAnswer:
    return RagAnswer(
        query=query,
        answer=(
            "Nenasiel som dostatocne relevantne predmety pre tuto otazku. "
            "Skus opisat, co sa chces naucit, napriklad oblast, zrucnost alebo temu."
        ),
        sources=[],
        model_used=None,
        status=RagAnswerStatus.LOW_CONFIDENCE,
    )


def llm_error_answer(query: str, results: list[SearchResult]) -> RagAnswer:
    return RagAnswer(
        query=query,
        answer=(
            "Nasiel som relevantne predmety, ale nepodarilo sa vygenerovat slovnu odpoved. "
            "Zobrazujem zoradene predmety, aby vyhladavanie fungovalo aj bez LLM."
        ),
        sources=[search_result_to_source(result) for result in results],
        model_used=None,
        status=RagAnswerStatus.LLM_ERROR,
    )


def results_only_answer(query: str, results: list[SearchResult]) -> RagAnswer:
    return RagAnswer(
        query=query,
        answer=(
            "Slovna odpoved je vypnuta. Zobrazujem iba zoradene predmety z retrieval pipeline."
        ),
        sources=[search_result_to_source(result) for result in results],
        model_used=None,
        status=RagAnswerStatus.RESULTS_ONLY,
    )


def should_show_sources(answer: RagAnswer) -> bool:
    return answer.status in {
        RagAnswerStatus.ANSWERED,
        RagAnswerStatus.LLM_ERROR,
        RagAnswerStatus.RESULTS_ONLY,
    }


def min_relevance_score_for_mode(search_mode: SearchMode) -> float:
    if search_mode == SearchMode.VECTOR:
        return MIN_RELEVANCE_SCORE
    return MIN_RANK_RELEVANCE_SCORE


def has_relevant_results(
    results: list[SearchResult],
    min_score: float = MIN_RELEVANCE_SCORE,
) -> bool:
    return bool(results) and results[0].score >= min_score


def result_query_overlap(query_tokens: set[str], result: SearchResult) -> tuple[int, float]:
    if not query_tokens:
        return 0, 0.0

    searchable_parts = [
        str(result.metadata.get("title") or ""),
        str(result.metadata.get("code") or ""),
        result.document or "",
    ]
    result_tokens = set(tokenize(" ".join(searchable_parts)))
    if not result_tokens:
        return 0, 0.0

    overlap_count = len(query_tokens & result_tokens)
    return overlap_count, overlap_count / len(query_tokens)


def is_relevant_followup_result(
    query_tokens: set[str],
    result: SearchResult,
    top_score: float,
    previous_score: float,
    search_mode: SearchMode,
) -> bool:
    if search_mode == SearchMode.VECTOR:
        if result.score < max(MIN_RELEVANCE_SCORE, top_score * VECTOR_RELATIVE_SCORE_CUTOFF):
            return False
        if previous_score - result.score > VECTOR_GAP_CUTOFF:
            return False
        return True

    overlap_count, overlap_ratio = result_query_overlap(query_tokens, result)
    score_ok = result.score >= top_score * NON_VECTOR_RELATIVE_SCORE_CUTOFF
    overlap_ok = (
        overlap_ratio >= NON_VECTOR_OVERLAP_RATIO_CUTOFF
        or overlap_count >= NON_VECTOR_MIN_OVERLAP_TOKENS
        or bool(result.matched_terms)
    )
    return score_ok and overlap_ok


def select_relevant_results(
    query: str,
    results: list[SearchResult],
    top_k: int,
    search_mode: SearchMode,
) -> list[SearchResult]:
    if not results:
        return []

    query_tokens = set(tokenize(query))
    selected: list[SearchResult] = [results[0]]
    top_score = results[0].score
    previous_score = results[0].score

    for result in results[1:]:
        if len(selected) >= top_k:
            break

        if not is_relevant_followup_result(
            query_tokens=query_tokens,
            result=result,
            top_score=top_score,
            previous_score=previous_score,
            search_mode=search_mode,
        ):
            break

        selected.append(result)
        previous_score = result.score

    return selected[:top_k]


def merge_search_results(primary: SearchResult, secondary: SearchResult) -> SearchResult:
    merged_metadata = dict(primary.metadata)
    for key, value in secondary.metadata.items():
        merged_metadata.setdefault(key, value)

    merged_document = primary.document or secondary.document
    merged_matched_terms = list(dict.fromkeys(primary.matched_terms + secondary.matched_terms))

    return primary.model_copy(
        update={
            "metadata": merged_metadata,
            "document": merged_document,
            "matched_terms": merged_matched_terms,
        }
    )


def reciprocal_rank_fusion(
    bm25_results: list[SearchResult],
    vector_results: list[SearchResult],
    top_k: int,
    weights: tuple[float, float] = DEFAULT_HYBRID_WEIGHTS,
    rrf_k: int = RRF_K,
) -> list[SearchResult]:
    fused_scores: dict[str, float] = {}
    fused_results: dict[str, SearchResult] = {}

    for weight, result_list in zip(weights, [bm25_results, vector_results], strict=True):
        for rank, result in enumerate(result_list, start=1):
            fused_scores[result.course_id] = fused_scores.get(result.course_id, 0.0) + (
                weight / (rrf_k + rank)
            )
            if result.course_id in fused_results:
                fused_results[result.course_id] = merge_search_results(
                    fused_results[result.course_id],
                    result,
                )
            else:
                fused_results[result.course_id] = result

    ranked_course_ids = sorted(
        fused_scores,
        key=lambda course_id: fused_scores[course_id],
        reverse=True,
    )

    return [
        fused_results[course_id].model_copy(
            update={
                "score": fused_scores[course_id],
                "source": "hybrid",
            }
        )
        for course_id in ranked_course_ids[:top_k]
    ]


def hybrid_search_with_rrf(
    bm25_query: str,
    vector_query: str,
    courses: list[Course],
    top_k: int,
    bm25_k: int = DEFAULT_BM25_K,
    vector_k: int = DEFAULT_VECTOR_K,
    weights: tuple[float, float] = DEFAULT_HYBRID_WEIGHTS,
) -> list[SearchResult]:
    bm25_results = bm25_search(
        query=bm25_query,
        courses=courses,
        top_k=bm25_k,
    )
    vector_results = vector_search(
        query=vector_query,
        top_k=vector_k,
    )
    return reciprocal_rank_fusion(
        bm25_results=bm25_results,
        vector_results=vector_results,
        top_k=top_k,
        weights=weights,
    )


def retrieve_courses(
    bm25_query: str,
    vector_query: str,
    top_k: int,
    search_mode: SearchMode,
) -> list[SearchResult]:
    if search_mode == SearchMode.VECTOR:
        return vector_search(vector_query, top_k=top_k)

    courses = get_rag_courses()
    if search_mode == SearchMode.BM25:
        return bm25_search(query=bm25_query, courses=courses, top_k=top_k)

    if search_mode == SearchMode.HYBRID:
        return hybrid_search_with_rrf(
            bm25_query=bm25_query,
            vector_query=vector_query,
            courses=courses,
            top_k=top_k,
            bm25_k=max(top_k, DEFAULT_BM25_K),
            vector_k=max(top_k, DEFAULT_VECTOR_K),
            weights=DEFAULT_HYBRID_WEIGHTS,
        )

    raise ValueError(f"Unsupported search mode: {search_mode}")


def rewrite_query_with_prompt(
    query: str,
    prompt,
    llm_provider: LlmProvider | str | None = None,
) -> str:
    rewrite_result = invoke_prompt_with_fallback(
        prompt,
        {"query": query},
        preferred_provider=llm_provider,
    )
    rewritten_query = rewrite_result.content.strip().strip('"')
    return rewritten_query or query


def rewrite_query_for_bm25(
    query: str,
    llm_provider: LlmProvider | str | None = None,
) -> str:
    return rewrite_query_with_prompt(
        query=query,
        prompt=build_bm25_query_rewrite_prompt(),
        llm_provider=llm_provider,
    )


def rewrite_query_for_vector(
    query: str,
    llm_provider: LlmProvider | str | None = None,
) -> str:
    return rewrite_query_with_prompt(
        query=query,
        prompt=build_vector_query_rewrite_prompt(),
        llm_provider=llm_provider,
    )


def resolve_rewritten_queries(
    query: str,
    search_mode: SearchMode,
    rewrite_enabled: bool,
    llm_provider: LlmProvider | str | None = None,
) -> RewrittenQueries:
    if not rewrite_enabled:
        return RewrittenQueries(bm25_query=query, vector_query=query)

    bm25_query = query
    vector_query = query

    if search_mode in {SearchMode.BM25, SearchMode.HYBRID}:
        try:
            bm25_query = rewrite_query_for_bm25(query, llm_provider=llm_provider)
        except Exception:
            bm25_query = query

    if search_mode in {SearchMode.VECTOR, SearchMode.HYBRID}:
        try:
            vector_query = rewrite_query_for_vector(query, llm_provider=llm_provider)
        except Exception:
            vector_query = query

    return RewrittenQueries(
        bm25_query=bm25_query,
        vector_query=vector_query,
    )


def rerank_json_payload(raw_output: str) -> list[dict[str, Any]]:
    logger.debug("Parsing reranker JSON output.")
    try:
        parsed = json.loads(raw_output)
    except json.JSONDecodeError:
        object_start = raw_output.find("{")
        object_end = raw_output.rfind("}")
        if object_start != -1 and object_end != -1 and object_start < object_end:
            try:
                parsed = json.loads(raw_output[object_start : object_end + 1])
            except json.JSONDecodeError:
                array_start = raw_output.find("[")
                array_end = raw_output.rfind("]")
                if array_start == -1 or array_end == -1 or array_start >= array_end:
                    logger.warning("Reranker output did not contain valid JSON.")
                    raise ValueError("Reranker did not return valid JSON.")
                parsed = json.loads(raw_output[array_start : array_end + 1])
        else:
            array_start = raw_output.find("[")
            array_end = raw_output.rfind("]")
            if array_start == -1 or array_end == -1 or array_start >= array_end:
                logger.warning("Reranker output did not contain valid JSON.")
                raise ValueError("Reranker did not return valid JSON.")
            parsed = json.loads(raw_output[array_start : array_end + 1])

    if isinstance(parsed, dict):
        parsed = parsed.get("results")

    if not isinstance(parsed, list):
        logger.warning("Reranker output was not a JSON array or results object.")
        raise ValueError("Reranker output must be a JSON array or an object with a results array.")

    normalized: list[dict[str, Any]] = []
    for item in parsed:
        if isinstance(item, dict):
            normalized.append(item)

    logger.debug("Parsed %d reranker result items.", len(normalized))
    return normalized


def parse_rerank_labels(raw_output: str) -> list[tuple[str, RelevanceLabel]]:
    parsed_items = rerank_json_payload(raw_output)
    labeled_results: list[tuple[str, RelevanceLabel]] = []

    for item in parsed_items:
        course_id = str(item.get("course_id") or "").strip()
        raw_label = str(item.get("relevance") or "").strip().lower()
        if not course_id or not raw_label:
            continue

        try:
            label = RelevanceLabel(raw_label)
        except ValueError:
            continue

        labeled_results.append((course_id, label))

    if not labeled_results:
        raise ValueError("Reranker returned no valid labeled items.")

    return labeled_results


def attach_relevance_label(result: SearchResult, label: RelevanceLabel) -> SearchResult:
    updated_metadata = dict(result.metadata)
    updated_metadata["relevance_label"] = label.value
    return result.model_copy(update={"metadata": updated_metadata})


def filter_reranked_results(
    results: list[SearchResult],
    labeled_course_ids: list[tuple[str, RelevanceLabel]],
    top_k: int,
) -> list[SearchResult]:
    result_by_id = {result.course_id: result for result in results}
    kept_results: list[SearchResult] = []

    for course_id, label in labeled_course_ids:
        if label not in RERANK_KEEP_LABELS:
            continue

        result = result_by_id.get(course_id)
        if result is None:
            continue

        kept_results.append(attach_relevance_label(result, label))
        if len(kept_results) >= top_k:
            break

    return kept_results


def rerank_results(
    query: str,
    results: list[SearchResult],
    llm_provider: LlmProvider | str | None = None,
) -> tuple[list[SearchResult], list[tuple[str, RelevanceLabel]], str]:

    logger.info("Running LLM reranker for %d candidates.", len(results))
    rerank_result = invoke_prompt_with_fallback(
        build_rerank_prompt(),
        {
            "query": query,
            "candidates": build_rerank_context(results),
        },
        preferred_provider=llm_provider,
    )
    logger.debug("Raw reranker output: %s", rerank_result.content)
    labeled_course_ids = parse_rerank_labels(rerank_result.content)
    result_by_id = {result.course_id: result for result in results}
    reranked: list[SearchResult] = []
    seen: set[str] = set()

    for course_id, label in labeled_course_ids:
        result = result_by_id.get(course_id)
        if result is None or course_id in seen:
            continue
        reranked.append(attach_relevance_label(result, label))
        seen.add(course_id)

    reranked.extend(result for result in results if result.course_id not in seen)
    return reranked, labeled_course_ids, rerank_result.model_name


def inspect_reranker_once(
    query: str,
    results: list[SearchResult],
    llm_provider: LlmProvider | str | None = None,
) -> dict[str, Any]:
    logger.info("Inspecting reranker output for %d candidates.", len(results))
    prompt = build_rerank_prompt()
    context = build_rerank_context(results)
    rerank_result = invoke_prompt_with_fallback(
        prompt,
        {
            "query": query,
            "candidates": context,
        },
        preferred_provider=llm_provider,
    )
    parsed_payload = rerank_json_payload(rerank_result.content)
    parsed_labels = parse_rerank_labels(rerank_result.content)
    return {
        "model_name": rerank_result.model_name,
        "raw_output": rerank_result.content,
        "context": context,
        "payload": parsed_payload,
        "labels": parsed_labels,
    }


def answer_course_query(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    search_mode: SearchMode | str = SearchMode.HYBRID,
    llm_provider: LlmProvider | str | None = None,
    rewrite_enabled: bool = False,
    rerank_enabled: bool = False,
    answer_generation_enabled: bool = True,
) -> RagAnswer:
    if not query.strip():
        return RagAnswer(
            query=query,
            answer="Zadaj prosim otazku alebo opis toho, co sa chces naucit.",
            sources=[],
            model_used=None,
            status=RagAnswerStatus.NO_QUERY,
        )

    resolved_search_mode = SearchMode(search_mode)
    rewritten_queries = resolve_rewritten_queries(
        query=query,
        search_mode=resolved_search_mode,
        rewrite_enabled=rewrite_enabled,
        llm_provider=llm_provider,
    )
    candidate_count = max(top_k, DEFAULT_RETRIEVAL_CANDIDATES)
    results = retrieve_courses(
        bm25_query=rewritten_queries.bm25_query,
        vector_query=rewritten_queries.vector_query,
        top_k=candidate_count,
        search_mode=resolved_search_mode,
    )
    if not results:
        return no_results_answer(query)

    if rerank_enabled:
        try:
            results, labeled_results, _ = rerank_results(query, results, llm_provider=llm_provider)
            final_results = filter_reranked_results(
                results=results,
                labeled_course_ids=labeled_results,
                top_k=top_k,
            )
        except Exception as error:
            logger.warning("LLM reranking failed; falling back to retriever ranking: %s", error)
            final_results = select_relevant_results(
                query=query,
                results=results,
                top_k=top_k,
                search_mode=resolved_search_mode,
            )
    else:
        final_results = select_relevant_results(
            query=query,
            results=results,
            top_k=top_k,
            search_mode=resolved_search_mode,
        )
    if not has_relevant_results(
        final_results,
        min_score=min_relevance_score_for_mode(resolved_search_mode),
    ):
        return low_confidence_answer(query)

    if not answer_generation_enabled:
        return results_only_answer(query, final_results)

    context = build_course_context(final_results)
    try:
        generation_result = invoke_prompt_with_fallback(
            build_rag_prompt(),
            {
                "query": query,
                "context": context,
            },
            preferred_provider=llm_provider,
        )
    except (LlmRouterError, Exception):
        return llm_error_answer(query, final_results)

    return RagAnswer(
        query=query,
        answer=generation_result.content,
        sources=[search_result_to_source(result) for result in final_results],
        model_used=generation_result.model_name,
        status=RagAnswerStatus.ANSWERED,
    )
