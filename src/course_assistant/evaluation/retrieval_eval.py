from __future__ import annotations

from argparse import ArgumentParser
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean

from course_assistant.config import DEFAULT_TOP_K
from course_assistant.domain.models import LlmProvider, RagAnswerStatus, SearchMode
from course_assistant.generation.answer import answer_course_query


DEFAULT_DATASET_PATH = Path("data/evaluation/retrieval_eval_dataset_30.jsonl")
DEFAULT_RESULTS_DIR = Path("data/evaluation/results")
DEFAULT_EVAL_TOP_K = 5
DEFAULT_LLM_PROVIDER = LlmProvider.OLLAMA


@dataclass(frozen=True)
class RetrievalEvalQuery:
    query_id: str
    query: str
    language: str
    relevant_course_ids: list[str]


@dataclass(frozen=True)
class EvalConfiguration:
    name: str
    search_mode: SearchMode
    rewrite_enabled: bool
    rerank_enabled: bool


@dataclass(frozen=True)
class QueryMetrics:
    hit_count_at_3: int
    hit_count_at_5: int
    precision_at_3: float
    precision_at_5: float
    recall_at_3: float
    recall_at_5: float
    reciprocal_rank: float
    hit_at_3: float
    hit_at_5: float


def default_configurations() -> list[EvalConfiguration]:
    return [
        EvalConfiguration(
            name="bm25_baseline",
            search_mode=SearchMode.BM25,
            rewrite_enabled=False,
            rerank_enabled=False,
        ),
        EvalConfiguration(
            name="bm25_rewrite",
            search_mode=SearchMode.BM25,
            rewrite_enabled=True,
            rerank_enabled=False,
        ),
        EvalConfiguration(
            name="vector_baseline",
            search_mode=SearchMode.VECTOR,
            rewrite_enabled=False,
            rerank_enabled=False,
        ),
        EvalConfiguration(
            name="vector_rewrite",
            search_mode=SearchMode.VECTOR,
            rewrite_enabled=True,
            rerank_enabled=False,
        ),
        EvalConfiguration(
            name="hybrid_baseline",
            search_mode=SearchMode.HYBRID,
            rewrite_enabled=False,
            rerank_enabled=False,
        ),
        EvalConfiguration(
            name="hybrid_rerank",
            search_mode=SearchMode.HYBRID,
            rewrite_enabled=False,
            rerank_enabled=True,
        ),
        EvalConfiguration(
            name="hybrid_rewrite",
            search_mode=SearchMode.HYBRID,
            rewrite_enabled=True,
            rerank_enabled=False,
        ),
        EvalConfiguration(
            name="hybrid_rewrite_rerank",
            search_mode=SearchMode.HYBRID,
            rewrite_enabled=True,
            rerank_enabled=True,
        ),
    ]


def load_eval_dataset(path: str | Path = DEFAULT_DATASET_PATH) -> list[RetrievalEvalQuery]:
    dataset_path = Path(path)
    queries: list[RetrievalEvalQuery] = []

    with dataset_path.open("r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            payload = json.loads(line)
            queries.append(
                RetrievalEvalQuery(
                    query_id=str(payload["query_id"]),
                    query=str(payload["query"]),
                    language=str(payload["language"]),
                    relevant_course_ids=[str(course_id) for course_id in payload["relevant_course_ids"]],
                )
            )

    return queries


def evaluate_query_metrics(
    relevant_course_ids: list[str],
    retrieved_course_ids: list[str],
) -> QueryMetrics:
    gold_ids = set(relevant_course_ids)
    retrieved_at_3 = retrieved_course_ids[:3]
    retrieved_at_5 = retrieved_course_ids[:5]

    hit_count_at_3 = sum(1 for course_id in retrieved_at_3 if course_id in gold_ids)
    hit_count_at_5 = sum(1 for course_id in retrieved_at_5 if course_id in gold_ids)
    gold_count = len(gold_ids)

    reciprocal_rank = 0.0
    for rank, course_id in enumerate(retrieved_course_ids, start=1):
        if course_id in gold_ids:
            reciprocal_rank = 1.0 / rank
            break

    return QueryMetrics(
        hit_count_at_3=hit_count_at_3,
        hit_count_at_5=hit_count_at_5,
        precision_at_3=hit_count_at_3 / 3 if retrieved_at_3 else 0.0,
        precision_at_5=hit_count_at_5 / 5 if retrieved_at_5 else 0.0,
        recall_at_3=hit_count_at_3 / gold_count if gold_count else 0.0,
        recall_at_5=hit_count_at_5 / gold_count if gold_count else 0.0,
        reciprocal_rank=reciprocal_rank,
        hit_at_3=1.0 if hit_count_at_3 > 0 else 0.0,
        hit_at_5=1.0 if hit_count_at_5 > 0 else 0.0,
    )


def run_configuration_for_query(
    query: RetrievalEvalQuery,
    configuration: EvalConfiguration,
    top_k: int,
    llm_provider: LlmProvider,
) -> dict[str, object]:
    answer = answer_course_query(
        query=query.query,
        top_k=top_k,
        search_mode=configuration.search_mode,
        llm_provider=llm_provider,
        rewrite_enabled=configuration.rewrite_enabled,
        rerank_enabled=configuration.rerank_enabled,
        answer_generation_enabled=False,
    )

    retrieved_course_ids = [source.course_id for source in answer.sources]
    metrics = evaluate_query_metrics(
        relevant_course_ids=query.relevant_course_ids,
        retrieved_course_ids=retrieved_course_ids,
    )

    return {
        "configuration": configuration.name,
        "query_id": query.query_id,
        "query": query.query,
        "language": query.language,
        "search_mode": configuration.search_mode.value,
        "rewrite_enabled": configuration.rewrite_enabled,
        "rerank_enabled": configuration.rerank_enabled,
        "status": answer.status.value,
        "model_used": answer.model_used,
        "gold_course_ids": query.relevant_course_ids,
        "retrieved_course_ids": retrieved_course_ids,
        **asdict(metrics),
    }


def summarize_results(details: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[str, list[dict[str, object]]] = {}
    for row in details:
        grouped.setdefault(str(row["configuration"]), []).append(row)

    summaries: list[dict[str, object]] = []
    for configuration_name, rows in grouped.items():
        summaries.append(
            {
                "configuration": configuration_name,
                "query_count": len(rows),
                "avg_precision_at_3": mean(float(row["precision_at_3"]) for row in rows),
                "avg_precision_at_5": mean(float(row["precision_at_5"]) for row in rows),
                "avg_recall_at_3": mean(float(row["recall_at_3"]) for row in rows),
                "avg_recall_at_5": mean(float(row["recall_at_5"]) for row in rows),
                "mrr": mean(float(row["reciprocal_rank"]) for row in rows),
                "hit_rate_at_3": mean(float(row["hit_at_3"]) for row in rows),
                "hit_rate_at_5": mean(float(row["hit_at_5"]) for row in rows),
                "results_only_rate": mean(
                    1.0 if row["status"] == RagAnswerStatus.RESULTS_ONLY.value else 0.0
                    for row in rows
                ),
                "low_confidence_rate": mean(
                    1.0 if row["status"] == RagAnswerStatus.LOW_CONFIDENCE.value else 0.0
                    for row in rows
                ),
                "no_results_rate": mean(
                    1.0 if row["status"] == RagAnswerStatus.NO_RESULTS.value else 0.0
                    for row in rows
                ),
            }
        )

    return sorted(summaries, key=lambda row: str(row["configuration"]))


def write_details_jsonl(path: str | Path, details: list[dict[str, object]]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        for row in details:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_summary_csv(path: str | Path, summary_rows: list[dict[str, object]]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "configuration",
        "query_count",
        "avg_precision_at_3",
        "avg_precision_at_5",
        "avg_recall_at_3",
        "avg_recall_at_5",
        "mrr",
        "hit_rate_at_3",
        "hit_rate_at_5",
        "results_only_rate",
        "low_confidence_rate",
        "no_results_rate",
    ]
    with output_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)


def build_argument_parser() -> ArgumentParser:
    parser = ArgumentParser(description="Run retrieval evaluation on the curated 30-query dataset.")
    parser.add_argument(
        "--dataset-path",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Path to the retrieval evaluation dataset JSONL.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help="Directory where detailed and summary eval outputs will be written.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=max(DEFAULT_TOP_K, DEFAULT_EVAL_TOP_K),
        help="Maximum number of retrieved courses to evaluate per query.",
    )
    parser.add_argument(
        "--llm-provider",
        choices=[provider.value for provider in LlmProvider],
        default=DEFAULT_LLM_PROVIDER.value,
        help="LLM provider used for rewrite and rerank configurations.",
    )
    return parser


def main() -> None:
    parser = build_argument_parser()
    args = parser.parse_args()

    dataset = load_eval_dataset(args.dataset_path)
    llm_provider = LlmProvider(args.llm_provider)
    configurations = default_configurations()

    details: list[dict[str, object]] = []
    for configuration in configurations:
        print(f"Running configuration: {configuration}")
        for query in dataset:
            details.append(
                run_configuration_for_query(
                    query=query,
                    configuration=configuration,
                    top_k=args.top_k,
                    llm_provider=llm_provider,
                )
            )

    summary_rows = summarize_results(details)
    details_path = args.results_dir / "retrieval_eval_details.jsonl"
    summary_path = args.results_dir / "retrieval_eval_summary.csv"

    write_details_jsonl(details_path, details)
    write_summary_csv(summary_path, summary_rows)

    print(f"Dataset queries: {len(dataset)}")
    print(f"Configurations: {len(configurations)}")
    print(f"Details written to: {details_path}")
    print(f"Summary written to: {summary_path}")
    print()

    for row in summary_rows:
        print(
            f"{row['configuration']}: "
            f"Recall@5={float(row['avg_recall_at_5']):.3f}, "
            f"Precision@5={float(row['avg_precision_at_5']):.3f}, "
            f"MRR={float(row['mrr']):.3f}, "
            f"HitRate@5={float(row['hit_rate_at_5']):.3f}"
        )


if __name__ == "__main__":
    main()
