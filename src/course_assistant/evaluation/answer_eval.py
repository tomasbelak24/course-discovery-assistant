from __future__ import annotations

from argparse import ArgumentParser
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

from course_assistant.domain.models import LlmProvider, SearchMode
from course_assistant.generation.answer import answer_course_query


DEFAULT_DATASET_PATH = Path("data/evaluation/answer_eval_dataset_10.jsonl")
DEFAULT_RESULTS_DIR = Path("data/evaluation/results")
DEFAULT_TOP_K = 5
DEFAULT_LLM_PROVIDER = LlmProvider.OLLAMA
DEFAULT_CONFIG_NAME = "hybrid_rewrite_rerank"
IDS_SEPARATOR = " | "


@dataclass(frozen=True)
class AnswerEvalQuery:
    query_id: str
    query: str
    language: str
    gold_course_ids: list[str]


def load_answer_eval_dataset(path: str | Path = DEFAULT_DATASET_PATH) -> list[AnswerEvalQuery]:
    dataset_path = Path(path)
    rows: list[AnswerEvalQuery] = []

    with dataset_path.open("r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            payload = json.loads(line)
            rows.append(
                AnswerEvalQuery(
                    query_id=str(payload["query_id"]),
                    query=str(payload["query"]),
                    language=str(payload["language"]),
                    gold_course_ids=[str(course_id) for course_id in payload["gold_course_ids"]],
                )
            )

    return rows


def write_rubric(path: str | Path) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        """# Answer Evaluation Rubric

Pouzi skalu `0`, `1`, `2` pre kazde kriterium.

## Groundedness
- `0`: Odpoved si vymysla predmety alebo tvrdenia mimo zdrojov.
- `1`: Odpoved je vacsinou grounded, ale ma mensie nepodlozene tvrdenia.
- `2`: Odpoved je plne grounded v retrieved zdrojoch.

## Correctness
- `0`: Odpoved obsahuje jasne fakticke chyby.
- `1`: Odpoved ma mensie nepresnosti.
- `2`: Odpoved je vecne spravna vzhladom na zdroje.

## Coverage
- `0`: Odpoved vynechava hlavne relevantne predmety alebo temy.
- `1`: Odpoved pokryva len cast dolezitych predmetov alebo tem.
- `2`: Odpoved pokryva vacsinu klucovych predmetov a tem.

## Clarity
- `0`: Odpoved je neprehladna alebo tazko pouzitelna.
- `1`: Odpoved je zrozumitelna, ale stylisticky slabsia.
- `2`: Odpoved je jasna, prehladna a uzitocna.

## Notes
Sem zapis konkretne problemy, halucinacie alebo silne stranky odpovede.
""",
        encoding="utf-8",
    )


def generate_review_rows(
    dataset: list[AnswerEvalQuery],
    top_k: int,
    llm_provider: LlmProvider,
) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []

    for item in dataset:
        answer = answer_course_query(
            query=item.query,
            top_k=top_k,
            search_mode=SearchMode.HYBRID,
            llm_provider=llm_provider,
            rewrite_enabled=True,
            rerank_enabled=True,
            answer_generation_enabled=True,
        )
        retrieved_course_ids = [source.course_id for source in answer.sources]

        rows.append(
            {
                "query_id": item.query_id,
                "query": item.query,
                "language": item.language,
                "configuration": DEFAULT_CONFIG_NAME,
                "model": answer.model_used or "",
                "status": answer.status.value,
                "gold_course_ids": IDS_SEPARATOR.join(item.gold_course_ids),
                "retrieved_course_ids": IDS_SEPARATOR.join(retrieved_course_ids),
                "answer": answer.answer,
                "groundedness": "",
                "correctness": "",
                "coverage": "",
                "clarity": "",
                "notes": "",
            }
        )

    return rows


def write_review_csv(path: str | Path, rows: list[dict[str, str]]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "query_id",
        "query",
        "language",
        "configuration",
        "model",
        "status",
        "gold_course_ids",
        "retrieved_course_ids",
        "answer",
        "groundedness",
        "correctness",
        "coverage",
        "clarity",
        "notes",
    ]
    with output_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def summarize_review_csv(path: str | Path) -> dict[str, float]:
    input_path = Path(path)
    rows: list[dict[str, str]] = []
    with input_path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        rows = list(reader)

    criteria = ["groundedness", "correctness", "coverage", "clarity"]
    scored_rows = [
        row for row in rows
        if all(str(row.get(criterion, "")).strip() for criterion in criteria)
    ]
    if not scored_rows:
        raise ValueError("The review CSV does not contain any fully scored rows yet.")

    summary = {
        f"avg_{criterion}": mean(float(row[criterion]) for row in scored_rows)
        for criterion in criteria
    }
    summary["avg_total"] = mean(
        sum(float(row[criterion]) for criterion in criteria) / len(criteria)
        for row in scored_rows
    )
    summary["scored_rows"] = float(len(scored_rows))
    return summary


def build_argument_parser() -> ArgumentParser:
    parser = ArgumentParser(description="Generate a manual answer-evaluation review sheet.")
    parser.add_argument(
        "--dataset-path",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Path to the answer evaluation dataset JSONL.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help="Directory where review outputs will be written.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help="Maximum number of retrieved sources to pass through the answer pipeline.",
    )
    parser.add_argument(
        "--llm-provider",
        choices=[provider.value for provider in LlmProvider],
        default=DEFAULT_LLM_PROVIDER.value,
        help="LLM provider used for answer generation.",
    )
    parser.add_argument(
        "--summarize-reviewed-csv",
        type=Path,
        default=None,
        help="If provided, summarize an already reviewed CSV instead of generating a new one.",
    )
    return parser


def main() -> None:
    parser = build_argument_parser()
    args = parser.parse_args()

    if args.summarize_reviewed_csv is not None:
        summary = summarize_review_csv(args.summarize_reviewed_csv)
        print(f"Scored rows: {int(summary['scored_rows'])}")
        print(f"Average groundedness: {summary['avg_groundedness']:.3f}")
        print(f"Average correctness: {summary['avg_correctness']:.3f}")
        print(f"Average coverage: {summary['avg_coverage']:.3f}")
        print(f"Average clarity: {summary['avg_clarity']:.3f}")
        print(f"Average total score: {summary['avg_total']:.3f}")
        return

    dataset = load_answer_eval_dataset(args.dataset_path)
    llm_provider = LlmProvider(args.llm_provider)
    review_rows = generate_review_rows(
        dataset=dataset,
        top_k=args.top_k,
        llm_provider=llm_provider,
    )

    review_csv_path = args.results_dir / "answer_eval_review.csv"
    rubric_path = args.results_dir / "answer_eval_rubric.md"

    write_review_csv(review_csv_path, review_rows)
    write_rubric(rubric_path)

    print(f"Dataset queries: {len(dataset)}")
    print(f"Review CSV written to: {review_csv_path}")
    print(f"Rubric written to: {rubric_path}")


if __name__ == "__main__":
    main()
