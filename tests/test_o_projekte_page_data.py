import importlib.util
from pathlib import Path


MODULE_PATH = Path("src/course_assistant/ui/pages/o_projekte.py")
SPEC = importlib.util.spec_from_file_location("o_projekte_module", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
o_projekte = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(o_projekte)


def test_get_indexed_course_count_returns_positive_number() -> None:
    count = o_projekte.get_indexed_course_count()

    assert isinstance(count, int)
    assert count > 0


def test_get_courses_last_updated_label_has_expected_format() -> None:
    label = o_projekte.get_courses_last_updated_label()

    assert isinstance(label, str)
    assert len(label) == 16
    assert label[2] == "."
    assert label[5] == "."
    assert label[10] == " "
    assert label[13] == ":"


def test_get_best_retrieval_eval_row_returns_best_configuration() -> None:
    best_row = o_projekte.get_best_retrieval_eval_row()

    assert best_row["configuration"] == "hybrid_rewrite_rerank"
    assert float(best_row["avg_recall_at_5"]) == 0.5511111111111111


def test_get_answer_eval_summary_returns_expected_metrics() -> None:
    summary = o_projekte.get_answer_eval_summary()

    assert set(summary) == {"groundedness", "correctness", "coverage", "clarity"}
    assert summary["groundedness"] == 2.0
    assert summary["correctness"] == 1.9
    assert summary["coverage"] == 1.7
    assert summary["clarity"] == 2.0
