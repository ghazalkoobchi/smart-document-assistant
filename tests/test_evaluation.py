from pathlib import Path

from smart_document_assistant.evaluate_retrieval import EvaluationCase, evaluate_case
from smart_document_assistant.retrieval import InMemoryDocumentIndex


def make_case(
    *,
    expected_source: str | None,
    answerable: bool,
) -> EvaluationCase:
    return {
        "id": "evaluation-test",
        "question": "How many annual leave days are available?",
        "expected_source": expected_source,
        "answerable": answerable,
        "reference_answer": "Employees receive 25 days of annual leave per year.",
        "expected_answer_facts": ["25 days", "annual leave"],
    }


def test_evaluator_marks_expected_document_as_retrieved(tmp_path: Path) -> None:
    documents = tmp_path / "documents"
    documents.mkdir()
    (documents / "leave-policy.md").write_text(
        "Employees receive 25 days of annual leave per year.",
        encoding="utf-8",
    )
    index = InMemoryDocumentIndex(documents)

    result = evaluate_case(
        make_case(expected_source="leave-policy.md", answerable=True),
        index,
    )

    assert result.passed is True
    assert result.retrieved_sources == ("leave-policy.md",)
    assert result.latency_ms >= 0


def test_evaluator_marks_missing_information_as_abstained(tmp_path: Path) -> None:
    documents = tmp_path / "documents"
    documents.mkdir()
    index = InMemoryDocumentIndex(documents)
    case = make_case(expected_source=None, answerable=False)
    case["question"] = "What is the headquarters address?"

    result = evaluate_case(case, index)

    assert result.passed is True
    assert result.retrieved_sources == ()
